"""主动推送反馈接线 —— 跟进评分回路 + 统计快照接入管线。

反馈发生在推送之后的下一次用户回复，因此跨 tick，拆成两块：

  1. FeedbackLoop —— 挂在对话循环的事件总线上：
       TurnCompleted（对话提交）
         → 入队（有界，满了丢弃并告警，不拖慢总线）
         → 后台 worker 逐条处理：
             a. 从会话库找到本轮持久化的 user / assistant 两行
             b. 取 user 之前的近期主动推送作为候选；没有候选 → 不评分
             c. score_followup：显式引用 → gold；否则向量余弦分级；
                评分异常 → 落一条 unscored（reason=scoring_failed）
             d. insert_feedback 落库
             e. 总线 fanout FeedbackRecorded(event_id, feedback)
       FeedbackRecorded
         → 情绪状态 apply_feedback（source_event_id = "feedback:{event_id}"）
  2. FeedbackStatsModule —— 管线 prompt 阶段：每轮把反馈统计快照
     （engagement / deflection 率 + 最近事件 + 各类型计数）写进
     frame.slots

复用 mind.feedback_scorer（评分）、mind.feedback_db（落库）、
mind.feedback_stats（聚合）、mind.emotion_state（情绪更新）。

"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from events import Event, TurnCompleted
from initiative.proactive_frame import ProactiveFrame
from mind.emotion_state import apply_feedback, open_db as open_emotion_db
from mind.feedback_db import FeedbackEvent, insert_feedback, open_db
from mind.feedback_scorer import (
    CANDIDATE_LIMIT,
    EmbedBatch,
    local_embed_batch,
    score_followup,
)
from mind.feedback_stats import FeedbackReporter

logger = logging.getLogger(__name__)

SLOT_FEEDBACK_STATS = "proactive:feedback:stats"

EVENT_FEEDBACK_RECORDED = "feedback_recorded"

# 待评分对话的入队上限：评分跟不上对话节奏时丢弃新来的
_QUEUE_MAX = 100


@dataclass
class FeedbackRecorded(Event):
    """一条反馈已评分并落库。"""

    type: str = EVENT_FEEDBACK_RECORDED
    event_id: int = 0
    feedback: Any = None  # FeedbackEvent


class FeedbackLoop:
    """对话提交 → 跟进评分 → 落库 → 广播 → 情绪更新。"""

    def __init__(
        self,
        *,
        session_store: Any,
        feedback_db_path: Path,
        bus: Any,
        emotion_db_path: Path | None = None,
        embed_batch: EmbedBatch | None = None,
    ) -> None:
        self._sessions = session_store
        self._db_path = Path(feedback_db_path)
        self._emotion_db_path = (
            Path(emotion_db_path) if emotion_db_path is not None else None
        )
        self._bus = bus
        self._embed_batch = embed_batch or local_embed_batch
        self._queue: asyncio.Queue[TurnCompleted] | None = None
        self._bound = False
        self.processed = 0
        self.dropped = 0

    # ── 生命周期 ─────────────────────────────────────────────────

    def bind(self) -> None:
        """注册总线 handler（幂等）。"""
        if self._bound:
            return
        self._bus.on(TurnCompleted.type, self._on_turn_committed)
        self._bus.on(EVENT_FEEDBACK_RECORDED, self._on_feedback_recorded)
        self._bound = True

    async def run(self) -> None:
        """常驻 worker：作为后台任务运行，取消即停。"""
        self.bind()
        self._queue = asyncio.Queue(maxsize=_QUEUE_MAX)
        while True:
            event = await self._queue.get()
            try:
                await self.process_turn(event)
            except Exception:
                logger.exception("[feedback] 处理对话提交失败")
            finally:
                self._queue.task_done()

    @property
    def pending(self) -> int:
        return self._queue.qsize() if self._queue is not None else 0

    async def flush(self) -> None:
        """等队列里已入队的对话全部评分完（关闭前调用）。"""
        if self._queue is not None:
            await self._queue.join()

    async def _on_turn_committed(self, event: TurnCompleted) -> None:
        """对话提交 → 入队（不在总线上做评分）。"""
        queue = self._queue
        if queue is None or not getattr(event, "user_input", ""):
            return
        try:
            queue.put_nowait(event)
        except asyncio.QueueFull:
            self.dropped += 1
            logger.warning(
                "[feedback] 队列已满，丢弃 session=%s", event.session_id
            )

    # ── 评分主流程 ───────────────────────────────────────────────

    async def process_turn(self, event: TurnCompleted) -> FeedbackEvent | None:
        """处理一轮对话提交；返回写入的反馈事件（不评分时返回 None）。"""
        user_text = str(getattr(event, "user_input", "") or "")
        assistant_text = str(getattr(event, "assistant_reply", "") or "")
        if not user_text or not assistant_text:
            return None

        turn = self._sessions.latest_turn_messages(
            event.session_id,
            user_content=user_text,
            assistant_content=assistant_text,
        )
        if turn is None:
            return None
        user, assistant = turn
        candidates = self._sessions.recent_proactive_messages(
            event.session_id,
            before_sequence=user.position,
            limit=CANDIDATE_LIMIT,
        )

        try:
            scored = await score_followup(
                embed_batch=self._embed_batch,
                user=user,
                assistant=assistant,
                candidates=candidates,
            )
        except Exception as exc:
            logger.warning("[feedback] 评分失败: %s", exc)
            scored = None
            if candidates:
                await self._record(FeedbackEvent(
                    session_key=event.session_id,
                    user_message_id=user.message_id,
                    assistant_message_id=assistant.message_id,
                    proactive_message_id=candidates[0].message_id,
                    feedback_type="unscored",
                    confidence="low",
                    pa_score=None,
                    pua_score=None,
                    lag_seconds=None,
                    candidate_count=len(candidates),
                    matched_by="recent_pua",
                    reason="scoring_failed",
                ))
        if scored is None:
            return None

        feedback = FeedbackEvent(
            session_key=event.session_id,
            user_message_id=user.message_id,
            assistant_message_id=assistant.message_id,
            proactive_message_id=scored.proactive.message_id,
            feedback_type=scored.feedback_type,
            confidence=scored.confidence,
            pa_score=scored.pa_score,
            pua_score=scored.pua_score,
            lag_seconds=scored.lag_seconds,
            candidate_count=scored.candidate_count,
            matched_by=scored.matched_by,
            reason=scored.reason,
        )
        await self._record(feedback)
        self.processed += 1
        return feedback

    async def _record(self, feedback: FeedbackEvent) -> int | None:
        """落库并广播；落库失败返回 None。"""
        event_id: int | None = None
        try:
            conn = open_db(self._db_path)
        except Exception as exc:
            logger.warning("[feedback] 反馈库打开失败: %s", exc)
            return None
        try:
            event_id = insert_feedback(conn, feedback)
        except Exception as exc:
            logger.warning("[feedback] 反馈落库失败: %s", exc)
        finally:
            try:
                conn.close()
            except Exception:
                pass
        if event_id is not None:
            await self._bus.fanout(
                FeedbackRecorded(event_id=event_id, feedback=feedback)
            )
        return event_id

    # ── 情绪联动 ─────────────────────────────────────────────────

    async def _on_feedback_recorded(self, event: FeedbackRecorded) -> None:
        """反馈落库 → 更新 VAD 情绪状态。"""
        if self._emotion_db_path is None:
            return
        feedback = event.feedback
        payload = {
            "feedback_event_id": event.event_id,
            "user_message_id": feedback.user_message_id,
            "assistant_message_id": feedback.assistant_message_id,
            "proactive_message_id": feedback.proactive_message_id,
            "feedback_type": feedback.feedback_type,
            "confidence": feedback.confidence,
            "pua_score": feedback.pua_score,
            "lag_seconds": feedback.lag_seconds,
            "matched_by": feedback.matched_by,
        }
        try:
            conn = open_emotion_db(self._emotion_db_path)
        except Exception as exc:
            logger.warning("[feedback] 情绪库打开失败: %s", exc)
            return
        try:
            apply_feedback(
                conn,
                source_event_id=f"feedback:{event.event_id}",
                session_key=feedback.session_key,
                feedback_type=feedback.feedback_type,
                confidence=feedback.confidence,
                payload=payload,
            )
        except Exception as exc:
            logger.warning("[feedback] 情绪更新失败: %s", exc)
        finally:
            try:
                conn.close()
            except Exception:
                pass


class FeedbackStatsModule:
    """prompt 阶段：近期反馈统计快照写进 frame.slots。"""

    slot = "proactive.prompt.feedback_stats"
    phase = "proactive.prompt"

    def __init__(self, db_path: Path) -> None:
        self._db_path = Path(db_path)

    async def run(self, frame: ProactiveFrame) -> ProactiveFrame:
        stats = self.collect()
        if stats is not None:
            frame.slots[SLOT_FEEDBACK_STATS] = stats
        return frame

    def collect(self) -> dict[str, Any] | None:
        """聚合近期反馈统计；库不可用返回 None。"""
        try:
            reporter = FeedbackReporter.open(self._db_path)
        except Exception as exc:
            logger.warning("[feedback] 统计打开失败，跳过: %s", exc)
            return None
        try:
            summary = reporter.summary()
            latest = reporter.session_summary(
                _busiest_session(summary.sessions)
            ) if summary.sessions else {}
            return {
                "total_events": summary.total_events,
                "by_type": summary.by_type,
                "engagement_rate": summary.engagement_rate(),
                "deflection_rate": summary.deflection_rate(),
                "session_count": len(summary.sessions),
                "latest_events": latest.get("latest", []),
                "generated_at": summary.generated_at,
            }
        except Exception as exc:
            logger.warning("[feedback] 统计聚合失败，跳过: %s", exc)
            return None
        finally:
            reporter.close()


def _busiest_session(sessions: dict[str, int]) -> str:
    """取事件数最多的会话键（快照聚焦主要会话）。"""
    return max(sessions, key=sessions.get) if sessions else ""
