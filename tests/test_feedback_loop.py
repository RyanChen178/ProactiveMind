"""反馈回路测试：真实会话库 + 事件总线，走完整 评分 → 落库 → 情绪 更新。"""

from __future__ import annotations

import asyncio
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from events import EventHub, TurnCompleted
from initiative.proactive_feedback_module import (
    EVENT_FEEDBACK_RECORDED,
    FeedbackLoop,
    FeedbackRecorded,
)
from mind.emotion_state import get_state, open_db as open_emotion_db
from mind.feedback_db import list_session_events, open_db
from mind.session_store import SessionStore

PUSH = "今晚 NAVI 在决赛里完成逆转成功夺冠"


def _vectors(pa: float, pua: float):
    import math

    def unit(x: float) -> list[float]:
        return [x, math.sqrt(max(0.0, 1.0 - x * x))]

    async def embed_batch(texts):
        return [[1.0, 0.0], unit(pa), unit(pua)]

    return embed_batch


class FeedbackLoopTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        root = Path(self._tmp.name)
        self.sessions = SessionStore(root / "sessions.db")
        self.bus = EventHub()
        self.feedback_db = root / "feedback" / "feedback.db"
        self.emotion_db = root / "emotion" / "emotion.db"
        self.sid = self.sessions.create_active_session()
        self.recorded: list[FeedbackRecorded] = []
        self.bus.on(EVENT_FEEDBACK_RECORDED, self._capture)

    async def _capture(self, event: FeedbackRecorded) -> None:
        self.recorded.append(event)

    def tearDown(self) -> None:
        self.sessions.close()
        self._tmp.cleanup()

    async def asyncSetUp(self) -> None:
        self.bus.start()

    async def asyncTearDown(self) -> None:
        await self.bus.aclose()

    def _loop(self, embed_batch=None, emotion=True) -> FeedbackLoop:
        return FeedbackLoop(
            session_store=self.sessions,
            feedback_db_path=self.feedback_db,
            emotion_db_path=self.emotion_db if emotion else None,
            bus=self.bus,
            embed_batch=embed_batch,
        )

    async def _start(self, loop: FeedbackLoop) -> asyncio.Task:
        task = asyncio.create_task(loop.run())
        await asyncio.sleep(0)
        return task

    def _push(self, content: str) -> int:
        return self.sessions.append_proactive_message(
            self.sid, content, evidence_item_ids=["feed:c1"],
        )

    def _turn(self, user: str, assistant: str) -> None:
        self.sessions.append_message(self.sid, {"role": "user", "content": user})
        self.sessions.append_message(
            self.sid, {"role": "assistant", "content": assistant}
        )

    async def _commit(self, user: str, assistant: str) -> None:
        """提交一轮对话，并等总线把它交到反馈回路的队列里。"""
        await self.bus.enqueue(TurnCompleted(
            session_id=self.sid, user_input=user, assistant_reply=assistant,
        ))
        await self.bus.drain()

    def _events(self):
        conn = open_db(self.feedback_db)
        try:
            return list_session_events(conn, self.sid)
        finally:
            conn.close()

    def _emotion(self):
        conn = open_emotion_db(self.emotion_db)
        try:
            return get_state(conn)
        finally:
            conn.close()

    # ── 主流程 ───────────────────────────────────────────────────

    async def test_explicit_quote_gold_updates_emotion(self) -> None:
        loop = self._loop()
        task = await self._start(loop)
        try:
            push_id = self._push(f"早报：{PUSH}")
            user = f"被回复消息 m1：{PUSH}【你当前新消息】太精彩了"
            self._turn(user, "是啊，逆转很精彩")
            await self._commit(user, "是啊，逆转很精彩")
            await loop.flush()
        finally:
            task.cancel()

        events = self._events()
        self.assertEqual(len(events), 1)
        event = events[0]
        self.assertEqual(event["feedback_type"], "explicit_quote")
        self.assertEqual(event["confidence"], "gold")
        self.assertEqual(event["matched_by"], "explicit_quote")
        self.assertEqual(event["proactive_message_id"], str(push_id))
        self.assertEqual(event["pa_score"], 1.0)
        self.assertEqual(event["candidate_count"], 1)
        self.assertIsNotNone(event["lag_seconds"])

        # 广播过一条 FeedbackRecorded，event_id 是落库行号
        self.assertEqual(len(self.recorded), 1)
        self.assertEqual(self.recorded[0].event_id, event["id"])

        # 情绪：explicit_quote → valence +0.03 / dominance +0.08
        state = self._emotion()
        self.assertAlmostEqual(state.valence, 0.03)
        self.assertAlmostEqual(state.dominance, 0.08)

    async def test_topic_follow_by_vectors(self) -> None:
        loop = self._loop(embed_batch=_vectors(0.5, 0.70))
        task = await self._start(loop)
        try:
            self._push(PUSH)
            self._turn("然后呢？", "下次他们还要打淘汰赛")
            await self._commit("然后呢？", "下次他们还要打淘汰赛")
            await loop.flush()
        finally:
            task.cancel()

        event = self._events()[0]
        self.assertEqual(event["feedback_type"], "topic_follow")
        self.assertEqual(event["confidence"], "high")
        self.assertEqual(event["matched_by"], "recent_pua")
        self.assertAlmostEqual(event["pa_score"], 0.5, places=6)
        self.assertAlmostEqual(event["pua_score"], 0.70, places=6)
        state = self._emotion()
        self.assertAlmostEqual(state.valence, 0.02)
        self.assertAlmostEqual(state.dominance, 0.05)

    async def test_no_topic_follow_lowers_dominance(self) -> None:
        loop = self._loop(embed_batch=_vectors(0.1, 0.1))
        task = await self._start(loop)
        try:
            self._push(PUSH)
            self._turn("今天加班好累", "辛苦了，早点休息")
            await self._commit("今天加班好累", "辛苦了，早点休息")
            await loop.flush()
        finally:
            task.cancel()

        event = self._events()[0]
        self.assertEqual(event["feedback_type"], "no_topic_follow")
        self.assertEqual(event["confidence"], "low")
        state = self._emotion()
        self.assertAlmostEqual(state.valence, 0.0)
        self.assertAlmostEqual(state.dominance, -0.015)

    async def test_turn_without_prior_push_not_scored(self) -> None:
        loop = self._loop()
        task = await self._start(loop)
        try:
            # 普通助手消息不算主动推送
            self._turn("你好", "你好呀")
            await self._commit("你好", "你好呀")
            await loop.flush()
        finally:
            task.cancel()
        self.assertEqual(self._events(), [])
        self.assertEqual(self.recorded, [])

    async def test_unknown_turn_contents_ignored(self) -> None:
        loop = self._loop()
        self._push(PUSH)
        result = await loop.process_turn(TurnCompleted(
            session_id=self.sid, user_input="没存过的用户消息",
            assistant_reply="没存过的助手回复",
        ))
        self.assertIsNone(result)

    async def test_blank_reply_ignored(self) -> None:
        loop = self._loop()
        self._push(PUSH)
        result = await loop.process_turn(TurnCompleted(
            session_id=self.sid, user_input="在吗", assistant_reply="",
        ))
        self.assertIsNone(result)

    async def test_process_turn_directly(self) -> None:
        loop = self._loop()
        push_id = self._push(PUSH)
        self._turn("厉害", "是的")
        feedback = await loop.process_turn(TurnCompleted(
            session_id=self.sid, user_input="厉害", assistant_reply="是的",
        ))
        self.assertIsNotNone(feedback)
        self.assertEqual(feedback.proactive_message_id, str(push_id))
        self.assertEqual(loop.processed, 1)
        self.assertEqual(len(self.recorded), 1)   # fanout 已执行

    # ── 故障路径 ─────────────────────────────────────────────────

    async def test_scoring_failure_records_unscored(self) -> None:
        async def boom(texts):
            raise RuntimeError("embedding 服务 503")

        loop = self._loop(embed_batch=boom)
        push_id = self._push(PUSH)
        self._turn("嗯嗯", "好")
        feedback = await loop.process_turn(TurnCompleted(
            session_id=self.sid, user_input="嗯嗯", assistant_reply="好",
        ))

        # 评分失败 → 仍写入一条 unscored
        self.assertIsNone(feedback)
        events = self._events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["feedback_type"], "unscored")
        self.assertEqual(events[0]["reason"], "scoring_failed")
        self.assertEqual(events[0]["proactive_message_id"], str(push_id))
        self.assertIsNone(events[0]["pa_score"])
        self.assertEqual(len(self.recorded), 1)

    async def test_scoring_failure_without_candidates_writes_nothing(self) -> None:
        async def boom(texts):
            raise RuntimeError("down")

        loop = self._loop(embed_batch=boom)
        self._turn("嗯嗯", "好")
        await loop.process_turn(TurnCompleted(
            session_id=self.sid, user_input="嗯嗯", assistant_reply="好",
        ))
        self.assertEqual(self._events(), [])

    async def test_worker_survives_processing_error(self) -> None:
        class BrokenStore:
            def latest_turn_messages(self, *args, **kwargs):
                raise RuntimeError("db locked")

        loop = FeedbackLoop(
            session_store=BrokenStore(),
            feedback_db_path=self.feedback_db,
            bus=self.bus,
        )
        task = await self._start(loop)
        try:
            await self._commit("在吗", "在")
            await loop.flush()
            # 单条处理异常不拖垮 worker
            self.assertFalse(task.done())
            self.assertEqual(loop.processed, 0)
        finally:
            task.cancel()

    async def test_without_emotion_path_no_emotion_db(self) -> None:
        loop = self._loop(emotion=False)
        self._push(PUSH)
        self._turn("厉害", "是的")
        await loop.process_turn(TurnCompleted(
            session_id=self.sid, user_input="厉害", assistant_reply="是的",
        ))
        self.assertFalse(self.emotion_db.exists())

    # ── 队列与绑定 ───────────────────────────────────────────────

    async def test_queue_full_drops_new_events(self) -> None:
        loop = self._loop()
        loop.bind()
        # 模拟 worker 已启动但正忙：队列容量 2
        loop._queue = asyncio.Queue(maxsize=2)
        for index in range(6):
            await loop._on_turn_committed(TurnCompleted(
                session_id=self.sid, user_input=f"回复{index}",
                assistant_reply="答复",
            ))
        self.assertEqual(loop.pending, 2)
        self.assertEqual(loop.dropped, 4)

    async def test_blank_user_input_not_queued(self) -> None:
        loop = self._loop()
        loop.bind()
        loop._queue = asyncio.Queue(maxsize=2)
        await loop._on_turn_committed(TurnCompleted(
            session_id=self.sid, user_input="", assistant_reply="答复",
        ))
        self.assertEqual(loop.pending, 0)

    async def test_commit_before_start_is_ignored(self) -> None:
        loop = self._loop()
        loop.bind()
        self._push(PUSH)
        self._turn("厉害", "是的")
        await self._commit("厉害", "是的")   # worker 未启动：没有队列
        self.assertEqual(loop.pending, 0)
        self.assertEqual(self._events(), [])

    def test_bind_registers_handlers_once(self) -> None:
        loop = self._loop()
        loop.bind()
        loop.bind()
        handlers = self.bus._handlers[TurnCompleted.type]
        self.assertEqual(
            sum(1 for h in handlers if h == loop._on_turn_committed), 1
        )
        recorded = self.bus._handlers[EVENT_FEEDBACK_RECORDED]
        self.assertEqual(
            sum(1 for h in recorded if h == loop._on_feedback_recorded), 1
        )

    async def test_flush_empty_queue_ok(self) -> None:
        loop = self._loop()
        await loop.flush()


if __name__ == "__main__":
    unittest.main()
