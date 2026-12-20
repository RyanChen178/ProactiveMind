"""主动链路投递模块 —— 决策结果的最终发送与落库。

设计思想：

  - deliver 阶段消费 resolve/judge 的决策结果：
      decision=send → 三步投递流水线
      decision=skip → 只记 tick 日志
  - 投递流水线（send 路径）：
      1. 去重闸：与近期已推送消息做雷同判断
         （复用 MessageDeduper；重复 → 降级为 skip，不发送）
      2. 发送：调用注入的 send_fn(text)；
         失败不落库（下轮可重试）
      3. 落库：ProactiveStateStore.record_delivery 记录本次投递
         （供 cooldown gate 与去重窗口查询）+ log_tick 审计
  - 每步结果写回 frame.slots（delivered / delivery_status /
    delivery_reason），供 schedule 与观测消费
  - 去重器 / 状态库 / 发送函数全部依赖注入（duck typing），
    单测可全部用假件

复用 initiative.proactive_deduper.MessageDeduper 与
initiative.proactive_state.ProactiveStateStore。

"""

from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable

from initiative.proactive_frame import ProactiveFrame
from initiative.proactive_resolve import (
    OUTCOME_SEND_FAILED,
    OUTCOME_SUCCESS,
    ack_outcome_for,
    alert_fallback_ttl_for,
    execute_ack_plan,
    plan_acks,
)
from initiative.proactive_state import DeliveryRecord
from initiative.proactive_tick_context import ensure_tick_context

logger = logging.getLogger(__name__)

SLOT_DECISION = "decision"  # "send" | "skip"
SLOT_DECISION_REASON = "decision_reason"
SLOT_DRAFT_MESSAGE = "draft_message"
SLOT_DELIVERED = "delivered"
SLOT_DELIVERY_STATUS = "delivery_status"  # sent / deduped / failed / skipped
SLOT_DELIVERY_REASON = "delivery_reason"
SLOT_ACKS = "acks"  # 本轮执行过的数据源确认

DECISION_SEND = "send"
DECISION_SKIP = "skip"

class ProactiveDeliverer:
    """投递执行器：去重闸 → 发送 → 落库。"""

    def __init__(
        self,
        *,
        session_key: str,
        send_fn: Callable[[str], Awaitable[bool]] | None,
        state_store: Any,
        deduper: Any = None,
        recent_proactive_fn: Callable[[], list[Any]] = lambda: [],
    ) -> None:
        self._session_key = session_key
        self._send_fn = send_fn
        self._state_store = state_store
        self._deduper = deduper
        self._recent_proactive_fn = recent_proactive_fn

    @property
    def session_key(self) -> str:
        return self._session_key

    @property
    def state_store(self) -> Any:
        return self._state_store

    async def deliver(
        self,
        message: str,
        *,
        message_id: str = "",
        delivery_key: str = "",
        payload_kind: str | None = None,
        now=None,
    ) -> dict[str, Any]:
        """执行 send 路径的投递流水线。

        delivery_key 是 resolve 阶段算出的投递指纹：给出时按指纹落库，
        供投递级查重窗口命中；同指纹再次发送会刷新时间。

        Returns:
            {"delivered": bool, "status": str, "reason": str}
        """
        text = str(message or "").strip()
        if not text:
            return {
                "delivered": False,
                "status": "failed",
                "reason": "empty message",
            }

        # 1. 去重闸
        if self._deduper is not None:
            try:
                is_dup, reason = await self._deduper.is_duplicate(
                    text,
                    recent_proactive=self._recent_proactive_fn(),
                )
            except Exception as exc:
                logger.warning("[deliver] 去重检查异常，放行: %s", exc)
                is_dup, reason = False, str(exc)
            if is_dup:
                logger.info("[deliver] 与近期推送雷同，跳过: %s", reason)
                self._log_tick("deduped", reason=reason)
                return {
                    "delivered": False,
                    "status": "deduped",
                    "reason": reason,
                }

        # 2. 发送
        if self._send_fn is None:
            logger.warning("[deliver] 未配置发送通道")
            return {
                "delivered": False,
                "status": "failed",
                "reason": "send_fn not configured",
            }
        try:
            ok = await self._send_fn(text)
        except Exception as exc:
            logger.warning("[deliver] 发送异常: %s", exc)
            ok = False
        if not ok:
            self._log_tick("failed", reason="send failed")
            return {
                "delivered": False,
                "status": "failed",
                "reason": "send failed",
            }

        # 3. 落库（发送成功才记录，供冷却与去重查询）
        if self._state_store is not None:
            try:
                from datetime import datetime, timezone

                now_dt = now or datetime.now(timezone.utc)
                marker = getattr(self._state_store, "mark_delivery", None)
                if delivery_key and marker is not None:
                    marker(self._session_key, delivery_key, now_dt)
                else:
                    self._state_store.record_delivery(DeliveryRecord(
                        session_key=self._session_key,
                        message_id=message_id or delivery_key or text[:32],
                        pushed_at=now_dt,
                        payload_kind=payload_kind,
                        payload_preview=text[:80],
                    ))
            except Exception as exc:
                logger.warning("[deliver] 投递落库失败（发送已完成）: %s", exc)

        self._log_tick("sent")
        return {"delivered": True, "status": "sent", "reason": ""}

    def _log_tick(self, action: str, *, reason: str = "") -> None:
        if self._state_store is None:
            return
        try:
            self._state_store.log_tick(
                self._session_key,
                action,
                note={"stage": "deliver", "reason": reason} if reason else None,
            )
        except Exception as exc:
            logger.warning("[deliver] tick 日志写入失败: %s", exc)

class ProactiveDeliverModule:
    """deliver 阶段的 phase 模块壳。

    发送结果写回 frame.slots，并给本轮 tick 收尾：
      - before_send_fn：发送前回调（把主动消息记进会话等）
      - 仅作背景的发送（回退窗口开启且未引用任何条目）记入频控流水
      - 数据源确认：按本轮结局执行确认计划（见 plan_acks），
        执行过的条目写进 frame.slots["acks"]
      - on_sent_fn / on_failed_fn：发送成功 / 失败后的回调
        （心跳等副作用由调用方注入）
      - 审计收尾（终止动作 / 投递状态 / 插件效应）
    """

    slot = "deliver"
    phase = "proactive.deliver"

    def __init__(
        self,
        deliverer: ProactiveDeliverer,
        *,
        audit: Any = None,
        before_send_fn: Callable[[Any], Awaitable[None]] | None = None,
        on_sent_fn: Callable[[Any], Awaitable[None]] | None = None,
        on_failed_fn: Callable[[Any], Awaitable[None]] | None = None,
        ack_fn: Callable[[str, int], Awaitable[None]] | None = None,
        alert_ack_fn: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        self._deliverer = deliverer
        self._audit = audit
        self._before_send_fn = before_send_fn
        self._on_sent_fn = on_sent_fn
        self._on_failed_fn = on_failed_fn
        self._ack_fn = ack_fn
        self._alert_ack_fn = alert_ack_fn

    async def run(self, frame: ProactiveFrame) -> ProactiveFrame:
        decision = str(frame.slots.get(SLOT_DECISION) or DECISION_SKIP)
        ctx = ensure_tick_context(frame)

        if decision != DECISION_SEND:
            frame.slots[SLOT_DELIVERED] = False
            frame.slots[SLOT_DELIVERY_STATUS] = "skipped"
            frame.slots[SLOT_DELIVERY_REASON] = f"decision={decision}"
            outcome = ack_outcome_for(
                decision=decision,
                delivered=False,
                decision_reason=str(frame.slots.get(SLOT_DECISION_REASON) or ""),
            )
            await self._ack(frame, ctx, outcome)
            await self._finish(frame, "skipped")
            return frame

        message = str(frame.slots.get(SLOT_DRAFT_MESSAGE) or "")
        message_id = str(frame.slots.get("message_id") or "")
        delivery_key = str(frame.slots.get("delivery_key") or "")

        await self._notify(self._before_send_fn, ctx)
        result = await self._deliverer.deliver(
            message, message_id=message_id, delivery_key=delivery_key,
        )
        frame.slots[SLOT_DELIVERED] = result["delivered"]
        frame.slots[SLOT_DELIVERY_STATUS] = result["status"]
        frame.slots[SLOT_DELIVERY_REASON] = result["reason"]

        if result["delivered"]:
            self._mark_context_only(ctx)
            await self._ack(frame, ctx, OUTCOME_SUCCESS)
            await self._notify(self._on_sent_fn, ctx)
        else:
            await self._ack(frame, ctx, OUTCOME_SEND_FAILED)
            await self._notify(self._on_failed_fn, ctx)
        await self._finish(frame, result["status"])
        return frame

    async def _ack(self, frame: ProactiveFrame, ctx: Any, outcome: str) -> None:
        """按结局执行数据源确认，并把执行结果留在 frame.slots。"""
        plan = plan_acks(ctx, outcome)
        executed = await execute_ack_plan(
            plan, self._ack_fn, self._alert_ack_fn,
            alert_fallback_ttl=alert_fallback_ttl_for(outcome),
        )
        frame.slots[SLOT_ACKS] = [
            {"key": key, "ttl_hours": ttl} for key, ttl in executed
        ]

    def _mark_context_only(self, ctx: Any) -> None:
        """回退窗口开启且未引用条目 → 记一次"仅作背景"发送。"""
        if not ctx.context_as_fallback_open or ctx.cited_item_ids:
            return
        marker = getattr(self._deliverer.state_store, "mark_context_only_send", None)
        if marker is None:
            return
        try:
            marker(self._deliverer.session_key)
        except Exception as exc:
            logger.warning("[deliver] 仅作背景发送记录失败: %s", exc)

    @staticmethod
    async def _notify(hook: Callable[[Any], Awaitable[None]] | None, ctx: Any) -> None:
        """执行一个注入的回调；回调异常只告警，不影响投递流程。"""
        if hook is None:
            return
        try:
            await hook(ctx)
        except Exception as exc:
            logger.warning("[deliver] 投递回调失败: %s", exc)

    async def _finish(self, frame: ProactiveFrame, status: str) -> None:
        """本轮收尾：清正文缓存 + 审计落库。"""
        ctx = ensure_tick_context(frame)
        ctx.content_store.clear()
        if self._audit is not None:
            self._audit.finish(ctx, frame.slots, delivery_status=status)
