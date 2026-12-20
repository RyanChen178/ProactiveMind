"""主动链路 drift 分支 —— 一轮没有任何候选数据时的去向。

一轮 tick 没有告警、没有内容、且回退窗口未开启时，不值得叫醒模型：

  1. 配置了 drift 运行器且开关打开：
       - 先查 drift 冷却：距上次进入不足 cfg.drift_min_interval_hours
         → 不进入，落到静默结束
       - 冷却通过 → 跑一次 drift
           进入了：记 drift 时间、通知频控记账、审计收尾，
                   本轮分数 0.0，结束
           没进入：落到静默结束
  2. 静默结束：终止动作 skip / no_content，审计收尾，结束
     （分数保持 None：下一轮间隔按在线能量推导）

有数据或回退窗口开启时原样放行，交给后面的 prompt / judge。

drift 运行器是任意满足 `async run(ctx) -> bool` 的对象
（返回是否进入 drift）；状态库与审计器缺席时相应步骤自动跳过。
"""

from __future__ import annotations

import logging
from typing import Any, Callable

from initiative.proactive_audit import TickAudit
from initiative.proactive_frame import ProactiveFrame, ProactiveTickResult
from initiative.proactive_gate import (
    SLOT_CONTEXT_FALLBACK_OPEN,
    SLOT_TICK_CTX,
)
from initiative.proactive_tick_context import AgentTickContext, ensure_tick_context

logger = logging.getLogger(__name__)

SLOT_ALERTS = "proactive:alerts"
SLOT_CONTENT_META = "proactive:content_meta"


class ProactiveDriftModule:
    """drift 阶段：无数据时的快速收尾（或进入 drift）。"""

    slot = "proactive.drift"
    phase = "proactive.drift"

    def __init__(
        self,
        *,
        cfg: Any,
        state_store: Any = None,
        drift_runner: Any = None,
        audit: TickAudit | None = None,
        on_drift_entered_fn: Callable[[Any], None] | None = None,
    ) -> None:
        self._cfg = cfg
        self._state_store = state_store
        self._drift_runner = drift_runner
        self._audit = audit or TickAudit()
        self._on_drift_entered_fn = on_drift_entered_fn

    async def run(self, frame: ProactiveFrame) -> ProactiveFrame:
        ctx = ensure_tick_context(frame)
        has_alerts = bool(frame.slots.get(SLOT_ALERTS))
        has_content = bool(frame.slots.get(SLOT_CONTENT_META))
        if has_alerts or has_content or ctx.context_as_fallback_open:
            return frame

        if self._drift_enabled() and self._drift_runner is not None:
            if self._in_cooldown(ctx):
                logger.info(
                    "[drift] 冷却中，本轮不进入 session=%s", ctx.session_key
                )
            else:
                entered = bool(await self._drift_runner.run(ctx))
                if entered:
                    await self._finalize_drift(frame, ctx)
                    return frame

        # 静默结束：没有值得说的
        ctx.terminal_action = "skip"
        ctx.skip_reason = "no_content"
        self._write_back(frame, ctx)
        logger.info("[drift] 无数据且回退未开启，本轮静默结束")
        self._audit.finish(ctx, frame.slots, delivery_status="")
        frame.halted = True
        return frame

    # ── 内部 ─────────────────────────────────────────────────────

    def _drift_enabled(self) -> bool:
        return bool(getattr(self._cfg, "drift_enabled", False))

    def _in_cooldown(self, ctx: AgentTickContext) -> bool:
        """距上次进入 drift 不足最小间隔小时数。"""
        min_interval_hours = max(
            0, int(getattr(self._cfg, "drift_min_interval_hours", 0) or 0)
        )
        if self._state_store is None or min_interval_hours <= 0:
            return False
        try:
            last_drift_at = self._state_store.get_last_drift_at(ctx.session_key)
        except Exception as exc:
            logger.warning("[drift] 冷却查询失败，按不冷却处理: %s", exc)
            return False
        if last_drift_at is None:
            return False
        elapsed = (ctx.now_utc - last_drift_at).total_seconds()
        return elapsed < min_interval_hours * 3600

    async def _finalize_drift(
        self, frame: ProactiveFrame, ctx: AgentTickContext
    ) -> None:
        """drift 已进入：记时间、通知频控、审计收尾。"""
        if self._state_store is not None:
            try:
                self._state_store.mark_drift_run(ctx.session_key, ctx.now_utc)
            except Exception as exc:
                logger.warning("[drift] drift 时间记录失败: %s", exc)
        if self._on_drift_entered_fn is not None:
            try:
                self._on_drift_entered_fn(ctx.now_utc)
            except Exception as exc:
                logger.warning("[drift] 频控记账失败: %s", exc)
        self._write_back(frame, ctx)
        logger.info("[drift] 已进入 drift，跳过本轮常规流程")
        self._audit.finish(
            ctx, frame.slots, delivery_status="", drift_entered=True,
        )
        frame.output = ProactiveTickResult(base_score=0.0)
        frame.halted = True

    @staticmethod
    def _write_back(frame: ProactiveFrame, ctx: AgentTickContext) -> None:
        frame.slots[SLOT_TICK_CTX] = ctx
        frame.slots["terminal_action"] = ctx.terminal_action or ""
        frame.slots["final_message"] = ctx.final_message
        frame.slots["cited_item_ids"] = list(ctx.cited_item_ids)
        frame.slots["skip_reason"] = ctx.skip_reason
        frame.slots[SLOT_CONTEXT_FALLBACK_OPEN] = ctx.context_as_fallback_open
