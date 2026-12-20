"""主动推送准入 Gate —— 决定本轮 tick 是否能推送。

设计思想：

  - 五个 gate 顺序检查，任一不过即 blocked：
      1. 目标 chat_id 非空
      2. 用户不处于被动忙状态（passive_busy）
      3. 投递冷却窗口（cooldown）内未重复推送
      4. 任何动作（anyaction）频控通过
      5. 上下文回退（context_as_fallback）：概率抽样 + 频控
  - 通过所有 gate 才放行
  - 任何 gate 阻断返回 GateResult(blocked=True, reason=...)
  - ProactiveAdmissionModule 把准入链接进 gate 阶段，
    并执行插件 gate 留下的通过概率：
      proactive:gate:pass_probability 存在 → 抽样决定是否放行，
      不放行时以 proactive:gate:reason 作为拦截原因
  - 准入被拦 → frame.halted（本轮不再执行后续阶段）并留下审计记录

依赖最小化：state_store / any_action_gate / rng 都接受 duck typing，
方便单测用 SimpleNamespace 注入。

"""

from __future__ import annotations

import logging
import random
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

from initiative.proactive_audit import TickAudit
from initiative.proactive_frame import ProactiveFrame, ProactiveTickResult
from initiative.proactive_tick_context import SLOT_TICK_CTX, AgentTickContext

logger = logging.getLogger(__name__)

# 准入结论
SLOT_ADMISSION_BLOCKED = "proactive:admission:blocked"
SLOT_ADMISSION_REASON = "proactive:admission:reason"
# 插件 gate 写入的通过概率与原因（gate 阶段的其它模块）
SLOT_PLUGIN_PASS_PROBABILITY = "proactive:gate:pass_probability"
SLOT_PLUGIN_GATE_REASON = "proactive:gate:reason"
SLOT_CONTEXT_FALLBACK_OPEN = "context_as_fallback_open"

DEFAULT_PLUGIN_GATE_REASON = "plugin_gate"

@dataclass
class GateResult:
    """Gate 决策结果。"""

    blocked: bool
    reason: str
    base_score: float | None = None
    context_as_fallback_open: bool = False

class _AnyActionGate(Protocol):
    def should_act(
        self,
        *,
        now_utc: datetime,
        last_user_at: datetime | None,
    ) -> tuple[bool, Any]: ...

class _StateStoreLike(Protocol):
    """state_store 最小协议：冷却窗口 + 上下文回退频控查询。"""

    def count_deliveries_in_window(
        self, session_key: str, hours: float,
    ) -> int: ...

    def get_last_context_only_at(
        self, session_key: str,
    ) -> datetime | None: ...

    def count_context_only_in_window(
        self, session_key: str, window_hours: float = 24,
    ) -> int: ...

class ProactiveGateChain:
    """主动推送五段式准入链。"""

    def __init__(
        self,
        *,
        cfg: Any,
        session_key: str,
        state_store: _StateStoreLike,
        any_action_gate: _AnyActionGate | None = None,
        last_user_at_fn: Callable[[], datetime | None] = lambda: None,
        passive_busy_fn: Callable[[str], bool] | None = None,
        rng: Any = None,
    ) -> None:
        self._cfg = cfg
        self._session_key = session_key
        self._state_store = state_store
        self._any_action_gate = any_action_gate
        self._last_user_at_fn = last_user_at_fn
        self._passive_busy_fn = passive_busy_fn
        # 缺省 random.Random 实例
        if rng is None:
            import random
            rng = random.Random()
        self._rng = rng

    def check(self, ctx: AgentTickContext) -> GateResult:
        """按顺序检查五个 gate；任一不过即 blocked。"""
        if not str(getattr(self._cfg, "default_chat_id", "") or "").strip():
            logger.debug("[proactive.gate] no chat_id -> blocked")
            return GateResult(blocked=True, reason="no_target", base_score=None)

        if self._passive_busy_fn and self._passive_busy_fn(self._session_key):
            logger.debug("[proactive.gate] passive_busy -> blocked")
            return GateResult(blocked=True, reason="busy", base_score=None)

        cooldown = float(
            getattr(self._cfg, "agent_tick_delivery_cooldown_hours", 1) or 0
        )
        try:
            recent_count = self._state_store.count_deliveries_in_window(
                self._session_key, cooldown,
            )
        except Exception as exc:
            logger.warning("[proactive.gate] count_deliveries 失败: %s", exc)
            recent_count = 0
        if recent_count > 0:
            logger.debug("[proactive.gate] cooldown -> blocked")
            return GateResult(blocked=True, reason="cooldown", base_score=None)

        if self._any_action_gate is not None:
            try:
                should_act, meta = self._any_action_gate.should_act(
                    now_utc=ctx.now_utc,
                    last_user_at=self._last_user_at_fn(),
                )
            except Exception as exc:
                logger.warning("[proactive.gate] anyaction 失败: %s", exc)
                should_act, meta = True, None
            if not should_act:
                logger.debug("[proactive.gate] anyaction -> blocked meta=%s", meta)
                return GateResult(blocked=True, reason="presence", base_score=None)

        fallback_open = self._context_fallback_open(ctx)
        return GateResult(
            blocked=False,
            reason="passed",
            base_score=None,
            context_as_fallback_open=fallback_open,
        )

    def _context_fallback_open(self, ctx: AgentTickContext) -> bool:
        """上下文回退窗口是否开启：先按概率抽样，再做频控。

        频控两道闸：距上次回退发送不足 context_only_min_interval_hours
        不开；24 小时内回退次数达到 context_only_daily_max 不开。
        频控查询失败时按不开启处理（宁可少打扰）。
        """
        prob = float(getattr(self._cfg, "agent_tick_context_prob", 0.0) or 0.0)
        if prob <= 0 or self._rng.random() >= prob:
            return False
        try:
            last_at = self._state_store.get_last_context_only_at(self._session_key)
            count_24h = self._state_store.count_context_only_in_window(
                self._session_key, window_hours=24,
            )
            min_interval_hours = float(
                getattr(self._cfg, "context_only_min_interval_hours", 0) or 0
            )
            if last_at is not None:
                elapsed = (ctx.now_utc - last_at).total_seconds()
                if elapsed < min_interval_hours * 3600:
                    return False
            daily_max = int(
                getattr(self._cfg, "context_only_daily_max", 0) or 0
            )
            return int(count_24h) < daily_max
        except Exception as exc:
            logger.warning(
                "[proactive.gate] 上下文回退频控查询失败，本次不开启: %s", exc
            )
            return False


class ProactiveAdmissionModule:
    """gate 阶段的准入选通：准入链 + 插件 gate 概率。

    应排在 gate 阶段所有插件 gate 之后执行（它们写入的通过概率
    在这里才被执行）。被拦时 frame.halted 置位，后续阶段全部跳过。
    """

    slot = "proactive.gate.admission"
    phase = "proactive.gate"

    def __init__(
        self,
        chain: ProactiveGateChain,
        *,
        audit: TickAudit | None = None,
        rng: Any = None,
    ) -> None:
        self._chain = chain
        self._audit = audit or TickAudit()
        self._rng = rng if rng is not None else random.Random()

    async def run(self, frame: ProactiveFrame) -> ProactiveFrame:
        ctx = AgentTickContext(
            session_key=frame.input.session_key,
            now_utc=frame.input.started_at,
        )
        gate = self._chain.check(ctx)
        if not gate.blocked:
            gate = self._plugin_gate(frame, gate)

        frame.slots[SLOT_TICK_CTX] = ctx
        ctx.context_as_fallback_open = gate.context_as_fallback_open
        frame.slots[SLOT_CONTEXT_FALLBACK_OPEN] = gate.context_as_fallback_open
        frame.slots[SLOT_ADMISSION_BLOCKED] = gate.blocked
        frame.slots[SLOT_ADMISSION_REASON] = gate.reason
        frame.output = ProactiveTickResult(base_score=gate.base_score)

        if gate.blocked:
            logger.info("[proactive.gate] 准入未通过: %s", gate.reason)
            self._audit.gate_exit(ctx, gate.reason)
            frame.halted = True
        else:
            self._audit.start(ctx)
        return frame

    def _plugin_gate(
        self, frame: ProactiveFrame, gate: GateResult
    ) -> GateResult:
        """执行插件 gate 留下的通过概率（未写入则原样放行）。"""
        probability = frame.slots.get(SLOT_PLUGIN_PASS_PROBABILITY)
        if probability is None:
            return gate
        try:
            passed = self._rng.random() < float(probability)
        except (TypeError, ValueError):
            passed = True
        if passed:
            return gate
        reason = str(
            frame.slots.get(SLOT_PLUGIN_GATE_REASON)
            or DEFAULT_PLUGIN_GATE_REASON
        )
        return GateResult(
            blocked=True,
            reason=reason,
            base_score=None,
            context_as_fallback_open=False,
        )
