"""主动链路 tick 审计 —— 每轮 tick 的开始 / 步骤 / 收尾落库。

设计思想：

  - TickAudit 把一轮 tick 的关键节点写进状态库的 tick_runs / tick_steps：
      start(ctx)            准入通过后登记开始
      gate_exit(ctx, reason) 准入被拦时一步登记（带拦截原因的完整记录）
      step(ctx, ...)        每次工具调用后登记步骤（含分类集合的即时快照）
      finish(ctx, frame)    收尾：终止动作 / 跳过原因 / 步数 / 三路计数 /
                            分类 id / 最终消息 / 投递状态 / 插件效应
  - 插件效应：frame.slots 中 proactive:effect:* 的 dict 按键名排序汇总
  - 状态库缺席 → 全部 no-op；写库异常只告警，绝不影响 tick 主流程
  - 一轮只收尾一次（同一 tick 的重复收尾调用忽略）

状态库用 duck typing（ProactiveStateStore 或等价对象）。
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from initiative.proactive_tick_context import AgentTickContext

logger = logging.getLogger(__name__)

EFFECT_SLOT_PREFIX = "proactive:effect:"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def collect_effects(slots: dict[str, Any]) -> list[dict[str, Any]]:
    """汇总 frame.slots 里的插件效应（键名排序，保持稳定）。"""
    return [
        dict(value)
        for key, value in sorted(slots.items())
        if key.startswith(EFFECT_SLOT_PREFIX) and isinstance(value, dict)
    ]


class TickAudit:
    """一轮 tick 的审计记录器。

    一个实例可服务多轮 tick（引擎只建一次）；"只收尾一次"按 tick_id 判定。
    """

    def __init__(self, state_store: Any | None = None) -> None:
        self._store = state_store
        self._finished_tick_id: str | None = None

    @property
    def enabled(self) -> bool:
        return self._store is not None

    def is_finished(self, ctx: AgentTickContext) -> bool:
        return ctx.tick_id == self._finished_tick_id

    def start(self, ctx: AgentTickContext) -> None:
        """登记本轮开始。"""
        if self._store is None:
            return
        try:
            self._store.record_tick_run_start(
                tick_id=ctx.tick_id,
                session_key=ctx.session_key,
                started_at=ctx.now_utc.isoformat(),
            )
        except Exception as exc:
            logger.warning("[audit] tick 开始登记失败: %s", exc)

    def gate_exit(self, ctx: AgentTickContext, reason: str) -> None:
        """准入被拦：只留一条带拦截原因的记录。"""
        self._write_finish(
            ctx,
            started_at=ctx.now_utc.isoformat(),
            gate_exit=reason,
            effects=[],
        )

    def step(
        self,
        ctx: AgentTickContext,
        *,
        phase: str,
        tool_name: str,
        tool_call_id: str,
        tool_args: dict[str, Any],
        tool_result_text: str,
    ) -> None:
        """登记一次工具调用步骤。"""
        if self._store is None:
            return
        try:
            self._store.record_tick_step(
                tick_id=ctx.tick_id,
                step_index=ctx.steps_taken,
                phase=phase,
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                tool_args=dict(tool_args or {}),
                tool_result_text=str(tool_result_text),
                terminal_action_after=ctx.terminal_action,
                skip_reason_after=ctx.skip_reason,
                interesting_ids_after=sorted(ctx.interesting_item_ids),
                discarded_ids_after=sorted(ctx.discarded_item_ids),
                cited_ids_after=list(ctx.cited_item_ids),
                final_message_after=ctx.final_message,
            )
        except Exception as exc:
            logger.warning("[audit] tick 步骤登记失败: %s", exc)

    def finish(
        self,
        ctx: AgentTickContext,
        slots: dict[str, Any] | None = None,
        *,
        delivery_status: str = "",
        drift_entered: bool = False,
    ) -> None:
        """登记本轮收尾（含插件效应与投递状态）。"""
        self._write_finish(
            ctx,
            started_at=ctx.now_utc.isoformat(),
            delivery_status=delivery_status,
            drift_entered=drift_entered,
            effects=collect_effects(slots or {}),
        )

    def _write_finish(
        self,
        ctx: AgentTickContext,
        *,
        started_at: str,
        gate_exit: str | None = None,
        delivery_status: str = "",
        drift_entered: bool = False,
        effects: list[dict[str, Any]] | None = None,
    ) -> None:
        if self._store is None or ctx.tick_id == self._finished_tick_id:
            return
        self._finished_tick_id = ctx.tick_id
        try:
            self._store.record_tick_run_finish(
                tick_id=ctx.tick_id,
                session_key=ctx.session_key,
                started_at=started_at,
                finished_at=_utcnow().isoformat(),
                gate_exit=gate_exit,
                terminal_action=ctx.terminal_action,
                skip_reason=ctx.skip_reason,
                steps_taken=ctx.steps_taken,
                alert_count=len(ctx.fetched_alerts),
                content_count=len(ctx.fetched_contents),
                context_count=len(ctx.fetched_context),
                interesting_ids=sorted(ctx.interesting_item_ids),
                discarded_ids=sorted(ctx.discarded_item_ids),
                cited_ids=list(ctx.cited_item_ids),
                drift_entered=drift_entered,
                final_message=ctx.final_message,
                delivery_status=delivery_status,
                effects=effects or [],
            )
        except Exception as exc:
            logger.warning("[audit] tick 收尾登记失败: %s", exc)
