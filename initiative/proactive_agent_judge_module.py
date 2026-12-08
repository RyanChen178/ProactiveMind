"""主动链路 agent 裁决接线 —— LLM 工具循环挂进 judge 阶段。

职责边界：
  - build_tool_pick_fn：把 LLMProvider.chat 适配成裁决循环需要的
    "返回首个工具调用" 薄接口（无工具调用 → None，视为模型弃权）
  - AgentJudgeModule：judge 阶段的 phase 壳，一轮做四件事：
      1. 从 gateway 预取 slots 还原 AgentTickContext
      2. 用 prompt 阶段产出的系统提示词 + 运行时上下文拼初始消息
      3. 驱动 AgentJudgeLoop（主循环 + 完整性兜底 + 反思催促）
      4. 把终止状态写回 slots，交给 resolve 阶段复核、deliver 发送

slot 契约（写入）：
  terminal_action / final_message / cited_item_ids / skip_reason
      —— resolve 阶段的既有输入
  interesting_item_ids / discarded_item_ids
      —— 内容分类结果（ack 计划分级用）
  judge:steps / judge:error
      —— 审计信息

裁决阶段自身异常不炸整轮：降级为 skip 走完剩余阶段。
"""

from __future__ import annotations

import logging
from typing import Any

from initiative.proactive_judge_loop import AgentJudgeLoop
from initiative.proactive_agent_tools import AgentToolDeps
from initiative.proactive_frame import ProactiveFrame
from initiative.proactive_prompt import SLOT_PROMPT_CONTEXT, SLOT_PROMPT_SYSTEM
from initiative.proactive_tick_context import AgentTickContext

logger = logging.getLogger(__name__)

# gateway 预取 slots（kernel 注入）
SLOT_ALERTS = "proactive:alerts"
SLOT_CONTENT_META = "proactive:content_meta"
SLOT_CONTENT_STORE = "proactive:content_store"
SLOT_CONTEXT_ROWS = "proactive:context"

# 审计 slots
SLOT_JUDGE_STEPS = "judge:steps"
SLOT_JUDGE_ERROR = "judge:error"


def build_tool_pick_fn(provider: Any, max_tokens: int | None = None):
    """把 provider.chat 包成裁决循环的选工具接口。

    provider 需实现 async chat(messages, tools=..., max_tokens=...)
    → 对象含 tool_calls 列表（每项有 id / name / arguments）。
    """

    async def tool_pick_fn(
        messages: list[dict], schemas: list[dict], tool_choice: Any = "auto"
    ) -> dict | None:
        resp = await provider.chat(
            messages, tools=list(schemas), max_tokens=max_tokens
        )
        tool_calls = getattr(resp, "tool_calls", None) or []
        if not tool_calls:
            text = str(getattr(resp, "content", "") or "").strip()
            logger.warning(
                "[judge_module] 模型未返回工具调用（text=%r）",
                text[:200] if text else "(空)",
            )
            return None
        call = tool_calls[0]
        return {
            "id": getattr(call, "id", "") or "",
            "name": getattr(call, "name", ""),
            "input": dict(getattr(call, "arguments", {}) or {}),
        }

    return tool_pick_fn


class AgentJudgeModule:
    """judge 阶段壳：驱动 agent 裁决循环并回写终止状态。"""

    slot = "judge"
    phase = "proactive.judge"

    def __init__(
        self,
        *,
        tool_pick_fn,
        tool_deps: AgentToolDeps | None = None,
        max_steps: int = 12,
    ) -> None:
        self._tool_pick_fn = tool_pick_fn
        self._tool_deps = tool_deps or AgentToolDeps()
        self._max_steps = max_steps

    async def run(self, frame: ProactiveFrame) -> ProactiveFrame:
        try:
            await self._evaluate(frame)
        except Exception as exc:
            # 裁决失败不炸整轮：降级 skip，让 resolve/deliver 正常收尾
            logger.warning("[judge_module] 裁决异常，降级 skip: %s", exc)
            frame.slots["terminal_action"] = ""
            frame.slots["final_message"] = ""
            frame.slots["skip_reason"] = "other"
            frame.slots["cited_item_ids"] = []
            frame.slots[SLOT_JUDGE_ERROR] = str(exc)
        return frame

    async def _evaluate(self, frame: ProactiveFrame) -> None:
        # 1. 还原 tick 上下文（gateway 预取 → ctx）
        ctx = AgentTickContext(session_key=frame.input.session_key)
        alerts = frame.slots.get(SLOT_ALERTS) or []
        content_meta = frame.slots.get(SLOT_CONTENT_META) or []
        content_store = frame.slots.get(SLOT_CONTENT_STORE) or {}
        context_rows = frame.slots.get(SLOT_CONTEXT_ROWS) or []
        ctx.mark_alerts_prefetched(list(alerts))
        ctx.mark_contents_prefetched(list(content_meta), dict(content_store))
        ctx.mark_context_prefetched(list(context_rows))

        # 2. 初始消息：系统提示词 + 运行时上下文
        messages: list[dict] = []
        system_prompt = str(frame.slots.get(SLOT_PROMPT_SYSTEM) or "")
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        context_text = str(frame.slots.get(SLOT_PROMPT_CONTEXT) or "")
        if context_text:
            messages.append({"role": "user", "content": context_text})

        # 3. 驱动裁决循环
        loop = AgentJudgeLoop(
            tool_pick_fn=self._tool_pick_fn,
            tool_deps=self._tool_deps,
            max_steps=self._max_steps,
            session_key=frame.input.session_key,
        )
        await loop.evaluate(ctx, messages, content_meta=list(content_meta))

        # 4. 终止状态回写（resolve 阶段消费）
        frame.slots["terminal_action"] = ctx.terminal_action or ""
        frame.slots["final_message"] = ctx.final_message
        frame.slots["cited_item_ids"] = list(ctx.cited_item_ids)
        frame.slots["skip_reason"] = ctx.skip_reason
        frame.slots["interesting_item_ids"] = sorted(ctx.interesting_item_ids)
        frame.slots["discarded_item_ids"] = sorted(ctx.discarded_item_ids)
        frame.slots[SLOT_JUDGE_STEPS] = ctx.steps_taken
        frame.slots.pop(SLOT_JUDGE_ERROR, None)
