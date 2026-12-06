"""主动链路 agent 裁决循环 —— LLM 工具循环 + 完整性兜底。

机制：
  1. 主循环：反复让 LLM 从工具 schema 中挑一个工具执行，直到
     finish_turn 落子（terminal_action 置位）或步数封顶 / LLM 弃权
  2. 完整性兜底：decision=skip 但仍有内容未分类 → 重置终止状态，
     注入【系统提示】要求逐条 mark_*，最多补 5 轮
     （防止 LLM 用 skip 偷懒逃避分类义务）
  3. 反思催促：已标 interesting 却没有落子 → 注入提示要求
     message_push + finish_turn(reply) 或明确 skip，最多补 3 轮
     （防止分类后光读不写、循环空转耗尽步数）

工具执行错误（协议违规 ValueError）回填 {"error": ...} 消息后停止
本轮循环，交由兜底阶段接手。

LLM 选工具的函数以 tool_pick_fn 注入：
    tool_pick_fn(messages, schemas, tool_choice) -> {id, name, input} | None
返回 None 表示模型不再调用工具（弃权）。
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Awaitable, Sequence

from initiative.proactive_agent_tools import (
    AGENT_TOOL_SCHEMAS,
    AgentToolDeps,
    execute_agent_tool,
)
from initiative.proactive_tick_context import AgentTickContext

logger = logging.getLogger(__name__)

ToolPickFn = Callable[[list[dict], Sequence[dict], Any], Awaitable[dict | None]]
RecordStepFn = Callable[..., None]

COMPLETENESS_MAX_ROUNDS = 5
REFLECTION_MAX_ROUNDS = 3


class AgentJudgeLoop:
    """裁决阶段的工具循环驱动器。"""

    def __init__(
        self,
        *,
        tool_pick_fn: ToolPickFn,
        tool_deps: AgentToolDeps,
        max_steps: int = 12,
        session_key: str = "",
        record_step_fn: RecordStepFn | None = None,
    ) -> None:
        self._tool_pick_fn = tool_pick_fn
        self._tool_deps = tool_deps
        self._max_steps = max_steps
        self._session_key = session_key
        self._record_step_fn = record_step_fn

    async def evaluate(
        self,
        ctx: AgentTickContext,
        messages: list[dict],
        *,
        content_meta: list[dict] | None = None,
    ) -> None:
        """驱动整个裁决循环；结果写入 ctx 的终止状态字段。"""
        while ctx.steps_taken < self._max_steps:
            ok = await self._run_step(messages, ctx, loop_tag="loop")
            if not ok:
                break
            if ctx.terminal_action is not None:
                break

        await self._completeness_pass(ctx, messages, content_meta)
        await self._reflection_pass(ctx, messages)

    # ── 完整性兜底：skip 逃不掉分类义务 ─────────────────────────────

    async def _completeness_pass(
        self,
        ctx: AgentTickContext,
        messages: list[dict],
        content_meta: list[dict] | None,
    ) -> None:
        if ctx.terminal_action != "skip" or not content_meta:
            return
        all_content_ids = {str(m.get("id") or "") for m in content_meta}
        all_content_ids.discard("")
        classified = ctx.interesting_item_ids | ctx.discarded_item_ids
        unclassified = all_content_ids - classified
        if not unclassified:
            return
        # 重置终止状态，强制补分类
        ctx.terminal_action = None
        ctx.skip_reason = ""
        ctx.skip_note = ""
        titles_hint = "; ".join(
            f"{m.get('id')}（{str(m.get('title', ''))[:40]}）"
            for m in content_meta
            if m.get("id") in unclassified
        )
        messages.append({
            "role": "user",
            "content": (
                f"【系统提示】以下 {len(unclassified)} 个条目尚未完成分类：\n"
                f"{titles_hint}\n"
                "请对每条调用 mark_interesting 或 mark_not_interesting，"
                "全部分类完毕后再调用 message_push + "
                "finish_turn(decision=reply)，或 "
                "finish_turn(decision=skip, reason=...)。"
            ),
        })
        logger.info(
            "[judge_loop] 完整性兜底：%d 条未分类，重置终止状态",
            len(unclassified),
        )
        for _ in range(COMPLETENESS_MAX_ROUNDS):
            if (
                ctx.terminal_action is not None
                or ctx.steps_taken >= self._max_steps
            ):
                break
            ok = await self._run_step(messages, ctx, loop_tag="complete")
            if not ok:
                break

    # ── 反思催促：分类了就必须落子 ─────────────────────────────────

    async def _reflection_pass(
        self, ctx: AgentTickContext, messages: list[dict]
    ) -> None:
        if ctx.terminal_action is not None or not ctx.interesting_item_ids:
            return
        if ctx.steps_taken >= self._max_steps:
            return
        ids_str = ", ".join(sorted(ctx.interesting_item_ids))
        messages.append({
            "role": "user",
            "content": (
                f"【系统提示】你已将以下条目标记为 interesting：{ids_str}。\n"
                "你必须现在调用 message_push 撰写推送，然后调用 "
                "finish_turn(decision=reply)；或直接调用 "
                "finish_turn(decision=skip, reason=...)。不允许直接结束。"
            ),
        })
        logger.info(
            "[judge_loop] 反思催促：interesting=%d，注入提示",
            len(ctx.interesting_item_ids),
        )
        for _ in range(REFLECTION_MAX_ROUNDS):
            if (
                ctx.terminal_action is not None
                or ctx.steps_taken >= self._max_steps
            ):
                break
            ok = await self._run_step(messages, ctx, loop_tag="reflect")
            if not ok:
                break

    # ── 单步执行 ────────────────────────────────────────────────────

    async def _run_step(
        self, messages: list[dict], ctx: AgentTickContext, *, loop_tag: str
    ) -> bool:
        tool_call = await self._tool_pick_fn(
            messages, AGENT_TOOL_SCHEMAS, "auto"
        )
        if tool_call is None:
            logger.warning(
                "[judge_loop] %s: 模型弃权（step=%d），停止",
                loop_tag, ctx.steps_taken,
            )
            return False
        tool_name = str(tool_call.get("name", "") or "")
        tool_args = tool_call.get("input") or {}
        call_id = str(
            tool_call.get("id") or f"call_{ctx.steps_taken + 1}"
        )
        error = False
        try:
            result = await execute_agent_tool(
                tool_name, tool_args, ctx, self._tool_deps
            )
        except ValueError as exc:
            result = json.dumps({"error": str(exc)}, ensure_ascii=False)
            error = True
        logger.info(
            "[judge_loop] %s step=%d tool=%s error=%s",
            loop_tag, ctx.steps_taken + 1, tool_name, error,
        )
        if self._record_step_fn is not None:
            self._record_step_fn(
                ctx,
                phase=f"{loop_tag}:error" if error else loop_tag,
                tool_name=tool_name,
                tool_call_id=call_id,
                tool_args=tool_args,
                tool_result_text=result,
            )
        self._append_tool_messages(
            messages,
            tool_name=tool_name,
            tool_args=tool_args,
            tool_call_id=call_id,
            result=result,
        )
        return not error

    # ── 消息回填（OpenAI 兼容格式）─────────────────────────────────

    @staticmethod
    def _append_tool_messages(
        messages: list[dict],
        *,
        tool_name: str,
        tool_args: dict,
        tool_call_id: str,
        result: str,
    ) -> None:
        messages.append({
            "role": "assistant",
            "content": f"调用工具 {tool_name}",
            "tool_calls": [{
                "id": tool_call_id,
                "type": "function",
                "function": {
                    "name": tool_name,
                    "arguments": json.dumps(
                        tool_args, ensure_ascii=False
                    ),
                },
            }],
        })
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": result,
        })
