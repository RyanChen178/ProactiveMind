"""主动链路 agent 裁决接线 —— LLM 工具循环挂进 judge 阶段。

职责边界：
  - build_tool_pick_fn：把 LLMProvider.chat 适配成裁决循环需要的
    "返回首个工具调用" 薄接口（无工具调用 → None，视为模型弃权）
  - AgentJudgeModule：judge 阶段的 phase 壳，一轮做五件事：
      1. 取本轮共享的 tick 上下文，把三路预取数据灌进去
         （告警 / 内容元数据统一补齐 ack_server + event_id 复合键）
      2. 用 prompt 阶段产出的系统提示词 + 运行时上下文 + 开场指令
         拼初始消息
      3. 驱动 AgentJudgeLoop（主循环 + 完整性兜底 + 反思催促），
         每个工具步骤同步进审计流水
      4. 把终止状态写回 slots，交给 resolve 阶段复核、deliver 发送
      5. 判定为 reply 时通知频控记账（配额 / 最小间隔）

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
from datetime import datetime
from typing import Any, Callable

from initiative.proactive_judge_loop import AgentJudgeLoop
from initiative.proactive_agent_tools import AgentToolDeps
from initiative.proactive_audit import TickAudit
from initiative.proactive_frame import ProactiveFrame, ProactiveTickResult
from initiative.proactive_prompt import SLOT_PROMPT_CONTEXT, SLOT_PROMPT_SYSTEM
from initiative.proactive_tick_context import (
    SLOT_TICK_CTX,
    AgentTickContext,
    ensure_tick_context,
)

logger = logging.getLogger(__name__)

# gateway 预取 slots（kernel 注入）
SLOT_ALERTS = "proactive:alerts"
SLOT_CONTENT_META = "proactive:content_meta"
SLOT_CONTENT_STORE = "proactive:content_store"
SLOT_CONTEXT_ROWS = "proactive:context"

# 审计 slots
SLOT_JUDGE_STEPS = "judge:steps"
SLOT_JUDGE_ERROR = "judge:error"

# 开场指令：告诉模型本轮的工作方式与收尾协议
KICKOFF_MESSAGE = (
    "开始本轮主动推送处理。请基于上面的候选内容与规则，"
    "通过工具逐步完成分类，最后用 message_push 加 "
    "finish_turn(decision=reply) 提交推送，或用 "
    "finish_turn(decision=skip, reason=...) 静默收尾。"
)

_ID_FIELDS = ("event_id", "id", "item_id")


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


def split_compound_id(value: Any) -> tuple[str, str]:
    """把 "server:id" 拆成 (server, id)；不是复合键时 server 为空串。"""
    text = str(value or "")
    if ":" in text:
        server, item_id = text.split(":", 1)
        return server, item_id
    return "", text


def normalize_alerts(alerts: Any) -> list[dict[str, Any]]:
    """告警行补齐 ack_server / event_id（缺 ack_server 时退回 source）。"""
    rows: list[dict[str, Any]] = []
    for item in alerts or []:
        if not isinstance(item, dict):
            continue
        row = dict(item)
        if not str(row.get("ack_server") or "").strip():
            row["ack_server"] = str(row.get("source") or "")
        if not str(row.get("event_id") or "").strip():
            for name in _ID_FIELDS:
                if str(row.get(name) or "").strip():
                    row["event_id"] = str(row[name])
                    break
        rows.append(row)
    return rows


def normalize_content_meta(meta: Any) -> tuple[list[dict], list[dict]]:
    """内容元数据 → (统一 id 的元数据列表, 含 ack_server / event_id 的行)。

    id 统一成复合键 "{server}:{id}"：裸 id 的 server 依次取
    ack_server / source；两者都没有时保持裸 id。
    """
    metas: list[dict] = []
    rows: list[dict] = []
    for item in meta or []:
        if not isinstance(item, dict):
            continue
        meta_row = dict(item)
        raw_id = ""
        for name in _ID_FIELDS:
            if str(meta_row.get(name) or "").strip():
                raw_id = str(meta_row[name]).strip()
                break
        server, event_id = split_compound_id(raw_id)
        if not server:
            server = str(
                meta_row.get("ack_server") or meta_row.get("source") or ""
            ).strip()
        compound_id = f"{server}:{event_id}" if server else event_id
        meta_row["id"] = compound_id
        metas.append(meta_row)
        rows.append({
            "id": event_id,
            "event_id": event_id,
            "ack_server": server,
            "title": str(meta_row.get("title") or ""),
            "source": str(meta_row.get("source") or ""),
            "url": str(meta_row.get("url") or ""),
            "published_at": str(meta_row.get("published_at") or ""),
        })
    return metas, rows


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
        audit: TickAudit | None = None,
        record_action_fn: Callable[[datetime], None] | None = None,
    ) -> None:
        self._tool_pick_fn = tool_pick_fn
        self._tool_deps = tool_deps or AgentToolDeps()
        self._max_steps = max_steps
        self._audit = audit or TickAudit()
        self._record_action_fn = record_action_fn

    async def run(self, frame: ProactiveFrame) -> ProactiveFrame:
        try:
            await self._evaluate(frame)
        except Exception as exc:
            # 裁决失败不炸整轮：降级 skip，让 resolve/deliver 正常收尾
            logger.warning("[judge_module] 裁决异常，降级 skip: %s", exc)
            ctx = ensure_tick_context(frame)
            ctx.terminal_action = "skip"
            ctx.skip_reason = "other"
            ctx.final_message = ""
            ctx.cited_item_ids = []
            self._write_back(frame, ctx)
            frame.slots[SLOT_JUDGE_ERROR] = str(exc)
        # 走过裁决即算完成一轮完整评估：分数记 0.0（下一轮走长间隔档）
        frame.output = ProactiveTickResult(base_score=0.0)
        return frame

    async def _evaluate(self, frame: ProactiveFrame) -> None:
        # 1. 本轮共享上下文 + 三路预取数据
        ctx = ensure_tick_context(frame)
        alerts = normalize_alerts(frame.slots.get(SLOT_ALERTS) or [])
        content_meta, content_rows = normalize_content_meta(
            frame.slots.get(SLOT_CONTENT_META) or []
        )
        content_store = frame.slots.get(SLOT_CONTENT_STORE) or {}
        ctx.mark_alerts_prefetched(alerts)
        ctx.mark_contents_prefetched(content_rows, dict(content_store))
        ctx.mark_context_prefetched(
            list(frame.slots.get(SLOT_CONTEXT_ROWS) or [])
        )

        # 2. 初始消息：系统提示词 + 运行时上下文 + 开场指令
        messages: list[dict] = []
        system_prompt = str(frame.slots.get(SLOT_PROMPT_SYSTEM) or "")
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        context_text = str(frame.slots.get(SLOT_PROMPT_CONTEXT) or "")
        if context_text:
            messages.append({"role": "user", "content": context_text})
        messages.append({"role": "user", "content": KICKOFF_MESSAGE})

        # 3. 驱动裁决循环（每个工具步骤进审计流水）
        loop = AgentJudgeLoop(
            tool_pick_fn=self._tool_pick_fn,
            tool_deps=self._tool_deps,
            max_steps=self._max_steps,
            session_key=ctx.session_key,
            record_step_fn=self._audit.step,
        )
        await loop.evaluate(ctx, messages, content_meta=content_meta)

        # 4. 终止状态回写（resolve 阶段消费）
        self._write_back(frame, ctx)

        # 5. 判定为 reply → 通知频控记账
        if ctx.terminal_action == "reply" and self._record_action_fn is not None:
            try:
                self._record_action_fn(ctx.now_utc)
            except Exception as exc:
                logger.warning("[judge_module] 频控记账失败: %s", exc)

    @staticmethod
    def _write_back(frame: ProactiveFrame, ctx: AgentTickContext) -> None:
        frame.slots[SLOT_TICK_CTX] = ctx
        frame.slots["terminal_action"] = ctx.terminal_action or ""
        frame.slots["final_message"] = ctx.final_message
        frame.slots["cited_item_ids"] = list(ctx.cited_item_ids)
        frame.slots["skip_reason"] = ctx.skip_reason
        frame.slots["interesting_item_ids"] = sorted(ctx.interesting_item_ids)
        frame.slots["discarded_item_ids"] = sorted(ctx.discarded_item_ids)
        frame.slots[SLOT_JUDGE_STEPS] = ctx.steps_taken
        frame.slots.pop(SLOT_JUDGE_ERROR, None)
