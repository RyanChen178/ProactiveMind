"""agent 裁决接线模块测试：tool_pick 适配 + judge 阶段壳。"""

from __future__ import annotations

import unittest
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import MagicMock

from initiative.proactive_agent_judge_module import (
    KICKOFF_MESSAGE,
    SLOT_JUDGE_ERROR,
    SLOT_JUDGE_STEPS,
    AgentJudgeModule,
    build_tool_pick_fn,
    normalize_alerts,
    normalize_content_meta,
    split_compound_id,
)
from initiative.proactive_frame import ProactiveTickResult, new_frame
from initiative.proactive_tick_context import AgentTickContext


@dataclass
class _ToolCall:
    id: str
    name: str
    arguments: dict = field(default_factory=dict)


@dataclass
class _Resp:
    content: str = ""
    tool_calls: list = field(default_factory=list)


class _FakeProvider:
    def __init__(self, responses: list):
        self._responses = list(responses)
        self.calls: list[dict] = []

    async def chat(self, messages, tools=None, max_tokens=None):
        self.calls.append(
            {"messages": list(messages), "tools": tools, "max": max_tokens}
        )
        return self._responses.pop(0)


class BuildToolPickFnTest(unittest.IsolatedAsyncioTestCase):
    async def test_first_tool_call_mapped(self) -> None:
        provider = _FakeProvider([
            _Resp(tool_calls=[_ToolCall("id1", "get_alert_events", {})]),
        ])
        picker = build_tool_pick_fn(provider, max_tokens=777)
        picked = await picker(
            [{"role": "user", "content": "hi"}],
            [{"type": "function", "function": {"name": "x"}}],
        )
        self.assertEqual(
            picked, {"id": "id1", "name": "get_alert_events", "input": {}}
        )
        # provider 收到 schemas 与 max_tokens 透传
        self.assertEqual(len(provider.calls[0]["tools"]), 1)
        self.assertEqual(provider.calls[0]["max"], 777)

    async def test_no_tool_call_returns_none(self) -> None:
        provider = _FakeProvider([_Resp(content="我只想聊聊")])
        picker = build_tool_pick_fn(provider)
        picked = await picker([], [])
        self.assertIsNone(picked)

    async def test_empty_tool_calls_returns_none(self) -> None:
        provider = _FakeProvider([_Resp()])
        picker = build_tool_pick_fn(provider)
        self.assertIsNone(await picker([], []))


def _frame_with_gateway_data() -> Any:
    frame = new_frame("web:u1", {
        "proactive:alerts": [
            {"ack_server": "alarm", "event_id": "a1", "title": "告警"},
        ],
        "proactive:content_meta": [
            {"id": "feed:c1", "title": "CS 赛果"},
            {"id": "feed:c2", "title": "星座运势"},
        ],
        "proactive:content_store": {"feed:c1": "NAVI 夺冠", "feed:c2": ""},
        "proactive:context": [{"sleep_prob": 0.9}],
        "prompt:system": "你是主动推送助手",
        "prompt:context": "【运行时上下文】现在是早上",
    })
    return frame


def _scripted_picker(calls: list):
    seen: list[list[dict]] = []

    async def picker(messages, schemas, tool_choice="auto"):
        seen.append(list(messages))
        if not calls:
            return None
        return calls.pop(0)

    return picker, seen


class AgentJudgeModuleTest(unittest.IsolatedAsyncioTestCase):
    async def test_reply_flow_writes_terminal_slots(self) -> None:
        picker, seen = _scripted_picker([
            {"id": "1", "name": "mark_interesting",
             "input": {"item_ids": ["feed:c1"]}},
            {"id": "2", "name": "mark_not_interesting",
             "input": {"item_ids": ["feed:c2"]}},
            {"id": "3", "name": "message_push",
             "input": {"message": "NAVI 夺冠了", "evidence": ["feed:c1"]}},
            {"id": "4", "name": "finish_turn", "input": {"decision": "reply"}},
        ])
        module = AgentJudgeModule(tool_pick_fn=picker, max_steps=12)
        frame = _frame_with_gateway_data()
        await module.run(frame)

        self.assertEqual(frame.slots["terminal_action"], "reply")
        self.assertEqual(frame.slots["final_message"], "NAVI 夺冠了")
        self.assertEqual(frame.slots["cited_item_ids"], ["feed:c1"])
        self.assertEqual(
            frame.slots["interesting_item_ids"], ["feed:c1"]
        )
        self.assertEqual(frame.slots["discarded_item_ids"], ["feed:c2"])
        self.assertEqual(frame.slots[SLOT_JUDGE_STEPS], 4)
        self.assertNotIn(SLOT_JUDGE_ERROR, frame.slots)

    async def test_initial_messages_from_prompt_slots(self) -> None:
        picker, seen = _scripted_picker([
            {"id": "1", "name": "finish_turn",
             "input": {"decision": "skip", "reason": "no_content"}},
        ])
        module = AgentJudgeModule(tool_pick_fn=picker)
        frame = _frame_with_gateway_data()
        await module.run(frame)
        # 首次调用时初始消息 = system + user(context)
        first = seen[0]
        self.assertEqual(first[0]["role"], "system")
        self.assertEqual(first[0]["content"], "你是主动推送助手")
        self.assertEqual(first[1]["role"], "user")
        self.assertIn("运行时上下文", first[1]["content"])

    async def test_skip_flow(self) -> None:
        picker, _ = _scripted_picker([
            {"id": "1", "name": "mark_interesting",
             "input": {"item_ids": ["feed:c1"]}},
            {"id": "2", "name": "mark_not_interesting",
             "input": {"item_ids": ["feed:c2"]}},
            {"id": "3", "name": "finish_turn",
             "input": {"decision": "skip", "reason": "user_busy"}},
        ])
        module = AgentJudgeModule(tool_pick_fn=picker)
        frame = _frame_with_gateway_data()
        await module.run(frame)
        self.assertEqual(frame.slots["terminal_action"], "skip")
        self.assertEqual(frame.slots["skip_reason"], "user_busy")
        self.assertEqual(frame.slots["final_message"], "")

    async def test_empty_frame_degrades_to_unclassified_skip(self) -> None:
        """无 gateway 数据、模型直接弃权 → 未终止 → skip 兜底。"""
        picker, _ = _scripted_picker([None])
        module = AgentJudgeModule(tool_pick_fn=picker)
        frame = new_frame("web:u1", {"prompt:system": "sys"})
        await module.run(frame)
        self.assertEqual(frame.slots["terminal_action"], "")
        self.assertEqual(frame.slots["skip_reason"], "")

    async def test_picker_exception_degrades_to_skip(self) -> None:
        async def boom(messages, schemas, tool_choice="auto"):
            raise RuntimeError("provider 超时")

        module = AgentJudgeModule(tool_pick_fn=boom)
        frame = _frame_with_gateway_data()
        await module.run(frame)
        # 异常被模块吞掉，降级 skip 走完管线
        self.assertEqual(frame.slots["terminal_action"], "skip")
        self.assertEqual(frame.slots["skip_reason"], "other")
        self.assertIn("provider 超时", frame.slots[SLOT_JUDGE_ERROR])
        self.assertEqual(frame.slots["cited_item_ids"], [])
        # 走过裁决 → 分数记 0.0（下一轮走长间隔档）
        self.assertEqual(frame.output.base_score, 0.0)

    async def test_no_prompt_slots_still_runs(self) -> None:
        """prompt slots 缺席时初始消息只有开场指令，循环照常。"""
        picker, seen = _scripted_picker([
            {"id": "1", "name": "finish_turn",
             "input": {"decision": "skip", "reason": "no_content"}},
        ])
        module = AgentJudgeModule(tool_pick_fn=picker)
        frame = new_frame("web:u1", {})
        await module.run(frame)
        self.assertEqual(seen[0], [
            {"role": "user", "content": KICKOFF_MESSAGE},
        ])
        self.assertEqual(frame.slots["terminal_action"], "skip")

    async def test_kickoff_is_last_initial_message(self) -> None:
        """初始消息 = system + 运行时上下文 + 开场指令。"""
        picker, seen = _scripted_picker([
            {"id": "1", "name": "finish_turn",
             "input": {"decision": "skip", "reason": "no_content"}},
        ])
        module = AgentJudgeModule(tool_pick_fn=picker)
        await module.run(_frame_with_gateway_data())
        first = seen[0]
        self.assertEqual([m["role"] for m in first],
                         ["system", "user", "user"])
        self.assertEqual(first[-1]["content"], KICKOFF_MESSAGE)
        self.assertIn("finish_turn", KICKOFF_MESSAGE)

    async def test_base_score_zero_after_judge(self) -> None:
        picker, _ = _scripted_picker([
            {"id": "1", "name": "finish_turn",
             "input": {"decision": "skip", "reason": "no_content"}},
        ])
        frame = _frame_with_gateway_data()
        frame.output = ProactiveTickResult(base_score=None)  # 准入模块留的
        await AgentJudgeModule(tool_pick_fn=picker).run(frame)
        self.assertEqual(frame.output.base_score, 0.0)

    async def test_reuses_shared_tick_context(self) -> None:
        """准入模块已建好的上下文被复用（同一对象）。"""
        shared = AgentTickContext(session_key="web:u1")
        shared.context_as_fallback_open = True
        picker, _ = _scripted_picker([
            {"id": "1", "name": "get_context_data", "input": {}},
            {"id": "2", "name": "finish_turn",
             "input": {"decision": "skip", "reason": "no_content"}},
        ])
        frame = _frame_with_gateway_data()
        frame.slots["tick_ctx"] = shared
        await AgentJudgeModule(tool_pick_fn=picker).run(frame)
        self.assertIs(frame.slots["tick_ctx"], shared)
        self.assertTrue(shared.alerts_fetched)
        self.assertTrue(shared.contents_fetched)
        self.assertEqual(shared.steps_taken, 2)

    async def test_creates_context_with_fallback_flag(self) -> None:
        picker, _ = _scripted_picker([
            {"id": "1", "name": "finish_turn",
             "input": {"decision": "skip", "reason": "no_content"}},
        ])
        frame = new_frame("web:u1", {"context_as_fallback_open": True})
        await AgentJudgeModule(tool_pick_fn=picker).run(frame)
        self.assertTrue(frame.slots["tick_ctx"].context_as_fallback_open)

    async def test_bare_ids_normalized_to_compound(self) -> None:
        """本地数据源的裸 id + source → 复合键，分类与引用校验可用。"""
        picker, _ = _scripted_picker([
            {"id": "1", "name": "mark_interesting",
             "input": {"item_ids": ["feed:c9"]}},
            {"id": "2", "name": "message_push",
             "input": {"message": "推送", "evidence": ["feed:c9", "alarm:a1"]}},
            {"id": "3", "name": "finish_turn", "input": {"decision": "reply"}},
        ])
        frame = new_frame("web:u1", {
            "proactive:alerts": [{"id": "a1", "title": "告警", "source": "alarm"}],
            "proactive:content_meta": [{"id": "c9", "title": "T", "source": "feed"}],
            "proactive:content_store": {"feed:c9": "正文"},
        })
        await AgentJudgeModule(tool_pick_fn=picker).run(frame)
        self.assertEqual(frame.slots["terminal_action"], "reply")
        self.assertEqual(frame.slots["cited_item_ids"], ["feed:c9", "alarm:a1"])

    async def test_record_action_called_on_reply_only(self) -> None:
        calls: list = []
        script = [
            {"id": "1", "name": "message_push", "input": {"message": "推送"}},
            {"id": "2", "name": "finish_turn", "input": {"decision": "reply"}},
        ]
        picker, _ = _scripted_picker(script)
        module = AgentJudgeModule(
            tool_pick_fn=picker,
            record_action_fn=lambda now: calls.append(now),
        )
        frame = _frame_with_gateway_data()
        await module.run(frame)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0], frame.slots["tick_ctx"].now_utc)

        # skip 不记账
        calls.clear()
        picker, _ = _scripted_picker([
            {"id": "1", "name": "finish_turn",
             "input": {"decision": "skip", "reason": "no_content"}},
        ])
        frame = _frame_with_gateway_data()
        await AgentJudgeModule(
            tool_pick_fn=picker,
            record_action_fn=lambda now: calls.append(now),
        ).run(frame)
        self.assertEqual(calls, [])

    async def test_record_action_failure_not_fatal(self) -> None:
        def boom(now):
            raise RuntimeError("配额文件写不进去")

        picker, _ = _scripted_picker([
            {"id": "1", "name": "message_push", "input": {"message": "推送"}},
            {"id": "2", "name": "finish_turn", "input": {"decision": "reply"}},
        ])
        frame = _frame_with_gateway_data()
        await AgentJudgeModule(
            tool_pick_fn=picker, record_action_fn=boom,
        ).run(frame)
        self.assertEqual(frame.slots["terminal_action"], "reply")

    async def test_each_tool_step_goes_to_audit(self) -> None:
        audit = MagicMock()
        picker, _ = _scripted_picker([
            {"id": "1", "name": "get_alert_events", "input": {}},
            {"id": "2", "name": "finish_turn",
             "input": {"decision": "skip", "reason": "no_content"}},
        ])
        frame = _frame_with_gateway_data()
        await AgentJudgeModule(tool_pick_fn=picker, audit=audit).run(frame)
        self.assertEqual(audit.step.call_count, 2)
        first = audit.step.call_args_list[0].kwargs
        self.assertEqual(first["tool_name"], "get_alert_events")
        self.assertEqual(first["phase"], "loop")


class NormalizeTest(unittest.TestCase):
    def test_normalize_alerts_fills_server_and_event_id(self) -> None:
        rows = normalize_alerts([
            {"id": "a1", "title": "t", "source": "alarm"},
            {"ack_server": "s", "event_id": "e2", "title": "u"},
            "junk",
        ])
        self.assertEqual(rows[0]["ack_server"], "alarm")
        self.assertEqual(rows[0]["event_id"], "a1")
        self.assertEqual(rows[1]["ack_server"], "s")
        self.assertEqual(len(rows), 2)

    def test_normalize_content_meta_splits_compound(self) -> None:
        metas, rows = normalize_content_meta([
            {"id": "feed:c1", "title": "T", "source": "rss", "url": "u"},
            {"id": "c2", "title": "B", "source": "feed"},   # 裸 id + source
            {"id": "c3", "title": "C"},                      # 无来源
            "junk",
        ])
        self.assertEqual(metas[0]["id"], "feed:c1")
        self.assertEqual(rows[0]["ack_server"], "feed")
        self.assertEqual(rows[0]["event_id"], "c1")
        self.assertEqual(rows[0]["url"], "u")
        # 裸 id 借 source 拼成复合键
        self.assertEqual(metas[1]["id"], "feed:c2")
        self.assertEqual(rows[1]["ack_server"], "feed")
        self.assertEqual(rows[1]["event_id"], "c2")
        # 无来源保持裸 id
        self.assertEqual(metas[2]["id"], "c3")
        self.assertEqual(rows[2]["ack_server"], "")
        self.assertEqual(len(metas), 3)
        self.assertEqual(rows[1]["event_id"], "c2")

    def test_split_compound_id(self) -> None:
        self.assertEqual(split_compound_id("a:b:c"), ("a", "b:c"))
        self.assertEqual(split_compound_id("plain"), ("", "plain"))
        self.assertEqual(split_compound_id(None), ("", ""))


class ModuleMetaTest(unittest.TestCase):
    def test_slot_and_phase(self) -> None:
        self.assertEqual(AgentJudgeModule.slot, "judge")
        self.assertEqual(AgentJudgeModule.phase, "proactive.judge")


if __name__ == "__main__":
    unittest.main()
