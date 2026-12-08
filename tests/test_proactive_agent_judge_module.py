"""agent 裁决接线模块测试：tool_pick 适配 + judge 阶段壳。"""

from __future__ import annotations

import unittest
from dataclasses import dataclass, field
from typing import Any

from initiative.proactive_agent_judge_module import (
    SLOT_JUDGE_ERROR,
    SLOT_JUDGE_STEPS,
    AgentJudgeModule,
    build_tool_pick_fn,
)
from initiative.proactive_frame import new_frame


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
        self.assertEqual(frame.slots["terminal_action"], "")
        self.assertIn("provider 超时", frame.slots[SLOT_JUDGE_ERROR])
        self.assertEqual(frame.slots["cited_item_ids"], [])

    async def test_no_prompt_slots_still_runs(self) -> None:
        """prompt slots 缺席时初始消息为空列表，循环照常。"""
        picker, seen = _scripted_picker([
            {"id": "1", "name": "finish_turn",
             "input": {"decision": "skip", "reason": "no_content"}},
        ])
        module = AgentJudgeModule(tool_pick_fn=picker)
        frame = new_frame("web:u1", {})
        await module.run(frame)
        self.assertEqual(seen[0], [])
        self.assertEqual(frame.slots["terminal_action"], "skip")


class ModuleMetaTest(unittest.TestCase):
    def test_slot_and_phase(self) -> None:
        self.assertEqual(AgentJudgeModule.slot, "judge")
        self.assertEqual(AgentJudgeModule.phase, "proactive.judge")


if __name__ == "__main__":
    unittest.main()
