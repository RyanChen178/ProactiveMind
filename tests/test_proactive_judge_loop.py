"""主动链路 agent 裁决循环测试。"""

from __future__ import annotations

import json
import unittest

from initiative.proactive_agent_tools import AgentToolDeps
from initiative.proactive_judge_loop import AgentJudgeLoop
from initiative.proactive_tick_context import AgentTickContext


def _ctx_with_contents() -> AgentTickContext:
    ctx = AgentTickContext()
    ctx.mark_contents_prefetched(
        [
            {"ack_server": "feed", "event_id": "c1", "title": "CS 赛果"},
            {"ack_server": "feed", "event_id": "c2", "title": "星座运势"},
        ],
        {"feed:c1": "NAVI 夺冠", "feed:c2": "水星逆行"},
    )
    return ctx


def _content_meta() -> list[dict]:
    return [
        {"id": "feed:c1", "title": "CS 赛果"},
        {"id": "feed:c2", "title": "星座运势"},
    ]


def _scripted_picker(calls: list[dict | None]):
    """按脚本顺序返回工具选择；记录收到的 messages 供断言。"""
    seen_messages: list[list[dict]] = []

    async def picker(messages, schemas, tool_choice):
        seen_messages.append(list(messages))
        if not calls:
            return None
        return calls.pop(0)

    return picker, seen_messages


class HappyPathReplyTest(unittest.IsolatedAsyncioTestCase):
    async def test_reply_flow(self) -> None:
        ctx = _ctx_with_contents()
        picker, seen = _scripted_picker([
            {"id": "1", "name": "mark_interesting",
             "input": {"item_ids": ["feed:c1"], "reason": "命中兴趣"}},
            {"id": "2", "name": "mark_not_interesting",
             "input": {"item_ids": ["feed:c2"]}},
            {"id": "3", "name": "message_push",
             "input": {"message": "NAVI 夺冠了", "evidence": ["feed:c1"]}},
            {"id": "4", "name": "finish_turn", "input": {"decision": "reply"}},
        ])
        loop = AgentJudgeLoop(
            tool_pick_fn=picker, tool_deps=AgentToolDeps(), max_steps=12,
        )
        messages: list[dict] = [{"role": "system", "content": "sys"}]
        await loop.evaluate(ctx, messages, content_meta=_content_meta())

        self.assertEqual(ctx.terminal_action, "reply")
        self.assertEqual(ctx.final_message, "NAVI 夺冠了")
        self.assertEqual(ctx.cited_item_ids, ["feed:c1"])
        # 全部分类 + 终止 → 兜底阶段不注入任何提示
        extra_prompts = [
            m for m in messages
            if m.get("role") == "user" and "【系统提示】" in str(m.get("content"))
        ]
        self.assertEqual(extra_prompts, [])
        # 消息回填：每步 assistant(tool_calls) + tool 两条
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 4)
        self.assertEqual(ctx.steps_taken, 4)


class SkipCompletenessTest(unittest.IsolatedAsyncioTestCase):
    async def test_skip_with_unclassified_resets_and_completes(self) -> None:
        ctx = _ctx_with_contents()
        picker, seen = _scripted_picker([
            {"id": "1", "name": "finish_turn",
             "input": {"decision": "skip", "reason": "no_content"}},
            # 完整性兜底注入提示后：补分类再 skip
            {"id": "2", "name": "mark_interesting",
             "input": {"item_ids": ["feed:c1"]}},
            {"id": "3", "name": "mark_not_interesting",
             "input": {"item_ids": ["feed:c2"]}},
            {"id": "4", "name": "finish_turn",
             "input": {"decision": "skip", "reason": "no_content"}},
        ])
        loop = AgentJudgeLoop(
            tool_pick_fn=picker, tool_deps=AgentToolDeps(), max_steps=12,
        )
        messages: list[dict] = []
        await loop.evaluate(ctx, messages, content_meta=_content_meta())

        self.assertEqual(ctx.terminal_action, "skip")
        self.assertEqual(ctx.skip_reason, "no_content")
        # 兜底提示被注入过一次
        injected = [
            m for m in messages
            if m.get("role") == "user" and "尚未完成分类" in str(m.get("content"))
        ]
        self.assertEqual(len(injected), 1)
        self.assertIn("feed:c1", injected[0]["content"])
        # 第二次 skip 时全部已分类 → 不再重置
        self.assertEqual(ctx.steps_taken, 4)

    async def test_skip_all_classified_no_injection(self) -> None:
        ctx = _ctx_with_contents()
        ctx.interesting_item_ids.add("feed:c1")
        ctx.discarded_item_ids.add("feed:c2")
        picker, _ = _scripted_picker([
            {"id": "1", "name": "finish_turn",
             "input": {"decision": "skip", "reason": "no_content"}},
        ])
        loop = AgentJudgeLoop(
            tool_pick_fn=picker, tool_deps=AgentToolDeps(), max_steps=12,
        )
        messages: list[dict] = []
        await loop.evaluate(ctx, messages, content_meta=_content_meta())
        self.assertEqual(ctx.terminal_action, "skip")
        injected = [
            m for m in messages
            if m.get("role") == "user" and "【系统提示】" in str(m.get("content"))
        ]
        self.assertEqual(injected, [])

    async def test_no_content_meta_skips_completeness(self) -> None:
        ctx = AgentTickContext()
        picker, _ = _scripted_picker([
            {"id": "1", "name": "finish_turn",
             "input": {"decision": "skip", "reason": "no_content"}},
        ])
        loop = AgentJudgeLoop(
            tool_pick_fn=picker, tool_deps=AgentToolDeps(), max_steps=12,
        )
        messages: list[dict] = []
        await loop.evaluate(ctx, messages, content_meta=None)
        self.assertEqual(ctx.terminal_action, "skip")
        self.assertEqual(len(messages), 2)  # 只有两步消息，无注入


class ReflectionTest(unittest.IsolatedAsyncioTestCase):
    async def test_interesting_without_terminal_triggers_push(self) -> None:
        ctx = _ctx_with_contents()
        picker, _ = _scripted_picker([
            {"id": "1", "name": "mark_interesting",
             "input": {"item_ids": ["feed:c1"]}},
            # 模型弃权一轮 → 反思注入 → 落子
            None,
            {"id": "2", "name": "mark_not_interesting",
             "input": {"item_ids": ["feed:c2"]}},
            {"id": "3", "name": "message_push",
             "input": {"message": "推送", "evidence": ["feed:c1"]}},
            {"id": "4", "name": "finish_turn", "input": {"decision": "reply"}},
        ])
        loop = AgentJudgeLoop(
            tool_pick_fn=picker, tool_deps=AgentToolDeps(), max_steps=12,
        )
        messages: list[dict] = []
        await loop.evaluate(ctx, messages, content_meta=_content_meta())

        self.assertEqual(ctx.terminal_action, "reply")
        self.assertEqual(ctx.final_message, "推送")
        reflect = [
            m for m in messages
            if m.get("role") == "user" and "不允许直接结束" in str(m.get("content"))
        ]
        self.assertEqual(len(reflect), 1)
        self.assertIn("feed:c1", reflect[0]["content"])

    async def test_reflection_gives_up_after_rounds(self) -> None:
        """反思阶段模型持续弃权 → 不死循环。"""
        ctx = _ctx_with_contents()
        ctx.interesting_item_ids.add("feed:c1")
        picker, _ = _scripted_picker([
            {"id": "1", "name": "get_alert_events", "input": {}},
        ])
        loop = AgentJudgeLoop(
            tool_pick_fn=picker, tool_deps=AgentToolDeps(), max_steps=12,
        )
        messages: list[dict] = []
        await loop.evaluate(ctx, messages)
        # 主循环一步后弃权 → 反思注入 → 再弃权 → 结束
        self.assertIsNone(ctx.terminal_action)
        reflect = [
            m for m in messages
            if m.get("role") == "user" and "不允许直接结束" in str(m.get("content"))
        ]
        self.assertEqual(len(reflect), 1)


class StepCapTest(unittest.IsolatedAsyncioTestCase):
    async def test_max_steps_enforced(self) -> None:
        ctx = _ctx_with_contents()

        async def endless(messages, schemas, tool_choice):
            return {"id": "x", "name": "get_alert_events", "input": {}}

        loop = AgentJudgeLoop(
            tool_pick_fn=endless, tool_deps=AgentToolDeps(), max_steps=5,
        )
        await loop.evaluate(ctx, [])
        self.assertEqual(ctx.steps_taken, 5)
        self.assertIsNone(ctx.terminal_action)

    async def test_reflection_blocked_by_step_cap(self) -> None:
        """步数耗尽时反思催促不再注入。"""
        ctx = _ctx_with_contents()

        async def endless(messages, schemas, tool_choice):
            return {"id": "x", "name": "mark_interesting",
                    "input": {"item_ids": ["feed:c1"]}}

        loop = AgentJudgeLoop(
            tool_pick_fn=endless, tool_deps=AgentToolDeps(), max_steps=3,
        )
        messages: list[dict] = []
        await loop.evaluate(ctx, messages)
        self.assertEqual(ctx.steps_taken, 3)
        reflect = [
            m for m in messages
            if m.get("role") == "user" and "不允许直接结束" in str(m.get("content"))
        ]
        self.assertEqual(reflect, [])


class ToolErrorTest(unittest.IsolatedAsyncioTestCase):
    async def test_protocol_violation_stops_loop_with_error_message(self) -> None:
        ctx = _ctx_with_contents()
        picker, _ = _scripted_picker([
            # reply 但没 push → ValueError → 回填错误并停止
            {"id": "1", "name": "finish_turn", "input": {"decision": "reply"}},
            # 反思阶段（interesting 为空 → 不触发），此处脚本剩余不消费
        ])
        loop = AgentJudgeLoop(
            tool_pick_fn=picker, tool_deps=AgentToolDeps(), max_steps=12,
        )
        messages: list[dict] = []
        await loop.evaluate(ctx, messages, content_meta=_content_meta())
        self.assertIsNone(ctx.terminal_action)
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertIn("error", json.loads(tool_msgs[0]["content"]))
        self.assertIn(
            "requires prior message_push", tool_msgs[0]["content"]
        )

    async def test_error_then_completeness_recovers(self) -> None:
        """skip 后完整性兜底接手错误局面。"""
        ctx = _ctx_with_contents()
        picker, _ = _scripted_picker([
            {"id": "1", "name": "message_push", "input": {"message": "草稿"}},
            {"id": "2", "name": "finish_turn",
             "input": {"decision": "skip", "reason": "no_content"}},  # 违规
            # 完整性注入（未分类）→ 模型改走 reply
            {"id": "3", "name": "mark_interesting",
             "input": {"item_ids": ["feed:c1"]}},
            {"id": "4", "name": "mark_not_interesting",
             "input": {"item_ids": ["feed:c2"]}},
            {"id": "5", "name": "finish_turn", "input": {"decision": "reply"}},
        ])
        loop = AgentJudgeLoop(
            tool_pick_fn=picker, tool_deps=AgentToolDeps(), max_steps=12,
        )
        messages: list[dict] = []
        await loop.evaluate(ctx, messages, content_meta=_content_meta())
        # 违规 step 停止主循环；completeness 看到 terminal 仍 None 不动作；
        # interesting 为空同样无反思 —— 但草稿在，最终无终止
        self.assertIsNone(ctx.terminal_action)
        self.assertEqual(ctx.draft_message, "草稿")


class MessageFormatTest(unittest.IsolatedAsyncioTestCase):
    async def test_append_format_openai_compatible(self) -> None:
        ctx = _ctx_with_contents()
        picker, _ = _scripted_picker([
            {"id": "call_abc", "name": "get_content_events", "input": {}},
            {"id": "2", "name": "finish_turn",
             "input": {"decision": "skip", "reason": "no_content"}},
        ])
        loop = AgentJudgeLoop(
            tool_pick_fn=picker, tool_deps=AgentToolDeps(), max_steps=12,
        )
        messages: list[dict] = []
        await loop.evaluate(ctx, messages)
        assistant = [
            m for m in messages if m.get("role") == "assistant" and m.get("tool_calls")
        ]
        self.assertEqual(len(assistant), 2)
        call = assistant[0]["tool_calls"][0]
        self.assertEqual(call["id"], "call_abc")
        self.assertEqual(call["type"], "function")
        self.assertEqual(call["function"]["name"], "get_content_events")
        self.assertEqual(
            json.loads(call["function"]["arguments"]), {}
        )
        tool_reply = [m for m in messages if m.get("role") == "tool"][0]
        self.assertEqual(tool_reply["tool_call_id"], "call_abc")
        self.assertEqual(len(json.loads(tool_reply["content"])), 2)

    async def test_missing_call_id_generated(self) -> None:
        ctx = AgentTickContext()
        picker, _ = _scripted_picker([
            {"name": "finish_turn",
             "input": {"decision": "skip", "reason": "no_content"}},
        ])
        loop = AgentJudgeLoop(
            tool_pick_fn=picker, tool_deps=AgentToolDeps(), max_steps=12,
        )
        messages: list[dict] = []
        await loop.evaluate(ctx, messages)
        tool_reply = [m for m in messages if m.get("role") == "tool"][0]
        self.assertTrue(tool_reply["tool_call_id"].startswith("call_"))


class RecordStepTest(unittest.IsolatedAsyncioTestCase):
    async def test_record_step_callback_invoked(self) -> None:
        ctx = _ctx_with_contents()
        records: list[dict] = []

        def recorder(ctx_arg, *, phase, tool_name, tool_call_id,
                     tool_args, tool_result_text):
            records.append({
                "phase": phase, "tool": tool_name, "tick": ctx_arg.tick_id,
            })

        picker, _ = _scripted_picker([
            {"id": "1", "name": "get_alert_events", "input": {}},
            {"id": "2", "name": "finish_turn",
             "input": {"decision": "skip", "reason": "no_content"}},
        ])
        loop = AgentJudgeLoop(
            tool_pick_fn=picker, tool_deps=AgentToolDeps(),
            max_steps=12, record_step_fn=recorder,
        )
        await loop.evaluate(ctx, [])
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["phase"], "loop")
        self.assertEqual(records[0]["tool"], "get_alert_events")
        self.assertEqual(records[1]["tool"], "finish_turn")

    async def test_error_phase_recorded(self) -> None:
        ctx = AgentTickContext()
        records: list[tuple[str, str]] = []

        def recorder(ctx_arg, *, phase, tool_name, tool_call_id,
                     tool_args, tool_result_text):
            records.append((phase, tool_name))

        picker, _ = _scripted_picker([
            {"id": "1", "name": "finish_turn", "input": {"decision": "reply"}},
        ])
        loop = AgentJudgeLoop(
            tool_pick_fn=picker, tool_deps=AgentToolDeps(),
            max_steps=12, record_step_fn=recorder,
        )
        await loop.evaluate(ctx, [])
        self.assertEqual(records, [("loop:error", "finish_turn")])


if __name__ == "__main__":
    unittest.main()
