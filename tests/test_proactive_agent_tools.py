"""主动链路 agent 裁决工具集测试。"""

from __future__ import annotations

import json
import unittest
from typing import Any

from initiative.proactive_agent_tools import (
    AGENT_TOOL_SCHEMAS,
    TERMINAL_TOOL_NAMES,
    VALID_SKIP_REASONS,
    AgentToolDeps,
    dispatch_agent_tool,
    execute_agent_tool,
    valid_content_ids,
    valid_evidence_ids,
)
from initiative.proactive_tick_context import AgentTickContext


def _ctx_with_contents() -> AgentTickContext:
    ctx = AgentTickContext()
    ctx.mark_contents_prefetched(
        [
            {"ack_server": "feed", "event_id": "c1", "title": "T1"},
            {"ack_server": "feed", "event_id": "c2", "title": "T2"},
        ],
        {"feed:c1": "正文一", "feed:c2": ""},
    )
    ctx.mark_alerts_prefetched(
        [{"ack_server": "alarm", "event_id": "a1", "title": "告警"}]
    )
    return ctx


class SchemaTest(unittest.TestCase):
    def test_twelve_tools_registered(self) -> None:
        names = [s["function"]["name"] for s in AGENT_TOOL_SCHEMAS]
        self.assertEqual(len(names), 12)
        self.assertEqual(len(set(names)), 12)
        for must in (
            "get_alert_events", "get_content_events", "get_context_data",
            "recall_memory", "get_content", "web_fetch", "web_search",
            "get_recent_chat", "message_push", "mark_interesting",
            "mark_not_interesting", "finish_turn",
        ):
            self.assertIn(must, names)

    def test_terminal_set(self) -> None:
        self.assertEqual(TERMINAL_TOOL_NAMES, {"finish_turn"})

    def test_skip_reason_whitelist(self) -> None:
        self.assertEqual(
            VALID_SKIP_REASONS,
            {"no_content", "user_busy", "already_sent_similar", "other"},
        )

    def test_schemas_wellformed(self) -> None:
        for s in AGENT_TOOL_SCHEMAS:
            self.assertEqual(s["type"], "function")
            self.assertIn("name", s["function"])
            self.assertIn("description", s["function"])
            self.assertIn("parameters", s["function"])


class IdSetTest(unittest.TestCase):
    def test_content_store_priority(self) -> None:
        ctx = _ctx_with_contents()
        self.assertEqual(valid_content_ids(ctx), {"feed:c1", "feed:c2"})

    def test_fallback_to_metadata(self) -> None:
        ctx = AgentTickContext()
        ctx.mark_contents_prefetched(
            [{"ack_server": "feed", "event_id": "x"}], {}
        )
        self.assertEqual(valid_content_ids(ctx), {"feed:x"})

    def test_empty_when_no_contents(self) -> None:
        self.assertEqual(valid_content_ids(AgentTickContext()), set())

    def test_evidence_includes_alerts(self) -> None:
        ctx = _ctx_with_contents()
        self.assertEqual(
            valid_evidence_ids(ctx),
            {"feed:c1", "feed:c2", "alarm:a1"},
        )

    def test_alert_id_fallback_field(self) -> None:
        ctx = AgentTickContext()
        ctx.mark_alerts_prefetched([{"ack_server": "s", "id": "raw1"}])
        self.assertEqual(valid_evidence_ids(ctx), {"s:raw1"})


class FetchCacheToolsTest(unittest.IsolatedAsyncioTestCase):
    async def test_get_alert_events(self) -> None:
        ctx = _ctx_with_contents()
        result = await dispatch_agent_tool(
            "get_alert_events", {}, ctx, AgentToolDeps()
        )
        self.assertTrue(ctx.alerts_fetched)
        self.assertEqual(json.loads(result)[0]["ack_server"], "alarm")

    async def test_get_content_events(self) -> None:
        ctx = _ctx_with_contents()
        result = await dispatch_agent_tool(
            "get_content_events", {}, ctx, AgentToolDeps()
        )
        self.assertTrue(ctx.contents_fetched)
        self.assertEqual(len(json.loads(result)), 2)

    async def test_get_context_data(self) -> None:
        ctx = _ctx_with_contents()
        ctx.mark_context_prefetched([{"sleep_prob": 0.8}])
        result = await dispatch_agent_tool(
            "get_context_data", {}, ctx, AgentToolDeps()
        )
        self.assertTrue(ctx.context_fetched)
        self.assertEqual(json.loads(result), [{"sleep_prob": 0.8}])


class RecallMemoryTest(unittest.IsolatedAsyncioTestCase):
    async def test_no_deps_returns_zero_hits(self) -> None:
        ctx = AgentTickContext()
        result = await dispatch_agent_tool(
            "recall_memory", {"query": "q"}, ctx, AgentToolDeps()
        )
        self.assertEqual(json.loads(result), {"result": "", "hits": 0})

    async def test_recall_joins_texts(self) -> None:
        async def recall(query, limit):
            return [
                {"text": "喜欢 CS 赛事", "score": 0.9},
                {"text": "讨厌剧透", "score": 0.7},
            ]

        ctx = AgentTickContext()
        result = await dispatch_agent_tool(
            "recall_memory", {"query": "q"}, ctx,
            AgentToolDeps(memory_recall=recall),
        )
        data = json.loads(result)
        self.assertEqual(data["hits"], 2)
        self.assertIn("---", data["result"])
        self.assertIn("喜欢 CS 赛事", data["result"])

    async def test_recall_exception_degrades(self) -> None:
        async def boom(query, limit):
            raise RuntimeError("db locked")

        ctx = AgentTickContext()
        result = await dispatch_agent_tool(
            "recall_memory", {"query": "q"}, ctx,
            AgentToolDeps(memory_recall=boom),
        )
        self.assertEqual(json.loads(result), {"result": "", "hits": 0})


class GetContentTest(unittest.IsolatedAsyncioTestCase):
    async def test_batch_retrieval(self) -> None:
        ctx = _ctx_with_contents()
        result = await dispatch_agent_tool(
            "get_content", {"item_ids": ["feed:c1", "feed:c2"]},
            ctx, AgentToolDeps(),
        )
        self.assertEqual(
            json.loads(result), {"feed:c1": "正文一", "feed:c2": ""}
        )

    async def test_unknown_id_rejected(self) -> None:
        ctx = _ctx_with_contents()
        result = await dispatch_agent_tool(
            "get_content", {"item_ids": ["ghost:x"]}, ctx, AgentToolDeps()
        )
        self.assertIn("error", json.loads(result))
        self.assertIn("ghost:x", json.loads(result)["error"])


class _FakeFetchTool:
    def __init__(self, text: str = "", error: str | None = None,
                 truncated: bool = False):
        self._text = text
        self._error = error
        self._truncated = truncated

    async def execute(self, url: str, format: str = "text") -> str:
        if self._error:
            return json.dumps({"error": self._error})
        return json.dumps(
            {"url": url, "text": self._text, "truncated": self._truncated}
        )


class WebToolsTest(unittest.IsolatedAsyncioTestCase):
    async def test_fetch_not_configured(self) -> None:
        result = await dispatch_agent_tool(
            "web_fetch", {"url": "https://x"}, AgentTickContext(),
            AgentToolDeps(),
        )
        self.assertIn("error", json.loads(result))

    async def test_fetch_truncates(self) -> None:
        tool = _FakeFetchTool(text="字" * 100)
        result = await dispatch_agent_tool(
            "web_fetch", {"url": "https://x"}, AgentTickContext(),
            AgentToolDeps(web_fetch_tool=tool, max_chars=10),
        )
        data = json.loads(result)
        self.assertEqual(len(data["text"]), 10)
        self.assertTrue(data["truncated"])

    async def test_fetch_error_passthrough(self) -> None:
        tool = _FakeFetchTool(error="timeout")
        result = await dispatch_agent_tool(
            "web_fetch", {"url": "https://x"}, AgentTickContext(),
            AgentToolDeps(web_fetch_tool=tool),
        )
        self.assertEqual(json.loads(result)["error"], "timeout")

    async def test_search_not_configured(self) -> None:
        result = await dispatch_agent_tool(
            "web_search", {"query": "q"}, AgentTickContext(),
            AgentToolDeps(),
        )
        self.assertIn("error", json.loads(result))

    async def test_search_passthrough(self) -> None:
        class SearchTool:
            async def execute(self, query: str, **kw: Any) -> str:
                return json.dumps({"results": [{"title": query}]})

        result = await dispatch_agent_tool(
            "web_search", {"query": "hi"}, AgentTickContext(),
            AgentToolDeps(web_search_tool=SearchTool()),
        )
        self.assertEqual(json.loads(result)["results"][0]["title"], "hi")


class RecentChatTest(unittest.IsolatedAsyncioTestCase):
    async def test_filters_proactive_and_frames(self) -> None:
        async def chats(n):
            assert n == 20
            return [
                {"role": "user", "content": "在忙吗"},
                {"role": "assistant", "content": "被动回复", "proactive": False},
                {"role": "assistant", "content": "主动推送", "proactive": True},
                {"role": "user", "content": "  <system-reminder>注入框架</system-reminder>"},
                {"role": "user", "content": "[SYSTEM_CONTEXT_FRAME]旧格式框架"},
            ]

        result = await dispatch_agent_tool(
            "get_recent_chat", {}, AgentTickContext(),
            AgentToolDeps(recent_chat_fn=chats),
        )
        filtered = json.loads(result)
        self.assertEqual(len(filtered), 2)
        self.assertNotIn("主动推送", json.dumps(filtered, ensure_ascii=False))
        self.assertNotIn("system-reminder", json.dumps(filtered, ensure_ascii=False))

    async def test_no_fn_returns_empty(self) -> None:
        result = await dispatch_agent_tool(
            "get_recent_chat", {}, AgentTickContext(), AgentToolDeps()
        )
        self.assertEqual(json.loads(result), [])

    async def test_custom_n(self) -> None:
        captured = {}

        async def chats(n):
            captured["n"] = n
            return []

        await dispatch_agent_tool(
            "get_recent_chat", {"n": 5}, AgentTickContext(),
            AgentToolDeps(recent_chat_fn=chats),
        )
        self.assertEqual(captured["n"], 5)


class MarkTest(unittest.IsolatedAsyncioTestCase):
    async def test_mark_interesting(self) -> None:
        ctx = _ctx_with_contents()
        result = await dispatch_agent_tool(
            "mark_interesting", {"item_ids": ["feed:c1"], "reason": "命中"},
            ctx, AgentToolDeps(),
        )
        self.assertTrue(json.loads(result)["ok"])
        self.assertEqual(ctx.interesting_item_ids, {"feed:c1"})

    async def test_unknown_id_rejected(self) -> None:
        ctx = _ctx_with_contents()
        result = await dispatch_agent_tool(
            "mark_interesting", {"item_ids": ["ghost"]}, ctx, AgentToolDeps()
        )
        self.assertIn("error", json.loads(result))

    async def test_discarded_not_overridden(self) -> None:
        ctx = _ctx_with_contents()
        ctx.discarded_item_ids.add("feed:c1")
        await dispatch_agent_tool(
            "mark_interesting", {"item_ids": ["feed:c1"]}, ctx, AgentToolDeps()
        )
        self.assertEqual(ctx.interesting_item_ids, set())
        self.assertIn("feed:c1", ctx.discarded_item_ids)

    async def test_valid_empty_allows_mark(self) -> None:
        """候选为空（content=0）时不拦截（与告警-only 轮次兼容）。"""
        ctx = AgentTickContext()
        result = await dispatch_agent_tool(
            "mark_not_interesting", {"item_ids": ["x:1"]}, ctx, AgentToolDeps()
        )
        self.assertTrue(json.loads(result)["ok"])
        self.assertEqual(ctx.discarded_item_ids, {"x:1"})

    async def test_mark_not_interesting_removes_interesting(self) -> None:
        ctx = _ctx_with_contents()
        ctx.interesting_item_ids.add("feed:c1")
        await dispatch_agent_tool(
            "mark_not_interesting", {"item_ids": ["feed:c1"]},
            ctx, AgentToolDeps(),
        )
        self.assertEqual(ctx.interesting_item_ids, set())
        self.assertIn("feed:c1", ctx.discarded_item_ids)


class MessagePushTest(unittest.IsolatedAsyncioTestCase):
    async def test_push_writes_draft(self) -> None:
        ctx = _ctx_with_contents()
        result = await dispatch_agent_tool(
            "message_push",
            {"message": "早报\\n\\n第一条", "evidence": ["feed:c1"]},
            ctx, AgentToolDeps(),
        )
        self.assertTrue(json.loads(result)["ok"])
        self.assertEqual(ctx.draft_message, "早报\n\n第一条")
        self.assertEqual(ctx.draft_evidence, ["feed:c1"])

    async def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            await dispatch_agent_tool(
                "message_push", {"message": "  "},
                AgentTickContext(), AgentToolDeps(),
            )

    async def test_double_push_rejected(self) -> None:
        ctx = _ctx_with_contents()
        await dispatch_agent_tool(
            "message_push", {"message": "一"}, ctx, AgentToolDeps()
        )
        with self.assertRaises(ValueError):
            await dispatch_agent_tool(
                "message_push", {"message": "二"}, ctx, AgentToolDeps()
            )

    async def test_invalid_evidence_rejected(self) -> None:
        ctx = _ctx_with_contents()
        with self.assertRaises(ValueError):
            await dispatch_agent_tool(
                "message_push",
                {"message": "m", "evidence": ["nope:1"]},
                ctx, AgentToolDeps(),
            )


class FinishTurnTest(unittest.IsolatedAsyncioTestCase):
    async def test_reply_without_push_rejected(self) -> None:
        with self.assertRaises(ValueError):
            await dispatch_agent_tool(
                "finish_turn", {"decision": "reply"},
                AgentTickContext(), AgentToolDeps(),
            )

    async def test_reply_commits_draft(self) -> None:
        ctx = _ctx_with_contents()
        ctx.draft_message = "成稿"
        ctx.draft_evidence = ["feed:c1"]
        ctx.discarded_item_ids.add("feed:c1")
        result = await dispatch_agent_tool(
            "finish_turn", {"decision": "reply"}, ctx, AgentToolDeps()
        )
        self.assertTrue(json.loads(result)["ok"])
        self.assertEqual(ctx.terminal_action, "reply")
        self.assertEqual(ctx.final_message, "成稿")
        self.assertEqual(ctx.cited_item_ids, ["feed:c1"])
        # 引用即感兴趣：从 discarded 摘除、并入 interesting
        self.assertIn("feed:c1", ctx.interesting_item_ids)
        self.assertNotIn("feed:c1", ctx.discarded_item_ids)
        self.assertEqual(ctx.draft_message, "")

    async def test_skip_after_push_rejected(self) -> None:
        ctx = _ctx_with_contents()
        ctx.draft_message = "已暂存"
        with self.assertRaises(ValueError):
            await dispatch_agent_tool(
                "finish_turn",
                {"decision": "skip", "reason": "no_content"},
                ctx, AgentToolDeps(),
            )

    async def test_skip_requires_reason(self) -> None:
        with self.assertRaises(ValueError):
            await dispatch_agent_tool(
                "finish_turn", {"decision": "skip"},
                AgentTickContext(), AgentToolDeps(),
            )

    async def test_skip_invalid_reason(self) -> None:
        with self.assertRaises(ValueError):
            await dispatch_agent_tool(
                "finish_turn", {"decision": "skip", "reason": "whatever"},
                AgentTickContext(), AgentToolDeps(),
            )

    async def test_skip_ok(self) -> None:
        ctx = _ctx_with_contents()
        result = await dispatch_agent_tool(
            "finish_turn",
            {"decision": "skip", "reason": "user_busy", "note": "在开会"},
            ctx, AgentToolDeps(),
        )
        self.assertTrue(json.loads(result)["ok"])
        self.assertEqual(ctx.terminal_action, "skip")
        self.assertEqual(ctx.skip_reason, "user_busy")
        self.assertEqual(ctx.skip_note, "在开会")
        self.assertEqual(ctx.cited_item_ids, [])

    async def test_bad_decision_rejected(self) -> None:
        with self.assertRaises(ValueError):
            await dispatch_agent_tool(
                "finish_turn", {"decision": "maybe"},
                AgentTickContext(), AgentToolDeps(),
            )


class DispatchTest(unittest.IsolatedAsyncioTestCase):
    async def test_unknown_tool_raises(self) -> None:
        with self.assertRaises(ValueError):
            await dispatch_agent_tool(
                "nope", {}, AgentTickContext(), AgentToolDeps()
            )

    async def test_execute_counts_steps(self) -> None:
        ctx = _ctx_with_contents()
        await execute_agent_tool(
            "get_alert_events", {}, ctx, AgentToolDeps()
        )
        await execute_agent_tool(
            "get_content_events", {}, ctx, AgentToolDeps()
        )
        self.assertEqual(ctx.steps_taken, 2)


if __name__ == "__main__":
    unittest.main()
