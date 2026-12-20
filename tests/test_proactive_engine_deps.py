"""主动引擎依赖装配测试：web 适配 / 记忆 / 会话 / 精炼循环。"""

from __future__ import annotations

import asyncio
import json
import unittest
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock

from initiative.proactive_agent_tools import AgentToolDeps
from initiative.proactive_engine_deps import (
    WebFetchJsonAdapter,
    build_agent_tool_deps,
    build_memory_recall,
    build_recent_chat_fn,
    build_refiner_loop,
)


@dataclass
class _FetchResult:
    url: str
    status: int = 200
    content_type: str = "text/html"
    text: str = "正文"
    truncated: bool = False


class _Fetcher:
    def __init__(self, result=None, error: Exception | None = None):
        self._result = result
        self._error = error
        self.urls: list[str] = []

    async def fetch(self, url: str):
        self.urls.append(url)
        if self._error:
            raise self._error
        return self._result or _FetchResult(url=url)


class WebFetchJsonAdapterTest(unittest.IsolatedAsyncioTestCase):
    async def test_success_json(self) -> None:
        fetcher = _Fetcher(_FetchResult(url="https://x", text="内容"))
        adapter = WebFetchJsonAdapter(fetcher)
        out = json.loads(await adapter.execute("https://x"))
        self.assertEqual(out["url"], "https://x")
        self.assertEqual(out["text"], "内容")
        self.assertFalse(out["truncated"])

    async def test_truncated_flag(self) -> None:
        fetcher = _Fetcher(_FetchResult(url="u", text="t", truncated=True))
        adapter = WebFetchJsonAdapter(fetcher)
        out = json.loads(await adapter.execute("u"))
        self.assertTrue(out["truncated"])

    async def test_error_json(self) -> None:
        adapter = WebFetchJsonAdapter(_Fetcher(error=RuntimeError("超时")))
        out = json.loads(await adapter.execute("https://bad"))
        self.assertIn("error", out)
        self.assertIn("超时", out["error"])

    async def test_plays_with_agent_tool(self) -> None:
        """适配器直接作为 AgentToolDeps.web_fetch_tool 使用。"""
        from initiative.proactive_agent_tools import dispatch_agent_tool
        from initiative.proactive_tick_context import AgentTickContext

        adapter = WebFetchJsonAdapter(_Fetcher(_FetchResult(
            url="https://x", text="字" * 50,
        )))
        result = await dispatch_agent_tool(
            "web_fetch", {"url": "https://x"}, AgentTickContext(),
            AgentToolDeps(web_fetch_tool=adapter, max_chars=10),
        )
        data = json.loads(result)
        self.assertEqual(len(data["text"]), 10)
        self.assertTrue(data["truncated"])


class MemoryRecallTest(unittest.IsolatedAsyncioTestCase):
    async def test_none_returns_none(self) -> None:
        self.assertIsNone(build_memory_recall(None))

    async def test_search_wrapped(self) -> None:
        memory = MagicMock()
        memory.search = MagicMock(
            return_value=["- 喜欢猫", "- 讨厌早起", "- 无关"]
        )
        recall = build_memory_recall(memory)
        hits = await recall(query="猫", limit=2)
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0], {"text": "- 喜欢猫", "score": 1.0})
        memory.search.assert_called_once_with("猫")

    async def test_search_error_degrades(self) -> None:
        memory = MagicMock()
        memory.search = MagicMock(side_effect=RuntimeError("db busy"))
        recall = build_memory_recall(memory)
        self.assertEqual(await recall(query="x"), [])


class RecentChatTest(unittest.IsolatedAsyncioTestCase):
    async def test_none_returns_none(self) -> None:
        self.assertIsNone(build_recent_chat_fn(None))

    async def test_tail_n_messages(self) -> None:
        store = MagicMock()
        store.get_or_create_active_session = MagicMock(return_value="s1")
        store.recent_message_flags = MagicMock(
            return_value=[
                {"role": "user", "content": f"m{i}", "proactive": i % 5 == 0}
                for i in range(25, 30)
            ]
        )
        fn = build_recent_chat_fn(store)
        tail = await fn(n=5)
        self.assertEqual(len(tail), 5)
        self.assertEqual(tail[-1]["content"], "m29")
        self.assertEqual(tail[0]["content"], "m25")
        # 主动推送标记随消息带出（旧 → 新）
        self.assertEqual([m["proactive"] for m in tail], [True, False, False, False, False])
        store.recent_message_flags.assert_called_once_with("s1", 5)

    async def test_error_degrades(self) -> None:
        store = MagicMock()
        store.get_or_create_active_session = MagicMock(
            side_effect=RuntimeError("locked")
        )
        fn = build_recent_chat_fn(store)
        self.assertEqual(await fn(n=3), [])


class BuildAgentToolDepsTest(unittest.TestCase):
    def test_all_absent(self) -> None:
        deps = build_agent_tool_deps()
        self.assertIsInstance(deps, AgentToolDeps)
        self.assertIsNone(deps.memory_recall)
        self.assertIsNone(deps.recent_chat_fn)
        self.assertIsNotNone(deps.web_fetch_tool)  # 默认可用

    def test_web_fetch_disabled(self) -> None:
        deps = build_agent_tool_deps(web_fetch_enabled=False)
        self.assertIsNone(deps.web_fetch_tool)

    def test_full(self) -> None:
        memory = MagicMock()
        store = MagicMock()
        deps = build_agent_tool_deps(session_store=store, memory=memory)
        self.assertIsNotNone(deps.memory_recall)
        self.assertIsNotNone(deps.recent_chat_fn)
        self.assertEqual(deps.max_chars, 8_000)


class BuildRefinerLoopTest(unittest.TestCase):
    def test_none_provider_returns_none(self) -> None:
        self.assertIsNone(build_refiner_loop(None, Path(".")))

    def test_builds_loop(self) -> None:
        from mind.memory_refiner import MemoryRefinerLoop

        with TemporaryDirectory() as tmp:
            loop = build_refiner_loop(MagicMock(), Path(tmp))
            self.assertIsInstance(loop, MemoryRefinerLoop)


if __name__ == "__main__":
    unittest.main()
