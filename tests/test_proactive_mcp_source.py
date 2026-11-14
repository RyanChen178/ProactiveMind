"""主动链路 MCP 动态源测试：源配置 + 连接池 + 渠道路由。"""

from __future__ import annotations

import asyncio
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from initiative.proactive_mcp_source import (
    DEFAULT_GET_TOOL_CONTEXT,
    DEFAULT_GET_TOOL_EVENT,
    SOURCES_FILENAME,
    McpClientPool,
    _decode,
    build_gateway_fns,
    extract_channel_events,
    extract_context_items,
    fetch_channel,
    load_source_config,
    sources_for_channel,
)


def _write_sources(temp_dir: str, sources: list[dict]) -> Path:
    workspace = Path(temp_dir)
    (workspace / SOURCES_FILENAME).write_text(
        json.dumps({"sources": sources}), encoding="utf-8"
    )
    return workspace


class LoadSourceConfigTest(unittest.TestCase):
    def test_missing_file(self) -> None:
        with TemporaryDirectory() as temp_dir:
            self.assertEqual(load_source_config(Path(temp_dir)), [])

    def test_corrupted_file(self) -> None:
        with TemporaryDirectory() as temp_dir:
            ws = Path(temp_dir)
            (ws / SOURCES_FILENAME).write_text("not json", encoding="utf-8")
            self.assertEqual(load_source_config(ws), [])

    def test_loads_enabled_sources(self) -> None:
        with TemporaryDirectory() as temp_dir:
            ws = _write_sources(temp_dir, [
                {"server": "a", "channel": "alert"},
                {"server": "b", "channel": "content", "enabled": False},
                {"channel": "c"},  # 无 server 名 → 丢弃
                "not-a-dict",
            ])
            sources = load_source_config(ws)
            self.assertEqual(len(sources), 1)
            self.assertEqual(sources[0]["server"], "a")

    def test_enabled_defaults_true(self) -> None:
        with TemporaryDirectory() as temp_dir:
            ws = _write_sources(temp_dir, [{"server": "x"}])
            self.assertEqual(len(load_source_config(ws)), 1)


class SourcesForChannelTest(unittest.TestCase):
    def test_context_exclusive(self) -> None:
        sources = [
            {"server": "a", "channel": "alert"},
            {"server": "c", "channel": "context"},
        ]
        matched = sources_for_channel(sources, "context")
        self.assertEqual([s["server"] for s in matched], ["c"])

    def test_alert_excludes_content(self) -> None:
        sources = [
            {"server": "a", "channel": "alert"},
            {"server": "b", "channel": "content"},
            {"server": "u"},  # 未标注 → 两路通用
        ]
        matched = sources_for_channel(sources, "alert")
        self.assertEqual(
            sorted(s["server"] for s in matched), ["a", "u"]
        )

    def test_content_excludes_alert(self) -> None:
        sources = [
            {"server": "a", "channel": "alert"},
            {"server": "b", "channel": "content"},
            {"server": "u"},
        ]
        matched = sources_for_channel(sources, "content")
        self.assertEqual(
            sorted(s["server"] for s in matched), ["b", "u"]
        )

    def test_unknown_channel_empty(self) -> None:
        sources = [{"server": "a", "channel": ""}]
        self.assertEqual(sources_for_channel(sources, "bogus"), [])


class DecodeTest(unittest.TestCase):
    def test_json_array(self) -> None:
        self.assertEqual(_decode('[{"k":1}]'), [{"k": 1}])

    def test_json_object(self) -> None:
        self.assertEqual(_decode('{"a":1}'), {"a": 1})

    def test_invalid_json_passthrough(self) -> None:
        self.assertEqual(_decode("[broken"), "[broken")

    def test_plain_string(self) -> None:
        self.assertEqual(_decode("hello"), "hello")

    def test_non_string(self) -> None:
        self.assertEqual(_decode([1, 2]), [1, 2])


class ExtractChannelEventsTest(unittest.TestCase):
    def test_filters_by_kind_and_tags_server(self) -> None:
        data = [
            {"kind": "alert", "id": "a1"},
            {"kind": "content", "id": "c1"},
            "not-a-dict",
        ]
        events = extract_channel_events(data, server="feed", channel="alert")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["ack_server"], "feed")

    def test_non_list_returns_empty(self) -> None:
        self.assertEqual(
            extract_channel_events({"kind": "alert"}, server="s", channel="alert"),
            [],
        )


class ExtractContextItemsTest(unittest.TestCase):
    def test_normalizes_and_tags(self) -> None:
        items = extract_context_items(
            [{"sleep_prob": 0.8}, "junk"], server="ctx"
        )
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["_source"], "ctx")


def _make_pool(call_results: dict[tuple[str, str], Any] | None = None,
               fail_first: set[tuple[str, str]] | None = None):
    """构造带假客户端工厂的连接池。"""
    calls: list[tuple[str, str, dict]] = []
    fail_first = fail_first or set()

    class FakeClient:
        def __init__(self, name, command, env):
            self.name = name
            self._fails = fail_first  # 共享：失败一次后全局移除

        async def connect(self):
            return None

        async def close(self):
            return None

        async def call_tool(self, tool, args):
            key = (self.name, tool)
            calls.append((self.name, tool, dict(args)))
            if key in self._fails:
                self._fails.discard(key)
                raise RuntimeError("transient failure")
            if call_results is not None and key in call_results:
                return call_results[key]
            return []

    pool = McpClientPool(
        {"feed": (["cmd"], {}), "ctx": (["cmd2"], {}),
         "alarm": (["cmd3"], {})},
        client_factory=FakeClient,
    )
    return pool, calls


class McpClientPoolTest(unittest.IsolatedAsyncioTestCase):
    async def test_connect_all(self) -> None:
        pool, _ = _make_pool()
        ok = await pool.connect_all()
        self.assertEqual(ok, 3)
        self.assertEqual(
            sorted(pool.connected_servers), ["alarm", "ctx", "feed"]
        )
        await pool.disconnect_all()

    async def test_call_lazy_connect(self) -> None:
        pool, calls = _make_pool(call_results={("feed", "t"): [1]})
        result = await pool.call("feed", "t", {})  # 未 connect_all 也能调
        self.assertEqual(result, [1])
        await pool.disconnect_all()

    async def test_call_unknown_server(self) -> None:
        pool, _ = _make_pool()
        with self.assertRaises(RuntimeError):
            await pool.call("ghost", "t")
        await pool.disconnect_all()

    async def test_call_reconnects_once(self) -> None:
        pool, calls = _make_pool(
            call_results={("feed", "t"): "ok"},
            fail_first={("feed", "t")},
        )
        result = await pool.call("feed", "t")  # 第一次失败 → 重连重试成功
        self.assertEqual(result, "ok")
        self.assertEqual(len(calls), 2)  # 两次调用记录
        await pool.disconnect_all()

    async def test_serialized_per_server(self) -> None:
        """同一 server 的调用串行（锁保护）。"""
        active: list[int] = []
        peak: list[int] = [0]

        class SlowClient:
            def __init__(self, name, command, env):
                pass

            async def connect(self):
                return None

            async def close(self):
                return None

            async def call_tool(self, tool, args):
                active.append(1)
                peak[0] = max(peak[0], len(active))
                import asyncio

                await asyncio.sleep(0.02)
                active.pop()
                return []

        pool = McpClientPool(
            {"s": (["c"], {})}, client_factory=SlowClient
        )
        await asyncio.gather(*(pool.call("s", "t") for _ in range(3)))
        # 串行 → 永远只有 1 个并发
        self.assertEqual(peak[0], 1)
        await pool.disconnect_all()


class FetchChannelTest(unittest.IsolatedAsyncioTestCase):
    def _sources(self):
        return [
            {"server": "feed", "channel": "content"},
            {"server": "alarm", "channel": "alert"},
            {"server": "ctx", "channel": "context"},
        ]

    async def test_alert_routing(self) -> None:
        pool, calls = _make_pool(call_results={
            ("alarm", DEFAULT_GET_TOOL_EVENT): [
                {"kind": "alert", "id": "a1"},
                {"kind": "content", "id": "x"},
            ],
        })
        events = await fetch_channel(
            pool, self._sources(), channel="alert"
        )
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["ack_server"], "alarm")
        await pool.disconnect_all()

    async def test_content_limit_not_applied_here(self) -> None:
        pool, _ = _make_pool(call_results={
            ("feed", DEFAULT_GET_TOOL_EVENT): [
                {"kind": "content", "id": f"c{i}"} for i in range(5)
            ],
        })
        events = await fetch_channel(
            pool, self._sources(), channel="content"
        )
        # fetch_channel 不截断，截断是 feed_fn/gateway 的职责
        self.assertEqual(len(events), 5)
        await pool.disconnect_all()

    async def test_context_routing(self) -> None:
        pool, calls = _make_pool(call_results={
            ("ctx", DEFAULT_GET_TOOL_CONTEXT): [{"sleep_prob": 0.9}],
        })
        items = await fetch_channel(
            pool, self._sources(), channel="context"
        )
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["_source"], "ctx")
        await pool.disconnect_all()

    async def test_custom_get_tool(self) -> None:
        pool, calls = _make_pool(call_results={
            ("feed", "my_custom_pull"): [{"kind": "content", "id": "c"}],
        })
        sources = [{"server": "feed", "channel": "content",
                    "get_tool": "my_custom_pull"}]
        events = await fetch_channel(pool, sources, channel="content")
        self.assertEqual(len(events), 1)
        self.assertEqual(calls[0][1], "my_custom_pull")
        await pool.disconnect_all()

    async def test_single_source_failure_degrades(self) -> None:
        pool, _ = _make_pool()  # ctx server 未配置命令 → 调用失败
        sources = [
            {"server": "ctx", "channel": "context"},
            {"server": "feed", "channel": "context"},  # 也不匹配 context
        ]
        # ctx 不在 pool 命令表中 → RuntimeError → 降级空
        items = await fetch_channel(pool, sources, channel="context")
        self.assertEqual(items, [])
        await pool.disconnect_all()

    async def test_invalid_channel_raises(self) -> None:
        pool, _ = _make_pool()
        with self.assertRaises(ValueError):
            await fetch_channel(pool, [], channel="bogus")
        await pool.disconnect_all()

    async def test_json_string_decoded(self) -> None:
        pool, _ = _make_pool(call_results={
            ("alarm", DEFAULT_GET_TOOL_EVENT): json.dumps(
                [{"kind": "alert", "id": "j1"}]
            ),
        })
        events = await fetch_channel(
            pool, [{"server": "alarm", "channel": "alert"}],
            channel="alert",
        )
        self.assertEqual(len(events), 1)
        await pool.disconnect_all()


class BuildGatewayFnsTest(unittest.IsolatedAsyncioTestCase):
    async def test_three_fns_wired(self) -> None:
        pool, _ = _make_pool(call_results={
            ("alarm", DEFAULT_GET_TOOL_EVENT): [{"kind": "alert", "id": "a"}],
            ("feed", DEFAULT_GET_TOOL_EVENT): [
                {"kind": "content", "id": f"c{i}"} for i in range(8)
            ],
            ("ctx", DEFAULT_GET_TOOL_CONTEXT): [{"k": 1}],
        })
        sources = [
            {"server": "alarm", "channel": "alert"},
            {"server": "feed", "channel": "content"},
            {"server": "ctx", "channel": "context"},
        ]
        fns = build_gateway_fns(pool, sources)
        alerts = await fns["alert_fn"]()
        contents = await fns["feed_fn"]()  # 默认 limit=5
        contexts = await fns["context_fn"]()
        self.assertEqual(len(alerts), 1)
        self.assertEqual(len(contents), 5)  # 截断生效
        self.assertEqual(len(contexts), 1)
        await pool.disconnect_all()

    async def test_feed_fn_custom_limit(self) -> None:
        pool, _ = _make_pool(call_results={
            ("feed", DEFAULT_GET_TOOL_EVENT): [
                {"kind": "content", "id": f"c{i}"} for i in range(10)
            ],
        })
        fns = build_gateway_fns(
            pool, [{"server": "feed", "channel": "content"}]
        )
        contents = await fns["feed_fn"](limit=3)
        self.assertEqual(len(contents), 3)
        await pool.disconnect_all()


if __name__ == "__main__":
    unittest.main()
