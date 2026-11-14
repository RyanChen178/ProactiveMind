"""主动链路 MCP 动态源 —— 常驻连接池 + 三渠道路由拉取。

设计思想（与 a20b45af proactive_v2/mcp_sources.py 对齐）：

  - 源配置：workspace/proactive_sources.json
      {"sources": [{"server": "feed", "channel": "content", "enabled": true}]}
    channel 决定路由：alert / content / context 三路
  - McpClientPool：每个 server 一条常驻连接
      - per-server asyncio.Lock 保证串行（stdio 传输不支持并发）
      - 调用失败/超时 → 自动重连一次再试
      - JSON 字符串响应自动反序列化
  - fetch_channel(pool, sources, channel)：
      - context 源默认调 get_context；alert/content 默认调
        get_proactive_events（配置可用 get_tool 覆盖）
      - alert/content 按 kind 过滤事件并补 ack_server
      - context 直接规范为 list[dict] 并补 _source
      - 单源失败记日志降级，不阻断其它源
  - 客户端工厂可注入（默认 mind.mcp.McpClient），
    测试用假件驱动，不启动真实子进程

ProactiveMind 命名（initiative/proactive_mcp_source.py）独立于原仓库。
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

SOURCES_FILENAME = "proactive_sources.json"
DEFAULT_GET_TOOL_EVENT = "get_proactive_events"
DEFAULT_GET_TOOL_CONTEXT = "get_context"
_VALID_CHANNELS = frozenset({"alert", "content", "context"})


def load_source_config(workspace: Path) -> list[dict[str, Any]]:
    """读取 proactive_sources.json 的启用源列表。"""
    path = Path(workspace) / SOURCES_FILENAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as exc:
        logger.warning("[mcp_source] 源配置读取失败: %s", exc)
        return []
    sources = data.get("sources") if isinstance(data, dict) else None
    if not isinstance(sources, list):
        return []
    return [
        dict(item) for item in sources
        if isinstance(item, dict)
        and item.get("enabled", True)
        and str(item.get("server") or "").strip()
    ]


def sources_for_channel(
    sources: list[dict[str, Any]], channel: str
) -> list[dict[str, Any]]:
    """静态路由：只保留服务当前渠道的源。

    - context 只取 channel=context 的源
    - alert 排除纯 content 源
    - content 排除纯 alert 源
    """
    channel = channel.lower()
    matched: list[dict[str, Any]] = []
    for src in sources:
        src_channel = str(src.get("channel", "")).strip().lower()
        if channel == "context":
            ok = src_channel == "context"
        elif channel == "alert":
            ok = src_channel in ("alert", "")
        elif channel == "content":
            ok = src_channel in ("content", "")
        else:
            ok = False
        if ok:
            matched.append(src)
    return matched


class McpClientPool:
    """常驻 MCP 连接池：串行调用 + 断线重连一次。"""

    def __init__(
        self,
        server_commands: dict[str, tuple[list[str], dict[str, str]]],
        *,
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        """server_commands: {server: (command, env)}"""
        self._commands = dict(server_commands)
        self._clients: dict[str, Any] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        if client_factory is None:
            from mind.mcp import McpClient

            client_factory = McpClient
        self._factory = client_factory

    async def connect_all(self) -> int:
        """连接全部 server；失败的跳过。返回成功数。"""
        ok = 0
        for server in self._commands:
            if await self._connect(server):
                ok += 1
        return ok

    async def _connect(self, server: str) -> bool:
        spec = self._commands.get(server)
        if not spec:
            return False
        command, env = spec
        try:
            client = self._factory(name=server, command=command, env=env)
            await client.connect()
            self._clients[server] = client
            logger.info("[mcp_pool] 已连接: %s", server)
            return True
        except Exception as exc:
            logger.warning("[mcp_pool] 连接失败 %s: %s", server, exc)
            return False

    @property
    def connected_servers(self) -> list[str]:
        return list(self._clients)

    async def call(
        self,
        server: str,
        tool_name: str,
        args: dict[str, Any] | None = None,
    ) -> Any:
        """调用远端工具；失败清理连接后重连一次重试。"""
        if server not in self._locks:
            self._locks[server] = asyncio.Lock()
        async with self._locks[server]:
            if server not in self._clients:
                if server not in self._commands:
                    raise RuntimeError(f"[mcp_pool] 未配置的 server: {server}")
                if not await self._connect(server):
                    raise RuntimeError(f"[mcp_pool] 无法连接: {server}")
            client = self._clients[server]
            try:
                return _decode(await client.call_tool(
                    tool_name, args or {}
                ))
            except Exception as exc:
                logger.warning(
                    "[mcp_pool] 调用失败 %s.%s，重连重试: %s",
                    server, tool_name, exc,
                )
                await self._drop(server)
                if await self._connect(server):
                    retry = self._clients[server]
                    try:
                        return _decode(await retry.call_tool(
                            tool_name, args or {}
                        ))
                    except Exception:
                        await self._drop(server)
                        raise
                raise

    async def _drop(self, server: str) -> None:
        client = self._clients.pop(server, None)
        if client is not None:
            try:
                await client.close()
            except Exception:
                pass

    async def disconnect_all(self) -> None:
        """断开全部连接（关闭时 finally 调用）。"""
        for server in list(self._clients):
            await self._drop(server)
            logger.info("[mcp_pool] 已断开: %s", server)


def _decode(raw: Any) -> Any:
    """JSON 字符串自动反序列化；其余原样返回。"""
    if isinstance(raw, str) and raw.strip().startswith(("[", "{")):
        try:
            return json.loads(raw)
        except ValueError:
            return raw
    return raw


def extract_channel_events(
    data: Any, *, server: str, channel: str
) -> list[dict[str, Any]]:
    """alert/content 通道：按 kind 过滤事件并补 ack_server。"""
    if not isinstance(data, list):
        return []
    events: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict) or item.get("kind") != channel:
            continue
        enriched = dict(item)
        enriched.setdefault("ack_server", server)
        events.append(enriched)
    return events


def extract_context_items(
    data: Any, *, server: str
) -> list[dict[str, Any]]:
    """context 通道：规范为 list[dict] 并补 _source。"""
    if not isinstance(data, list):
        return []
    items: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        enriched = dict(item)
        enriched.setdefault("_source", server)
        items.append(enriched)
    return items


async def fetch_channel(
    pool: McpClientPool,
    sources: list[dict[str, Any]],
    *,
    channel: str,
) -> list[dict[str, Any]]:
    """按渠道拉取全部匹配源；单源失败降级不阻断。"""
    if channel not in _VALID_CHANNELS:
        raise ValueError(f"未知渠道: {channel!r}（允许 alert/content/context）")
    result: list[dict[str, Any]] = []
    for src in sources_for_channel(sources, channel):
        server = str(src.get("server") or "").strip()
        get_tool = str(
            src.get("get_tool")
            or (
                DEFAULT_GET_TOOL_CONTEXT
                if channel == "context"
                else DEFAULT_GET_TOOL_EVENT
            )
        )
        try:
            data = await pool.call(server, get_tool, {})
            if channel == "context":
                items = extract_context_items(data, server=server)
            else:
                items = extract_channel_events(
                    data, server=server, channel=channel
                )
            result.extend(items)
            logger.debug(
                "[mcp_source] %s 源 %s 返回 %d 条", channel, server, len(items)
            )
        except Exception as exc:
            logger.warning(
                "[mcp_source] %s 渠道 %s.%s 拉取失败: %s",
                channel, server, get_tool, exc,
            )
    return result


def build_gateway_fns(
    pool: McpClientPool, sources: list[dict[str, Any]]
) -> dict[str, Any]:
    """构造 DataGateway 的三路取数函数。"""
    async def alert_fn() -> list[dict]:
        return await fetch_channel(pool, sources, channel="alert")

    async def feed_fn(limit: int = 5) -> list[dict]:
        events = await fetch_channel(pool, sources, channel="content")
        return events[:limit]

    async def context_fn() -> list[dict]:
        return await fetch_channel(pool, sources, channel="context")

    return {"alert_fn": alert_fn, "feed_fn": feed_fn, "context_fn": context_fn}
