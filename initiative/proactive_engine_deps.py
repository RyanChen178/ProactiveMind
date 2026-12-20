"""主动引擎运行期依赖装配 —— 裁决工具与精炼循环的真实注入。

把 mind/ 层的既有能力适配成裁决工具（AgentToolDeps）需要的形态：
  - WebFetchJsonAdapter：FetchResult → JSON（url / text / truncated，
    失败给 error 键），SSRF 校验沿用 mind.web_fetch
  - build_memory_recall：MemoryStore 关键词检索 → [{text, score}]，
    挂了 embedding 后端则走语义检索
  - build_recent_chat_fn：SessionStore 最近 n 条消息
  - build_agent_tool_deps：一站组装
  - build_refiner_loop：LLM 可用时构造记忆精炼循环

全部工厂函数对缺席依赖返回 None / 空依赖，引擎按能力降级。
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Callable

from initiative.proactive_agent_tools import AgentToolDeps

logger = logging.getLogger(__name__)


class WebFetchJsonAdapter:
    """web 抓取的 JSON 适配器（裁决工具协议：execute(url, format)）。"""

    def __init__(self, fetcher: Any = None) -> None:
        if fetcher is None:
            from mind.web_fetch import _get_default_fetcher

            fetcher = _get_default_fetcher()
        self._fetcher = fetcher

    async def execute(self, url: str, format: str = "text") -> str:
        try:
            result = await self._fetcher.fetch(url)
        except Exception as exc:
            return json.dumps(
                {"error": f"抓取失败 {type(exc).__name__}: {exc}"},
                ensure_ascii=False,
            )
        return json.dumps(
            {
                "url": result.url,
                "text": result.text,
                "truncated": bool(result.truncated),
            },
            ensure_ascii=False,
        )


def build_memory_recall(memory: Any) -> Callable | None:
    """记忆检索适配：优先语义检索，缺席退关键词匹配。"""
    if memory is None:
        return None

    async def memory_recall(query: str, limit: int = 2) -> list[dict]:
        loop = asyncio.get_running_loop()
        try:
            hits = await loop.run_in_executor(
                None, lambda: memory.search(query)
            )
        except Exception as exc:
            logger.warning("[engine_deps] 记忆检索失败: %s", exc)
            return []
        return [{"text": text, "score": 1.0} for text in hits[:limit]]

    return memory_recall


def build_recent_chat_fn(session_store: Any) -> Callable | None:
    """最近会话消息适配：active session 的尾部 n 条（带主动推送标记）。"""
    if session_store is None:
        return None

    async def recent_chat(n: int = 20) -> list[dict]:
        loop = asyncio.get_running_loop()

        def _load() -> list[dict]:
            session_id = session_store.get_or_create_active_session()
            return list(session_store.recent_message_flags(session_id, n))

        try:
            messages = await loop.run_in_executor(None, _load)
        except Exception as exc:
            logger.warning("[engine_deps] 会话读取失败: %s", exc)
            return []
        return messages

    return recent_chat


def build_agent_tool_deps(
    *,
    session_store: Any = None,
    memory: Any = None,
    web_fetch_enabled: bool = True,
    max_chars: int = 8_000,
) -> AgentToolDeps:
    """一站组装裁决工具依赖（缺席能力自动降级为 None）。"""
    web_fetch_tool = None
    if web_fetch_enabled:
        try:
            web_fetch_tool = WebFetchJsonAdapter()
        except Exception as exc:
            logger.warning("[engine_deps] web_fetch 不可用: %s", exc)
    return AgentToolDeps(
        web_fetch_tool=web_fetch_tool,
        memory_recall=build_memory_recall(memory),
        recent_chat_fn=build_recent_chat_fn(session_store),
        max_chars=max_chars,
    )


def build_refiner_loop(
    provider: Any, workspace: Path, interval_seconds: int = 64800
) -> Any | None:
    """LLM 可用时构造记忆精炼循环，否则 None。"""
    if provider is None:
        return None
    from mind.memory_refiner import MemoryRefiner, MemoryRefinerLoop

    refiner = MemoryRefiner(provider, Path(workspace))
    return MemoryRefinerLoop(refiner, interval_seconds)
