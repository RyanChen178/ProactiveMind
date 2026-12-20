"""主动链路数据源模块 —— 三路取数 + 限额 + context 兜底门控。

设计思想：

  - source 阶段把外部数据源的三路内容预取进 frame.slots：
      alerts  —— 高优告警，直接透传（不限额、不筛选）
      content —— 内容流，截断到 content_limit（正文按需获取，
                 此处只放元数据列表）
      context —— 背景上下文，仅在 gate 开启兜底
                 （frame.slots 的 context_as_fallback_open）时携带
  - 每路独立容错：一路拉取异常降级为空列表，不阻断其它路
  - 数据源 duck typing：任何有 alert_source / content_source /
    context_source 三属性的对象（即已有的 DataSourceManager）
    或提供 fetch_alerts() / fetch_contents() / fetch_context()
    的对象都可注入
  - ack 回调：投递成功后按 compound key 确认数据源
    （"{source}:{id}" 格式），供上层在 deliver 后调用
  - ProactiveSourceModule：phase 壳（slot=source /
    phase=proactive.source），写 frame.slots 的三个约定 key

复用 initiative.data_sources.DataSourceManager 的三路语义。

"""

from __future__ import annotations

import logging
from hashlib import sha1
from typing import Any, Awaitable, Callable

from initiative.proactive_frame import ProactiveFrame

logger = logging.getLogger(__name__)

SLOT_ALERTS = "proactive:alerts"
SLOT_CONTENT_META = "proactive:content_meta"
SLOT_CONTEXT = "proactive:context"
SLOT_FALLBACK_OPEN = "context_as_fallback_open"

DEFAULT_CONTENT_LIMIT = 5

def _split_compound_key(compound_key: str) -> tuple[str, str] | None:
    """拆 "{source}:{id}" 复合键；格式不对返回 None。"""
    parts = str(compound_key or "").split(":", 1)
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return None
    return parts[0], parts[1]

def _to_plain(item: Any) -> dict[str, Any]:
    """把 DataSourceItem（dataclass）或 dict 统一转成普通 dict。"""
    from dataclasses import is_dataclass, asdict

    if isinstance(item, dict):
        return dict(item)
    if is_dataclass(item) and not isinstance(item, type):
        return asdict(item)
    return dict(item)

class ProactiveSource:
    """三路数据源取数器（独立容错 + 限额 + context 门控）。"""

    def __init__(
        self,
        data_sources: Any,
        *,
        content_limit: int = DEFAULT_CONTENT_LIMIT,
    ) -> None:
        self._ds = data_sources
        self._content_limit = max(0, int(content_limit))

    async def fetch_alerts(self) -> list[dict[str, Any]]:
        """拉取告警路（直接透传，异常降级空列表）。"""
        try:
            source = getattr(self._ds, "alert_source", None)
            if source is None:
                return []
            items = await source.fetch()
            return [_to_plain(item) for item in (items or [])]
        except Exception as exc:
            logger.warning("[source] alerts 拉取失败: %s", exc)
            return []

    async def fetch_contents(self) -> list[dict[str, Any]]:
        """拉取内容路（截断到 content_limit，异常降级空列表）。"""
        try:
            source = getattr(self._ds, "content_source", None)
            if source is None:
                return []
            items = await source.fetch()
            return [_to_plain(item) for item in (items or [])][
                : self._content_limit
            ]
        except Exception as exc:
            logger.warning("[source] contents 拉取失败: %s", exc)
            return []

    async def fetch_context(self, *, fallback_open: bool) -> list[dict[str, Any]]:
        """拉取背景路；fallback 未开启时返回空（对齐兜底门控）。"""
        if not fallback_open:
            return []
        try:
            source = getattr(self._ds, "context_source", None)
            if source is None:
                return []
            items = await source.fetch()
            return [_to_plain(item) for item in (items or [])]
        except Exception as exc:
            logger.warning("[source] context 拉取失败: %s", exc)
            return []

class ProactiveSourceModule:
    """source 阶段的 phase 模块壳：三路预取写进 frame.slots。"""

    slot = "source"
    phase = "proactive.source"

    def __init__(
        self,
        source: ProactiveSource,
        *,
        ack_fn: Callable[[str, int], Awaitable[None]] | None = None,
    ) -> None:
        """ack_fn：async (复合键, 确认时长小时)，按源确认已处理的条目。"""
        self._source = source
        self._ack_fn = ack_fn

    async def run(self, frame: ProactiveFrame) -> ProactiveFrame:
        # 网关已在 kernel 里预取过三路数据 → 不覆盖它的快照
        if SLOT_ALERTS in frame.slots:
            return frame

        fallback_open = bool(frame.slots.get(SLOT_FALLBACK_OPEN, False))

        alerts = await self._source.fetch_alerts()
        contents = await self._source.fetch_contents()
        context = await self._source.fetch_context(
            fallback_open=fallback_open
        )

        frame.slots[SLOT_ALERTS] = [self._with_id(item) for item in alerts]
        frame.slots[SLOT_CONTENT_META] = [
            self._to_meta(item) for item in contents
        ]
        frame.slots[SLOT_CONTEXT] = context
        return frame

    @staticmethod
    def _item_id(item: dict[str, Any]) -> str:
        """条目的稳定 id：显式 id / item_id / event_id 优先。

        本地数据源的条目通常没有 id，用 "来源|内容" 的摘要生成，
        保证同一条目在多轮 tick 间 id 稳定。
        """
        for name in ("id", "item_id", "event_id"):
            value = str(item.get(name) or "").strip()
            if value:
                return value
        digest = sha1(
            f"{item.get('source') or ''}|{item.get('content') or ''}".encode(
                "utf-8"
            )
        ).hexdigest()[:12]
        return digest

    @classmethod
    def _with_id(cls, item: dict[str, Any]) -> dict[str, Any]:
        row = dict(item)
        row["id"] = cls._item_id(item)
        return row

    @classmethod
    def _to_meta(cls, item: dict[str, Any]) -> dict[str, Any]:
        """归一化 content 元数据（复合 id / title / source / url）。

        id 统一成 "{source}:{id}" 复合键，与裁决工具的 item_ids 对齐；
        本身已是复合键或没有来源名时保持原样。
        """
        raw_id = cls._item_id(item)
        source = str(item.get("source") or "")
        compound_id = raw_id
        if raw_id and source and ":" not in raw_id:
            compound_id = f"{source}:{raw_id}"
        return {
            "id": compound_id,
            "title": str(item.get("title") or item.get("content") or ""),
            "source": source,
            "url": str(item.get("url") or ""),
        }

    async def ack(self, compound_key: str, ttl_hours: int = 24) -> bool:
        """按复合键确认数据源（带确认时长）；格式不对或未接确认函数返回 False。"""
        if self._ack_fn is None:
            return False
        if _split_compound_key(compound_key) is None:
            logger.warning("[source] 无效复合键: %r", compound_key)
            return False
        try:
            await self._ack_fn(compound_key, ttl_hours)
            return True
        except Exception as exc:
            logger.warning("[source] ack 失败 %s: %s", compound_key, exc)
            return False
