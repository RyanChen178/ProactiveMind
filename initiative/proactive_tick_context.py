"""主动链路 Tick 上下文 —— 一轮 tick 的元数据与裁决状态容器。

设计思想：

  - 每轮 tick 一个 AgentTickContext 实例，贯穿 gate → source → prompt →
    judge → resolve → deliver 全阶段，放在 frame.slots 的 tick_ctx 键下共享
  - 数据层字段由取数阶段填充（mark_*_prefetched 三兄弟）
  - 裁决状态字段由 agent 工具循环逐步写入：
      interesting / discarded —— 内容分类结果（复合键集合）
      draft / final message  —— 推送草稿与最终内容
      terminal_action        —— reply / skip 终止开关
  - steps_taken 记录工具调用步数，供裁决循环封顶与审计排序
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from initiative.proactive_frame import ProactiveFrame


def new_tick_id() -> str:
    """生成一个短随机 tick id。"""
    return uuid.uuid4().hex[:8]


@dataclass
class AgentTickContext:
    """一轮 tick 的完整上下文载体。"""

    tick_id: str = field(default_factory=new_tick_id)
    now_utc: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    session_key: str = ""
    context_as_fallback_open: bool = False

    # ── 网关预取结果（tick 启动前由数据网关填充）─────────────────────
    # 含 ack_server 字段的告警 / 内容元数据列表
    fetched_alerts: list[dict] = field(default_factory=list)
    fetched_contents: list[dict] = field(default_factory=list)
    fetched_context: list[dict] = field(default_factory=list)
    alerts_fetched: bool = False
    contents_fetched: bool = False
    context_fetched: bool = False
    # 复合键 → 正文（预取失败时为空串）；tick 结束后由外层清空
    content_store: dict[str, str] = field(default_factory=dict)

    # ── 裁决分类结果（工具循环逐步写入，复合键 "{ack_server}:{id}"）──
    discarded_item_ids: set[str] = field(default_factory=set)   # 本质不感兴趣
    interesting_item_ids: set[str] = field(default_factory=set)  # 命中兴趣

    # ── 终止状态（由 finish 工具写入）───────────────────────────────
    terminal_action: Literal["reply", "skip"] | None = None
    skip_reason: str = ""
    skip_note: str = ""
    draft_message: str = ""
    draft_evidence: list[str] = field(default_factory=list)
    final_message: str = ""
    cited_item_ids: list[str] = field(default_factory=list)     # 复合键列表
    steps_taken: int = 0

    # ── 网关预取结果填充入口 ────────────────────────────────────────

    def mark_alerts_prefetched(self, alerts: list[dict]) -> None:
        """记录本轮告警预取结果。"""
        self.fetched_alerts = alerts
        self.alerts_fetched = True

    def mark_contents_prefetched(
        self, contents: list[dict], content_store: dict[str, str]
    ) -> None:
        """记录本轮内容预取结果与正文缓存。"""
        self.fetched_contents = contents
        self.content_store = content_store
        self.contents_fetched = True

    def mark_context_prefetched(self, context_rows: list[dict]) -> None:
        """记录本轮背景上下文预取结果。"""
        self.fetched_context = context_rows
        self.context_fetched = True


# frame.slots 中存放本轮共享上下文的键
SLOT_TICK_CTX = "tick_ctx"


def ensure_tick_context(frame: Any) -> AgentTickContext:
    """取本轮共享的 tick 上下文；尚未创建时建一个放进 frame.slots。

    准入模块通常已先建好（带本轮开始时间与回退开关）；
    单独使用下游模块时在这里兜底创建。
    """
    ctx = frame.slots.get(SLOT_TICK_CTX)
    if isinstance(ctx, AgentTickContext):
        return ctx
    ctx = AgentTickContext(
        session_key=str(frame.input.session_key),
        now_utc=frame.input.started_at,
    )
    ctx.context_as_fallback_open = bool(
        frame.slots.get("context_as_fallback_open", False)
    )
    frame.slots[SLOT_TICK_CTX] = ctx
    return ctx
