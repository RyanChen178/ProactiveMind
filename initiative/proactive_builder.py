"""主动链路总装配 —— 把全部积木组装成可运行的 kernel + loop。

设计思想（自包含、依赖注入）：

  - ProactiveEngineDeps：收集全部外部依赖（可选居多，
    缺省时对应能力自动缺席，不阻断装配）
  - build_proactive_engine(cfg, deps) 按九阶段顺序装配，模块在清单里的
    先后就是同阶段内的执行顺序：
        gate     昼夜 gate → 扩展贡献的 gate 模块 → 准入选通
                 （选通必须最后：它执行前面模块写入的通过概率）
        source   三路取数（data_sources 给出且未用网关时装配）
        drift    没有任何候选数据时快速收尾（或进入 drift）
        prompt   情绪语气 → 反馈统计 → 扩展模块 → 基础提示词组装
                 （组装器必须最后：它汇总前面模块写入的状态区块）
        judge    agent 裁决循环（LLM 给出才装配）
        resolve  三段查重（恒装配）
        deliver  投递执行 + 数据源确认（发送函数 + 状态库给出才装配）
        schedule 下一轮间隔（恒装配）
  - 准入选通 / 审计日志 / 频控配额都依赖状态库：状态库给出才装配
  - loop 通过 kernel 执行每一轮（初始槽位注入 + 网关预取在 kernel 里）
  - 返回 (kernel, loop)，调用方负责 kernel.start() → loop.run()
    → loop.stop() → kernel.stop() 的生命周期

复用全部已有积木。
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Callable

from initiative.presence import last_user_at_of
from initiative.proactive_agent_judge_module import (
    AgentJudgeModule,
    build_tool_pick_fn,
)
from initiative.proactive_agent_tools import AgentToolDeps
from initiative.proactive_anyaction import AnyActionGate, QuotaStore
from initiative.proactive_audit import TickAudit
from initiative.proactive_daynight_module import DayNightConfig, DayNightGateModule
from initiative.proactive_deliver import ProactiveDeliverModule, ProactiveDeliverer
from initiative.proactive_drift_module import ProactiveDriftModule
from initiative.proactive_emotion_module import EmotionPromptModule
from initiative.proactive_feedback_module import FeedbackStatsModule
from initiative.proactive_gateway import DataGateway
from initiative.proactive_gate import ProactiveAdmissionModule, ProactiveGateChain
from initiative.proactive_kernel import ProactiveKernel
from initiative.proactive_loop import ProactiveLoop
from initiative.proactive_prompt import ProactivePromptBuilder, ProactivePromptModule
from initiative.proactive_resolve import ProactiveResolver, ProactiveResolveModule
from initiative.proactive_schedule import ProactiveScheduler, ProactiveScheduleModule
from initiative.proactive_source import ProactiveSource, ProactiveSourceModule

logger = logging.getLogger(__name__)

# 频控配额文件（位于工作区）
ANYACTION_QUOTA_FILENAME = "anyaction_quota.json"


@dataclass
class ProactiveEngineDeps:
    """主动链路装配所需的外部依赖（全部可选，缺省即缺席）。"""

    presence: Any = None
    data_sources: Any = None  # DataSourceManager 式三路容器
    emotion_db_path: Path | None = None
    feedback_db_path: Path | None = None
    daynight_config: DayNightConfig | None = None
    gateway: DataGateway | None = None
    # 扩展贡献的阶段模块（任意阶段）
    extra_modules: list[Any] = field(default_factory=list)
    # 工作区（频控配额文件等）；缺省取状态库所在目录
    workspace: Path | None = None
    # ── 裁决与投递链 ──────────────────────────────────────────────
    # LLM provider（chat(messages, tools=..., max_tokens=...)）
    llm_provider: Any = None
    llm_max_tokens: int | None = None
    tool_deps: AgentToolDeps | None = None
    judge_max_steps: int | None = None  # None 时取 cfg.agent_tick_max_steps
    prompt_builder: ProactivePromptBuilder | None = None
    # 状态库：准入冷却 / 投递查重 / 审计日志 / 频控都依赖它
    state_store: Any = None
    # 异步发送函数 async (message: str) -> bool
    send_fn: Callable[[str], Awaitable[bool]] | None = None
    # 发送前把主动消息记进会话：
    # async (message: str, evidence_item_ids: list[str]) -> None
    persist_proactive_fn: Callable[[str, list[str]], Awaitable[None]] | None = None
    deduper: Any = None
    recent_proactive_fn: Callable[[], list] = lambda: []
    # 数据源确认：async (复合键, 确认时长小时) / async (复合键)
    # —— 投递后按本轮结局确认已处理的条目（未提供则不确认）
    ack_fn: Callable[[str, int], Awaitable[None]] | None = None
    alert_ack_fn: Callable[[str], Awaitable[None]] | None = None
    # drift 运行器：async run(ctx) -> bool（是否进入 drift）
    drift_runner: Any = None
    # 被动忙判定：(session_key) -> bool，被动对话进行中时为 True
    passive_busy_fn: Callable[[str], bool] | None = None
    rng: random.Random | None = None


def build_proactive_engine(
    cfg: Any,
    deps: ProactiveEngineDeps | None = None,
) -> tuple[ProactiveKernel, ProactiveLoop]:
    """组装 (kernel, loop)。

    cfg 提供 channel / chat_id 与调度参数（duck typing，
    ProactiveConfig 或等价对象均可）。
    """
    deps = deps or ProactiveEngineDeps()
    session_key = _session_key(cfg)
    rng = deps.rng if deps.rng is not None else random.Random()
    workspace = _workspace(deps)
    audit = TickAudit(deps.state_store)
    modules: list[Any] = []

    # ── gate 阶段：昼夜 gate → 扩展 gate → 准入选通 ────────────────
    modules.append(
        DayNightGateModule(deps.daynight_config or DayNightConfig())
    )
    modules.extend(deps.extra_modules)

    any_action_gate = None
    if deps.state_store is not None:
        any_action_gate = AnyActionGate(
            cfg=cfg,
            quota_store=QuotaStore(workspace / ANYACTION_QUOTA_FILENAME),
            rng=rng,
        )
        modules.append(ProactiveAdmissionModule(
            ProactiveGateChain(
                cfg=cfg,
                session_key=session_key,
                state_store=deps.state_store,
                any_action_gate=any_action_gate,
                last_user_at_fn=lambda: _last_user_at(deps.presence, session_key),
                passive_busy_fn=deps.passive_busy_fn,
                rng=rng,
            ),
            audit=audit,
            rng=rng,
        ))

    # ── source 阶段：三路取数（网关未接管时才装配）─────────────────
    if deps.data_sources is not None and deps.gateway is None:
        content_limit = int(
            getattr(cfg, "agent_tick_content_limit", 5) or 5
        )
        modules.append(ProactiveSourceModule(
            ProactiveSource(deps.data_sources, content_limit=content_limit),
            ack_fn=deps.ack_fn,
        ))

    # ── drift 阶段：无候选数据时快速收尾（或进入 drift）─────────────
    record_action_fn = _record_action_fn(any_action_gate)
    modules.append(ProactiveDriftModule(
        cfg=cfg,
        state_store=deps.state_store,
        drift_runner=deps.drift_runner,
        audit=audit,
        on_drift_entered_fn=record_action_fn,
    ))

    # ── prompt 阶段：状态区块先行，基础组装器最后 ──────────────────
    if deps.emotion_db_path is not None:
        modules.append(EmotionPromptModule(deps.emotion_db_path))
    if deps.feedback_db_path is not None:
        modules.append(FeedbackStatsModule(deps.feedback_db_path))
    modules.append(ProactivePromptModule(
        deps.prompt_builder or ProactivePromptBuilder()
    ))

    # ── judge 阶段：agent 裁决循环（LLM 给出才装配）─────────────────
    if deps.llm_provider is not None:
        max_steps = deps.judge_max_steps
        if max_steps is None:
            max_steps = int(getattr(cfg, "agent_tick_max_steps", 12) or 12)
        modules.append(AgentJudgeModule(
            tool_pick_fn=build_tool_pick_fn(
                deps.llm_provider, max_tokens=deps.llm_max_tokens
            ),
            tool_deps=deps.tool_deps or AgentToolDeps(),
            max_steps=max_steps,
            audit=audit,
            record_action_fn=record_action_fn,
        ))

    # ── resolve 阶段：三段查重（恒装配，内部依赖全可选）─────────────
    modules.append(ProactiveResolveModule(ProactiveResolver(
        deduper=deps.deduper,
        message_dedupe_enabled=bool(
            getattr(cfg, "message_dedupe_enabled", True)
        ),
        delivery_dedupe_hours=int(
            getattr(cfg, "delivery_dedupe_hours", 24) or 24
        ),
        recent_proactive_fn=deps.recent_proactive_fn,
        is_delivery_duplicate_fn=_delivery_dup_fn(
            deps, session_key
        ),
    )))

    # ── deliver 阶段：投递执行（发送函数 + 状态库给出才装配）────────
    # 消息级查重已在 resolve 做过，这里不再重复查重
    if deps.send_fn is not None and deps.state_store is not None:
        modules.append(ProactiveDeliverModule(ProactiveDeliverer(
            session_key=session_key,
            send_fn=deps.send_fn,
            state_store=deps.state_store,
            recent_proactive_fn=deps.recent_proactive_fn,
        ), audit=audit,
            before_send_fn=_persist_hook(deps),
            on_sent_fn=_on_sent_hook(deps, session_key),
            ack_fn=deps.ack_fn,
            alert_ack_fn=deps.alert_ack_fn,
        ))

    # ── schedule 阶段：恒装配 ──────────────────────────────────────
    scheduler = ProactiveScheduler(
        cfg=cfg, presence=deps.presence, rng=rng,
        target_session_key_fn=lambda: session_key,
    )
    modules.append(ProactiveScheduleModule(scheduler))

    kernel = ProactiveKernel(
        modules,
        initial_slots_fn=_initial_slots_fn(cfg, deps, session_key),
        gateway=deps.gateway,
    )
    loop = ProactiveLoop(
        scheduler=scheduler,
        session_key=session_key,
        kernel=kernel,
    )
    logger.info(
        "[builder] 装配完成 modules=%d session=%s gateway=%s judge=%s "
        "admission=%s",
        len(modules), session_key or "-", deps.gateway is not None,
        deps.llm_provider is not None, deps.state_store is not None,
    )
    return kernel, loop


def _workspace(deps: ProactiveEngineDeps) -> Path:
    """工作区：显式给出优先，否则取状态库所在目录。"""
    if deps.workspace is not None:
        return Path(deps.workspace)
    db_path = getattr(deps.state_store, "db_path", None)
    if db_path is not None:
        return Path(db_path).parent
    return Path(".")


def _last_user_at(presence: Any, session_key: str) -> datetime | None:
    if presence is None:
        return None
    try:
        return last_user_at_of(presence, session_key)
    except Exception as exc:
        logger.warning("[builder] 心跳读取失败: %s", exc)
        return None


def _record_action_fn(
    any_action_gate: Any,
) -> Callable[[datetime], None] | None:
    """给频控记账的回调（判定回复或进入 drift 时各记一次）。"""
    if any_action_gate is None:
        return None

    def record_action_fn(now_utc: datetime) -> None:
        any_action_gate.record_action(now_utc=now_utc)

    return record_action_fn


def _persist_hook(
    deps: ProactiveEngineDeps,
) -> Callable[[Any], Awaitable[None]] | None:
    """发送前把主动消息记进会话（未提供持久化函数时不挂钩）。"""
    persist = deps.persist_proactive_fn
    if persist is None:
        return None

    async def before_send(ctx: Any) -> None:
        await persist(ctx.final_message, list(ctx.cited_item_ids))

    return before_send


def _on_sent_hook(
    deps: ProactiveEngineDeps, session_key: str
) -> Callable[[Any], Awaitable[None]] | None:
    """发送成功后记一次主动推送心跳。"""
    recorder = (
        getattr(deps.presence, "record_proactive", None)
        if deps.presence is not None else None
    )
    if recorder is None:
        return None

    async def on_sent(ctx: Any) -> None:
        recorder(session_key=session_key)

    return on_sent


def _delivery_dup_fn(
    deps: ProactiveEngineDeps, session_key: str
) -> Callable[[str, int], bool] | None:
    """resolve 的投递查重函数：状态库给出才接。"""
    if deps.state_store is None:
        return None

    def is_dup(delivery_key: str, hours: int) -> bool:
        try:
            return bool(
                deps.state_store.has_recent_delivery(
                    session_key, delivery_key, hours
                )
            )
        except Exception as exc:
            logger.warning("[builder] 投递查重调用失败，放行: %s", exc)
            return False

    return is_dup


def _initial_slots_fn(
    cfg: Any, deps: ProactiveEngineDeps, session_key: str
) -> Callable[[str], dict[str, Any]]:
    """每轮 tick 的初始槽位：会话键 / 心跳 / 基准发送阈值。"""

    def initial_slots(key: str) -> dict[str, Any]:
        return {
            "proactive:session_key": key or session_key,
            "proactive:last_user_at": _last_user_at(deps.presence, key or session_key),
            "proactive:base_judge_send_threshold": float(
                getattr(cfg, "judge_send_threshold", 0.60) or 0.60
            ),
        }

    return initial_slots


def _session_key(cfg: Any) -> str:
    """cfg 的 channel + chat_id 组合会话键。"""
    channel = str(getattr(cfg, "default_channel", "") or "").strip()
    chat_id = str(getattr(cfg, "default_chat_id", "") or "").strip()
    if not channel or not chat_id:
        return ""
    return f"{channel}:{chat_id}"
