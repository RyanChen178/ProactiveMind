"""主动链路总装配 —— 把全部积木组装成可运行的 kernel + loop。

设计思想（自包含、依赖注入）：

  - ProactiveEngineDeps：收集全部外部依赖（可选居多，
    缺省时对应能力自动缺席，不阻断装配）
  - build_proactive_engine(cfg, deps)：
      1. 组装模块清单（按九阶段顺序，各有缺席条件）：
         DayNightGateModule（gate 阶段）
         ProactiveSourceModule（source 阶段，data_sources 给出才加）
         ProactivePromptModule（prompt 阶段，恒装配）
         EmotionPromptModule / FeedbackStatsModule（prompt 阶段附加，
         各自库路径给出才加）
         AgentJudgeModule（judge 阶段，tool_pick_fn 给出才加）
         ProactiveResolveModule（resolve 阶段，恒装配）
         ProactiveDeliverModule（deliver 阶段，send_fn +
         state_store 给出才加）
         外部 extra_modules 追加
         ProactiveScheduleModule（schedule 阶段，恒装配）
      2. gateway（给出三路取数函数才建，否则 None）
      3. kernel = ProactiveKernel(modules, gateway=gateway)
      4. scheduler = ProactiveScheduler(cfg, presence)
      5. loop = ProactiveLoop(runner, scheduler, session_key)
  - 返回 (kernel, loop)，调用方负责 kernel.start() → loop.run()
    → loop.stop() → kernel.stop() 的生命周期

复用全部已有积木。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from initiative.proactive_agent_judge_module import (
    AgentJudgeModule,
    build_tool_pick_fn,
)
from initiative.proactive_agent_tools import AgentToolDeps
from initiative.proactive_daynight_module import DayNightConfig, DayNightGateModule
from initiative.proactive_deliver import ProactiveDeliverModule, ProactiveDeliverer
from initiative.proactive_emotion_module import EmotionPromptModule
from initiative.proactive_feedback_module import FeedbackStatsModule
from initiative.proactive_gateway import DataGateway
from initiative.proactive_kernel import ProactiveKernel
from initiative.proactive_loop import ProactiveLoop
from initiative.proactive_phases import ProactivePhaseRunner
from initiative.proactive_prompt import ProactivePromptBuilder, ProactivePromptModule
from initiative.proactive_resolve import ProactiveResolver, ProactiveResolveModule
from initiative.proactive_schedule import ProactiveScheduler, ProactiveScheduleModule
from initiative.proactive_source import ProactiveSource, ProactiveSourceModule

logger = logging.getLogger(__name__)

@dataclass
class ProactiveEngineDeps:
    """主动链路装配所需的外部依赖（全部可选，缺省即缺席）。"""

    presence: Any = None
    data_sources: Any = None  # DataSourceManager 式三路容器
    emotion_db_path: Path | None = None
    feedback_db_path: Path | None = None
    daynight_config: DayNightConfig | None = None
    gateway: DataGateway | None = None
    extra_modules: list[Any] = field(default_factory=list)
    # ── 裁决与投递链（给出才启用对应阶段模块）─────────────────────
    # LLM provider（chat(messages, tools=..., max_tokens=...)），
    # 给出即装配 agent 裁决循环
    llm_provider: Any = None
    llm_max_tokens: int | None = None
    tool_deps: AgentToolDeps | None = None
    judge_max_steps: int = 12
    prompt_builder: ProactivePromptBuilder | None = None
    # ProactiveStateStore 式状态库（resolve 查重 + deliver 落库）
    state_store: Any = None
    # 异步发送函数 async (message: str) -> bool
    send_fn: Callable[[str], Awaitable[bool]] | None = None
    deduper: Any = None
    recent_proactive_fn: Callable[[], list] = lambda: []

def build_proactive_engine(
    cfg: Any,
    deps: ProactiveEngineDeps | None = None,
) -> tuple[ProactiveKernel, ProactiveLoop]:
    """组装 (kernel, loop)。

    cfg 提供 channel / chat_id 与调度参数（duck typing，
    ProactiveConfig 或等价对象均可）。
    """
    deps = deps or ProactiveEngineDeps()
    modules: list[Any] = []

    # gate 阶段：昼夜静默（配置给出或默认启用）
    modules.append(
        DayNightGateModule(deps.daynight_config or DayNightConfig())
    )

    # source 阶段：三路取数（容器给出才装配）
    if deps.data_sources is not None:
        content_limit = int(
            getattr(cfg, "agent_tick_content_limit", 5) or 5
        )
        modules.append(ProactiveSourceModule(
            ProactiveSource(deps.data_sources, content_limit=content_limit)
        ))

    # prompt 阶段：系统提示词 + 运行时上下文（恒装配）
    modules.append(ProactivePromptModule(
        deps.prompt_builder or ProactivePromptBuilder()
    ))
    # prompt 阶段附加：情绪语气 + 反馈统计（各自库路径给出才装配）
    if deps.emotion_db_path is not None:
        modules.append(EmotionPromptModule(deps.emotion_db_path))
    if deps.feedback_db_path is not None:
        modules.append(FeedbackStatsModule(deps.feedback_db_path))

    # judge 阶段：agent 裁决循环（LLM 给出才装配）
    if deps.llm_provider is not None:
        modules.append(AgentJudgeModule(
            tool_pick_fn=build_tool_pick_fn(
                deps.llm_provider, max_tokens=deps.llm_max_tokens
            ),
            tool_deps=deps.tool_deps or AgentToolDeps(),
            max_steps=deps.judge_max_steps,
        ))

    # resolve 阶段：三段查重（恒装配，内部依赖全可选）
    modules.append(ProactiveResolveModule(ProactiveResolver(
        deduper=deps.deduper,
        recent_proactive_fn=deps.recent_proactive_fn,
        is_delivery_duplicate_fn=_delivery_dup_fn(
            deps, _session_key(cfg)
        ),
    )))

    # deliver 阶段：投递执行（发送函数 + 状态库给出才装配）
    if deps.send_fn is not None and deps.state_store is not None:
        session_key = _session_key(cfg)
        modules.append(ProactiveDeliverModule(ProactiveDeliverer(
            session_key=session_key,
            send_fn=deps.send_fn,
            state_store=deps.state_store,
            deduper=deps.deduper,
            recent_proactive_fn=deps.recent_proactive_fn,
        )))

    # 调用方注入的额外模块
    modules.extend(deps.extra_modules)

    # schedule 阶段：恒装配
    scheduler = ProactiveScheduler(cfg=cfg, presence=deps.presence)
    modules.append(ProactiveScheduleModule(scheduler))

    kernel = ProactiveKernel(modules, gateway=deps.gateway)
    runner = ProactivePhaseRunner(modules)

    session_key = _session_key(cfg)
    loop = ProactiveLoop(
        runner=runner,
        scheduler=scheduler,
        session_key=session_key,
    )
    logger.info(
        "[builder] 装配完成 modules=%d session=%s gateway=%s judge=%s",
        len(modules), session_key or "-", deps.gateway is not None,
        deps.llm_provider is not None,
    )
    return kernel, loop

def _delivery_dup_fn(
    deps: ProactiveEngineDeps, session_key: str
) -> Callable[[str, int], bool] | None:
    """resolve 的投递查重函数：state_store 给出才接。"""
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

def _session_key(cfg: Any) -> str:
    """cfg 的 channel + chat_id 组合会话键。"""
    channel = str(getattr(cfg, "default_channel", "") or "").strip()
    chat_id = str(getattr(cfg, "default_chat_id", "") or "").strip()
    if not channel or not chat_id:
        return ""
    return f"{channel}:{chat_id}"
