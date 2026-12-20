"""Agent 循环 —— ReAct（推理 + 行动）。"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass

from mind.config import Config
from mind.consolidation import MemoryConsolidator
from mind.memory import MemoryStore
from mind.provider import LLMProvider, LLMResponse
from mind.prompt import PromptBuilder
from mind.session import Session
from mind.session_store import SessionStore
from mind.stats import TurnStats
from mind.tools import ToolRegistry, build_core_tools
from mind.permission import create_default_permission
from mind.vector_store import VectorStore
from mind.compaction import ContextCompactor
from mind.lightweight_assistant import LightweightModelAssistant
from mind.extensions.lifecycle import TurnContext, invoke_hooks
from events import EventHub, TurnCompleted
from initiative.presence import PresenceStore
from extensions.manager import ExtensionManager
from core.diagnostics import bind_context, get_logger, trace_span

log = get_logger(__name__)


class TurnInterruptedError(RuntimeError):
    """Turn 被外部中断。"""

    def __init__(self, turn_id: str) -> None:
        super().__init__(f"turn {turn_id} was interrupted")
        self.turn_id = turn_id


@dataclass
class _InterruptToken:
    """单轮 turn 的中断令牌。"""

    turn_id: str
    requested: bool = False


def _merge_usage(target: dict[str, int], source: dict[str, int]) -> None:
    """合并 LLM 返回的 token 用量到累积 dict。"""
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        val = source.get(key, 0)
        if isinstance(val, (int, float)):
            target[key] = target.get(key, 0) + int(val)


class MindLoop:
    """ReAct 循环：接收用户输入 → 调用 LLM → 执行工具 → 返回回复。"""

    def __init__(
        self,
        config: Config,
        bus: EventHub | None = None,
        presence: PresenceStore | None = None,
    ) -> None:
        self._config = config
        self._provider = LLMProvider.from_config(config)
        self._memory = MemoryStore(config.workspace)
        self._session_store = SessionStore(config.workspace / "sessions.db")
        self._session_id = self._session_store.get_or_create_active_session()
        self._session = self._load_session(self._session_id)
        self._vector_store = VectorStore()
        self._refresh_vector_store()
        self._tools = build_core_tools(
            self._memory,
            permission=create_default_permission(),
            vector_store=self._vector_store,
        )
        # 初始化轻量模型辅助器
        fast_provider = LLMProvider.for_fast(config)
        self._lightweight_assistant = LightweightModelAssistant(fast_provider)
        self._consolidator = MemoryConsolidator(
            self._provider, self._memory, self._lightweight_assistant
        )
        # 初始化上下文压缩器
        context_window = getattr(self._config.llm, 'context_window', 128000)
        context_compaction = getattr(self._config, "context_compaction", None)
        keep_recent = getattr(context_compaction, "keep_recent_tokens", 20000) if context_compaction else 20000
        self._compactor = ContextCompactor(
            provider=self._provider,
            context_window=context_window,
            keep_recent_tokens=keep_recent,
        )
        self._bus = bus or EventHub()
        self._presence = presence
        self._extension_manager: ExtensionManager | None = None
        self._stats = TurnStats()
        self._active_token: _InterruptToken | None = None
        self._active_task: asyncio.Task | None = None
        self._mcp_registry = self._build_mcp_registry()
        from mind.optimizer import MemoryOptimizer, MemoryOptimizerLoop

        consolidation = getattr(self._config, "consolidation", None)
        raw_interval = getattr(consolidation, "optimizer_interval_seconds", 64800)
        interval = raw_interval if isinstance(raw_interval, int) and raw_interval > 0 else 64800
        self._optimizer = MemoryOptimizer(config.workspace)
        self._optimizer_loop = MemoryOptimizerLoop(self._optimizer, interval_seconds=interval)
        self._optimizer_task: asyncio.Task | None = None
        # 反馈回路：对话提交后给上一条主动推送做跟进评分
        self._feedback_loop: "FeedbackLoop | None" = None
        self._feedback_task: asyncio.Task | None = None

        # 语义记忆：本地 TF-IDF backend + SQLite 向量缓存，挂到 MemoryStore
        from mind.embeddings import EmbeddingStore, LocalTFIDFBackend

        embedding_backend = LocalTFIDFBackend()
        embedding_backend.fit(self._collect_memory_corpus())
        self._embedding_store = EmbeddingStore(
            embedding_backend, config.workspace / "embeddings.db"
        )
        self._memory.attach_embedding_store(self._embedding_store)

        # Self.md 自我模型：读取后注入系统提示词
        from initiative.self_model import SelfModelManager

        self._self_model = SelfModelManager(config.workspace)
        self._load_extensions()
        self._register_bus_handlers()
        self._refresh_system_prompt()

    def _collect_memory_corpus(self) -> list[str]:
        """收集用于 embedding fit 的语料（长期记忆 + 待归档候选）。"""
        corpus: list[str] = []
        for line in self._memory.read_all().splitlines():
            line = line.strip()
            if line.startswith("- ") and line[2:].strip():
                corpus.append(line[2:].strip())
        corpus.extend(f for f in self._memory.read_pending() if f.strip())
        return corpus

    def start_optimizer_loop(self) -> asyncio.Task:
        """启动 PENDING.md 定时归档后台循环（幂等）。"""
        if self._optimizer_task is not None and not self._optimizer_task.done():
            return self._optimizer_task
        self._optimizer_task = asyncio.create_task(
            self._optimizer_loop.run(), name="memory-optimizer-loop"
        )
        return self._optimizer_task

    def start_feedback_loop(self) -> asyncio.Task:
        """启动反馈回路（对话提交 → 跟进评分 → 落库 → 情绪更新，幂等）。

        监听总线上的 TurnCompleted 事件。主动推送须先记进会话
        （带 proactive 标记），其后的用户回复才会被归因评分。
        """
        if self._feedback_task is not None and not self._feedback_task.done():
            return self._feedback_task
        if self._feedback_loop is None:
            from initiative.proactive_feedback_module import FeedbackLoop

            workspace = self._config.workspace
            self._feedback_loop = FeedbackLoop(
                session_store=self._session_store,
                feedback_db_path=workspace / "feedback" / "feedback.db",
                emotion_db_path=workspace / "emotion" / "emotion.db",
                bus=self._bus,
            )
        self._feedback_task = asyncio.create_task(
            self._feedback_loop.run(), name="feedback-loop"
        )
        return self._feedback_task

    @property
    def feedback_loop(self) -> "FeedbackLoop | None":
        """反馈回路实例（未启动时为 None）。"""
        return self._feedback_loop

    async def run_optimizer_now(self) -> int:
        """立即执行一轮归档，返回归档条数。"""
        return await self._optimizer.optimize()

    @property
    def optimizer(self) -> "MemoryOptimizer":
        return self._optimizer

    def _build_mcp_registry(self) -> "McpRegistry | None":
        """根据配置构造 McpRegistry（只注册，不启动子进程）。"""
        servers = getattr(self._config, "mcp_servers", None) or {}
        enabled = [c for c in servers.values() if c.enabled]
        if not enabled:
            return None
        from mind.mcp import McpRegistry

        registry = McpRegistry()
        for server in enabled:
            registry.add(
                server.name,
                server.command,
                env=server.env or None,
                cwd=server.cwd,
            )
        return registry

    async def setup_mcp(self) -> int:
        """启动所有 MCP server 并把远端工具注册到 ToolRegistry。

        单个 server 失败不影响其它 server，只记录日志。

        Returns:
            成功注册的远端工具数量。
        """
        if self._mcp_registry is None:
            return 0
        registered = 0
        for name, client in list(self._mcp_registry._clients.items()):
            try:
                await client.connect()
            except Exception as exc:
                log.warning("MCP server %s 连接失败，跳过: %s", name, exc)
                continue
        for wrapper in self._mcp_registry.collect_tools():
            self._tools.register(wrapper)  # type: ignore[arg-type]
            registered += 1
        if registered:
            log.info(
                "MCP 工具已注册",
                extra={"event": "mcp_tools_registered", "counts": registered},
            )
        return registered

    @property
    def mcp_registry(self) -> "McpRegistry | None":
        return self._mcp_registry

    @property
    def stats(self) -> TurnStats:
        return self._stats

    @property
    def is_busy(self) -> bool:
        """是否正在执行 turn（可用于主动推送判断）。"""
        return self._active_token is not None

    def interrupt_current(self, reason: str | None = None) -> bool:
        """请求中断当前正在执行的 turn。

        Returns:
            True 表示成功标记了一个活跃 turn，False 表示当前没有 turn。
        """
        token = self._active_token
        if token is None or token.requested:
            return False
        token.requested = True
        log.info("MindLoop 收到中断请求 turn_id=%s reason=%s", token.turn_id, reason or "-")
        return True

    def _check_interrupted(self, token: _InterruptToken) -> None:
        """检查中断标记，触发则抛出。"""
        if token.requested:
            raise TurnInterruptedError(token.turn_id)

    async def run(self, user_input: str, max_steps: int = 10) -> str:
        """执行一轮对话：用户输入 → 可能多轮工具调用 → 最终回复。"""

        with trace_span(
            "mind_loop.run",
            session=self._session_id,
            action="turn_start",
        ):
            log.info(
                "turn started",
                extra={"event": "turn_started", "action": "turn_start"},
            )
            self._session.add_user(user_input)

            # 生命周期钩子：before_turn
            turn_context = TurnContext(
                session_id=self._session_id,
                user_message=user_input
            )
            await invoke_hooks("before_turn", turn_context)

            # 如果 before_turn 钩子要求跳过，直接返回
            if turn_context.should_skip:
                log.info("turn skipped by before_turn hook")
                return turn_context.skip_reason
            if self._presence is not None:
                self._presence.record_user_message()

            start = time.monotonic()
            total_usage: dict[str, int] = {}
            tool_names: list[str] = []

            for _step in range(max_steps):
                # 生命周期钩子：before_reasoning
                await invoke_hooks("before_reasoning", turn_context)

                messages = await self._build_messages(turn_context)
                response = await self._provider.chat(
                    messages, tools=self._tools.get_schemas()
                )
                _merge_usage(total_usage, response.usage)

                # 生命周期钩子：after_reasoning
                await invoke_hooks("after_reasoning", turn_context)

                # 没有 tool_calls → 最终回复
                if not response.tool_calls:
                    self._session.add_assistant(response.content)
                    await self._emit_turn_committed(user_input, response.content)
                    latency_ms = (time.monotonic() - start) * 1000
                    self._stats.record(
                        session_id=self._session_id,
                        user_input=user_input,
                        assistant_reply=response.content,
                        tool_calls=tool_names,
                        usage=total_usage,
                        latency_ms=latency_ms,
                    )

                    # 生命周期钩子：after_turn
                    await invoke_hooks("after_turn", turn_context)
                    log.info(
                        "turn finished",
                        extra={
                            "event": "turn_finished",
                            "step_count": _step + 1,
                            "tool_count": len(tool_names),
                            "latency_ms": round(latency_ms, 2),
                            "action": "respond",
                        },
                    )

                    return response.content

                # 有 tool_calls → 执行工具后继续循环
                tool_names.extend(c.name for c in response.tool_calls)
                with bind_context(event="tool_execution", counts=len(response.tool_calls)):
                    log.info(
                        f"executing {len(response.tool_calls)} tool call(s)",
                        extra={
                            "event": "tool_calls",
                            "action": "tool_execute",
                            "counts": len(response.tool_calls),
                        },
                    )
                    await self._execute_tool_calls(response)

            message = "（达到最大工具调用次数，终止本轮）"
            self._session.add_assistant(message)
            latency_ms = (time.monotonic() - start) * 1000
            self._stats.record(
                session_id=self._session_id,
                user_input=user_input,
                assistant_reply=message,
                tool_calls=tool_names,
                usage=total_usage,
                latency_ms=latency_ms,
            )

            # 生命周期钩子：after_turn
            await invoke_hooks("after_turn", turn_context)
            log.info(
                "turn finished with max steps",
                extra={
                    "event": "turn_finished",
                    "step_count": max_steps,
                    "tool_count": len(tool_names),
                    "latency_ms": round(latency_ms, 2),
                    "action": "max_steps",
                },
            )

            return message

    async def run_stream(
        self, user_input: str, max_steps: int = 10
    ):
        """执行一轮对话，并逐段产出最终回复文本。"""

        self._session.add_user(user_input)
        if self._presence is not None:
            self._presence.record_user_message()

        # 注册中断令牌 + 持有当前 task 句柄
        token = _InterruptToken(turn_id=uuid.uuid4().hex)
        self._active_token = token
        self._active_task = asyncio.current_task()

        try:
            # 创建 TurnContext
            turn_context = TurnContext(session_id=self._session_id, user_message=user_input)

            # 生命周期钩子：before_turn
            await invoke_hooks("before_turn", turn_context)

            if turn_context.should_skip:
                yield turn_context.skip_reason
                return

            start = time.monotonic()
            total_usage: dict[str, int] = {}
            tool_names: list[str] = []

            for _step in range(max_steps):
                # 生命周期钩子：before_reasoning
                await invoke_hooks("before_reasoning", turn_context)
                self._check_interrupted(token)

                response: LLMResponse | None = None
                async for event in self._provider.chat_stream(
                    await self._build_messages(turn_context), tools=self._tools.get_schemas()
                ):
                    self._check_interrupted(token)
                    if event.content:
                        yield event.content
                    if event.response is not None:
                        response = event.response
                if response is None:
                    raise RuntimeError("LLM 流式响应缺少最终结果")
                _merge_usage(total_usage, response.usage)

                # 生命周期钩子：after_reasoning
                await invoke_hooks("after_reasoning", turn_context)
                self._check_interrupted(token)

                if not response.tool_calls:
                    self._session.add_assistant(response.content)
                    await self._emit_turn_committed(user_input, response.content)
                    latency_ms = (time.monotonic() - start) * 1000
                    self._stats.record(
                        session_id=self._session_id,
                        user_input=user_input,
                        assistant_reply=response.content,
                        tool_calls=tool_names,
                        usage=total_usage,
                        latency_ms=latency_ms,
                    )

                    # 生命周期钩子：after_turn
                    await invoke_hooks("after_turn", turn_context)

                    return
                tool_names.extend(c.name for c in response.tool_calls)
                await self._execute_tool_calls(response)
                self._check_interrupted(token)

            message = "（达到最大工具调用次数，终止本轮）"
            self._session.add_assistant(message)
            latency_ms = (time.monotonic() - start) * 1000
            self._stats.record(
                session_id=self._session_id,
                user_input=user_input,
                assistant_reply=message,
                tool_calls=tool_names,
                usage=total_usage,
                latency_ms=latency_ms,
            )

            # 生命周期钩子：after_turn
            await invoke_hooks("after_turn", turn_context)

            yield message
        finally:
            # 清理中断令牌，关闭 turn
            if self._active_token is token:
                self._active_token = None
                self._active_task = None

    async def _execute_tool_calls(self, response: LLMResponse) -> None:
        """持久化模型工具调用，并按顺序执行工具。"""

        tool_call_dicts = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.dumps(call.arguments, ensure_ascii=False),
                },
            }
            for call in response.tool_calls
        ]
        self._session.add_assistant(response.content, tool_calls=tool_call_dicts)
        for call in response.tool_calls:
            result = await self._tools.execute(call)
            self._session.add_tool_result(call.id, result)

    async def _build_messages(self, turn_context: TurnContext) -> list[dict]:
        # 生命周期钩子：prompt_render（在构建消息之前）
        await invoke_hooks("prompt_render", turn_context)
        
        messages = [{"role": "system", "content": self._system_prompt}]
        messages.extend(
            self._session.get_history(self._config.max_history_tokens)
        )
        
        # 检查是否需要上下文压缩
        if self._compactor.should_compact(messages):
            log.info("触发上下文压缩")
            try:
                messages, checkpoint = await self._compactor.compact(messages)
                log.info(
                    "压缩完成: generation=%d, tokens=%d→%d",
                    checkpoint.generation,
                    checkpoint.estimated_tokens_before,
                    checkpoint.estimated_tokens_after,
                )
            except Exception as exc:
                log.warning("上下文压缩失败: %s", exc)
        
        return messages


    def _register_bus_handlers(self) -> None:
        """注册事件总线 handler。"""

        async def on_turn_committed(event: TurnCompleted) -> None:
            cfg = getattr(self._config, "consolidation", None)
            if cfg is not None and cfg.enabled:
                try:
                    await self._consolidator.consolidate(
                        event.user_input, event.assistant_reply
                    )
                except Exception as exc:
                    log.warning("记忆归档失败: %s", exc)

        self._bus.on("turn_committed", on_turn_committed)

    async def _emit_turn_committed(
        self, user_input: str, assistant_reply: str
    ) -> None:
        """发布 TurnCompleted 事件，触发后台记忆归档等副作用。"""

        await self._bus.enqueue(
            TurnCompleted(
                session_id=self._session_id,
                user_input=user_input,
                assistant_reply=assistant_reply,
            )
        )

    def _load_session(self, session_id: str) -> Session:
        """从 SQLite 恢复指定会话的内存视图。"""

        messages = self._session_store.load_messages(session_id)
        return Session(
            messages,
            persist_message=lambda message: self._session_store.append_message(
                session_id, message
            ),
        )

    def reset_session(self) -> None:
        """切换到新的活动会话，保留旧会话历史。"""

        self._session_id = self._session_store.create_active_session()
        self._session = self._load_session(self._session_id)

    def get_pending_memories(self) -> list[str]:
        """返回尚未提升的候选长期记忆。"""

        return self._memory.unpromoted_pending()

    def list_sessions(self) -> list[dict]:
        """列出所有会话。"""
        return self._session_store.list_sessions()

    def get_session_history(self, session_id: str) -> list[dict] | None:
        """获取指定会话的消息历史。"""
        info = self._session_store.get_session_id_for_export(session_id)
        if info is None:
            return None
        return self._session_store.load_messages(session_id)

    def switch_session(self, session_id: str) -> bool:
        """切换到已有会话，返回是否成功。"""
        info = self._session_store.get_session_id_for_export(session_id)
        if info is None:
            return False
        self._session_id = session_id
        self._session = self._load_session(session_id)
        return True

    def export_session_markdown(self, session_id: str) -> str | None:
        """将会话历史导出为 Markdown。"""
        info = self._session_store.get_session_id_for_export(session_id)
        if info is None:
            return None
        messages = self._session_store.load_messages(session_id)
        lines = [f"# 会话导出 {session_id}", ""]
        lines.append(f"创建时间：{info['created_at']}")
        lines.append("")
        for msg in messages:
            role = msg["role"]
            content = msg.get("content", "")
            if role == "user":
                lines.append(f"## 用户")
                lines.append("")
                lines.append(content)
                lines.append("")
            elif role == "assistant":
                lines.append(f"## 助手")
                lines.append("")
                lines.append(content)
                lines.append("")
            elif role == "tool":
                lines.append(f"<details><summary>工具结果 ({msg.get('tool_call_id', '')})</summary>")
                lines.append("")
                lines.append(f"```\n{content}\n```")
                lines.append("")
                lines.append("</details>")
                lines.append("")
        return "\n".join(lines)

    def promote_pending_memories(self) -> list[str]:
        """将候选记忆提升到长期记忆。"""

        facts = self._memory.promote_pending()
        if facts:
            self._refresh_system_prompt()
        return facts

    def _refresh_system_prompt(self) -> None:
        """用最新长期记忆与自我认知重建系统提示词。"""

        memory_text = self._memory.read_all().strip()
        self_text = ""
        self_model = getattr(self, "_self_model", None)
        if self_model is not None:
            try:
                self_text = self_model.load().to_markdown().strip()
            except Exception as exc:
                log.warning("Self.md 加载失败，跳过注入: %s", exc)
        self._system_prompt = PromptBuilder(self._config.prompt).build(
            memory_text, self_text=self_text
        )
        self._refresh_vector_store()

    def _refresh_vector_store(self) -> None:
        """用当前长期记忆重建向量索引。"""
        all_text = self._memory.read_all().strip()
        facts = [
            line.lstrip("- ").strip()
            for line in all_text.splitlines()
            if line.strip().startswith("- ")
        ]
        if facts:
            self._vector_store.rebuild(facts)

    def _load_extensions(self) -> None:
        """加载配置中指定的插件目录，注册工具。

        加载完后启动热重载监控（让新建/修改的扩展无需重启进程即生效）。
        """
        extensions_dir = getattr(self._config, "extensions_dir", None)
        if extensions_dir is None or not extensions_dir.exists():
            return
        self._extension_manager = ExtensionManager(extensions_dir)
        loaded = self._extension_manager.load_all(self._tools)
        if loaded:
            log.info("已加载 %d 个插件", len(loaded))

        poll_interval = float(
            getattr(self._config, "extensions_poll_interval", 2.0) or 0.0
        )
        if poll_interval <= 0:
            return
        from mind.extensions.hot_reload import init_hot_reloader

        def _on_reload() -> None:
            if self._extension_manager is None:
                return
            try:
                self._extension_manager.load_all(self._tools)
            except Exception as exc:
                log.warning("热重载失败: %s", exc)

        init_hot_reloader(
            extensions_dir,
            poll_interval=poll_interval,
            on_reload=_on_reload,
        )
        self._hot_reloader = None  # 由 start_hot_reload() 在 async 上下文启动
        self._hot_reloader_dir = extensions_dir
        self._hot_reloader_poll = poll_interval

    def start_hot_reload(self) -> None:
        """在异步上下文启动热重载监控任务（必须在 event loop 内调用）。

        分离构造与启动的原因：MindLoop.__init__ 是同步代码，无法直接
        asyncio.create_task；上层入口（web/telegram/control/cli）拿到 agent
        后应调用此方法。
        """
        reloader = getattr(self, "_hot_reloader", None)
        if reloader is None or getattr(self, "_hot_reloader_dir", None) is None:
            return
        try:
            reloader.start()
            log.info("热重载监控已启动")
        except RuntimeError as exc:
            log.warning("热重载监控启动失败: %s", exc)

    async def aclose(self) -> None:
        try:
            await self._bus.drain()
            if self._feedback_task is not None and not self._feedback_task.done():
                await self._feedback_loop.flush()
                self._feedback_task.cancel()
                try:
                    await self._feedback_task
                except (asyncio.CancelledError, Exception):
                    pass
            if self._extension_manager is not None:
                await self._extension_manager.unload_all()
            if self._mcp_registry is not None:
                await self._mcp_registry.close_all()
            if self._optimizer_task is not None and not self._optimizer_task.done():
                self._optimizer_loop.stop()
                self._optimizer_task.cancel()
                try:
                    await self._optimizer_task
                except (asyncio.CancelledError, Exception):
                    pass
            reloader = getattr(self, "_hot_reloader", None)
            if reloader is not None:
                reloader.stop()
            await self._provider.aclose()
        finally:
            self._session_store.close()
