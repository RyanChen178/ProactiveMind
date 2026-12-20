"""引擎接线集成测试：真实状态库 + 真实心跳库 + 假 LLM 跑完整链路。

与单元测试用假件不同，这里用真实的 ProactiveStateStore / PresenceStore，
验证装配出来的引擎在运行期真的会走准入、执行 gate 概率、记审计、落指纹。
"""

from __future__ import annotations

import asyncio
import json
import random
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, call

from initiative.presence import PresenceStore
from initiative.proactive_builder import (
    ANYACTION_QUOTA_FILENAME,
    ProactiveEngineDeps,
    build_proactive_engine,
)
from initiative.proactive_daynight_module import DayNightConfig
from initiative.proactive_frame import new_frame
from initiative.proactive_gateway import DataGateway
from initiative.proactive_state import ProactiveStateStore

SESSION = "telegram:12345"


def _cfg(**overrides):
    base = {
        "default_channel": "telegram",
        "default_chat_id": "12345",
        "agent_tick_content_limit": 5,
        "interval_seconds": 1800,
        "tick_interval_s0": 4800,
        "tick_interval_s1": 2400,
        "tick_jitter": 0.0,
        "score_weight_energy": 0.40,
        "agent_tick_delivery_cooldown_hours": 1,
        "agent_tick_context_prob": 0.0,
        "context_only_daily_max": 1,
        "context_only_min_interval_hours": 12,
        "anyaction_daily_max_actions": 24,
        "anyaction_min_interval_seconds": 0,
        "anyaction_probability_min": 1.0,
        "anyaction_probability_max": 1.0,
        "anyaction_reset_hour_local": 12,
        "anyaction_timezone": "UTC",
        "judge_send_threshold": 0.60,
        "agent_tick_max_steps": 35,
        "delivery_dedupe_hours": 24,
        "message_dedupe_enabled": True,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


@dataclass
class _ToolCall:
    id: str
    name: str
    arguments: dict = field(default_factory=dict)


@dataclass
class _Resp:
    content: str = ""
    tool_calls: list = field(default_factory=list)


class _ScriptedProvider:
    """按脚本返回工具调用；脚本耗尽后返回纯文本（弃权）。"""

    def __init__(self, script: list[dict]):
        self._script = list(script)
        self.calls: list[list[dict]] = []

    async def chat(self, messages, tools=None, max_tokens=None):
        self.calls.append([dict(m) for m in messages])
        if not self._script:
            return _Resp(content="(本轮不调用工具)")
        call = self._script.pop(0)
        return _Resp(tool_calls=[
            _ToolCall(call["id"], call["name"], dict(call["input"]))
        ])


REPLY_SCRIPT = [
    {"id": "1", "name": "mark_interesting",
     "input": {"item_ids": ["feed:c1"], "reason": "命中兴趣"}},
    {"id": "2", "name": "message_push",
     "input": {"message": "NAVI 夺冠了", "evidence": ["feed:c1"]}},
    {"id": "3", "name": "finish_turn", "input": {"decision": "reply"}},
]

SKIP_SCRIPT = [
    {"id": "1", "name": "mark_not_interesting",
     "input": {"item_ids": ["feed:c1"]}},
    {"id": "2", "name": "finish_turn",
     "input": {"decision": "skip", "reason": "no_content"}},
]

ALERT = {"id": "a1", "ack_server": "alarm", "title": "服务器告警",
         "kind": "alert"}
CONTENT = {"id": "c1", "ack_server": "feed", "title": "CS 赛果",
           "source": "rss", "url": ""}


class _EngineCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.workspace = Path(self._tmp.name)
        self.state = ProactiveStateStore(self.workspace / "proactive.db")
        self.presence = PresenceStore(self.workspace / "presence.db")
        self.sent: list[str] = []
        self.cfg = _cfg()

    def tearDown(self) -> None:
        self.state.close()
        self.presence.close()
        self._tmp.cleanup()

    async def _send(self, message: str) -> bool:
        self.sent.append(message)
        return True

    def _gateway(self, *, alerts=(), contents=(), calls: list | None = None):
        async def alert_fn():
            return [dict(a) for a in alerts]

        async def feed_fn(limit):
            if calls is not None:
                calls.append(limit)
            return [dict(c) for c in contents][:limit]

        async def context_fn():
            return []

        return DataGateway(
            alert_fn=alert_fn, feed_fn=feed_fn, context_fn=context_fn,
        )

    def _build(self, provider, gateway, **extra):
        deps = ProactiveEngineDeps(
            presence=self.presence,
            state_store=self.state,
            send_fn=extra.pop("send_fn", self._send),
            llm_provider=provider,
            gateway=gateway,
            rng=random.Random(7),
            **extra,
        )
        return build_proactive_engine(self.cfg, deps)


class ReplyPathTest(_EngineCase):
    async def test_reply_reaches_send_and_leaves_full_audit_trail(self) -> None:
        provider = _ScriptedProvider(REPLY_SCRIPT)
        kernel, _ = self._build(provider, self._gateway(contents=[CONTENT]))

        score = await kernel.run_tick(SESSION)

        self.assertEqual(score, 0.0)
        self.assertEqual(self.sent, ["NAVI 夺冠了"])

        # 投递指纹落库 → 投递级查重可命中
        runs = self.state.recent_tick_runs(SESSION)
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["terminal_action"], "reply")
        self.assertEqual(runs[0]["delivery_status"], "sent")
        self.assertEqual(runs[0]["steps_taken"], 3)
        self.assertEqual(runs[0]["content_count"], 1)
        self.assertEqual(runs[0]["cited_ids"], ["feed:c1"])
        self.assertEqual(runs[0]["interesting_ids"], ["feed:c1"])
        self.assertEqual(runs[0]["final_message"], "NAVI 夺冠了")
        self.assertIsNone(runs[0]["gate_exit"])

        # 每个工具步骤都有审计行
        steps = self.state.tick_steps(runs[0]["tick_id"])
        self.assertEqual(
            [s["tool_name"] for s in steps],
            ["mark_interesting", "message_push", "finish_turn"],
        )
        self.assertEqual(steps[-1]["terminal_action_after"], "reply")

        # 冷却窗口内已有一次投递
        self.assertEqual(self.state.count_deliveries_in_window(SESSION, 1), 1)

        # 开场指令在首次 LLM 调用的末尾
        first = provider.calls[0]
        self.assertEqual(first[0]["role"], "system")
        self.assertEqual(first[-1]["role"], "user")
        self.assertIn("开始本轮主动推送处理", first[-1]["content"])
        self.assertIn("CS 赛果", first[1]["content"])

    async def test_identical_push_deduped_by_delivery_fingerprint(self) -> None:
        self.cfg = _cfg(agent_tick_delivery_cooldown_hours=0)
        provider = _ScriptedProvider(REPLY_SCRIPT + REPLY_SCRIPT)
        kernel, _ = self._build(provider, self._gateway(contents=[CONTENT]))

        await kernel.run_tick(SESSION)
        score = await kernel.run_tick(SESSION)

        self.assertEqual(score, 0.0)
        self.assertEqual(self.sent, ["NAVI 夺冠了"])  # 第二次没发
        runs = self.state.recent_tick_runs(SESSION)
        self.assertEqual(len(runs), 2)
        self.assertEqual(runs[0]["delivery_status"], "skipped")

    async def test_quota_records_reply(self) -> None:
        provider = _ScriptedProvider(REPLY_SCRIPT)
        kernel, _ = self._build(provider, self._gateway(contents=[CONTENT]))
        await kernel.run_tick(SESSION)
        quota = json.loads(
            (self.workspace / ANYACTION_QUOTA_FILENAME).read_text(encoding="utf-8")
        )
        self.assertEqual(quota["used"], 1)

    async def test_skip_does_not_touch_quota(self) -> None:
        provider = _ScriptedProvider(SKIP_SCRIPT)
        kernel, _ = self._build(provider, self._gateway(contents=[CONTENT]))
        await kernel.run_tick(SESSION)
        quota = json.loads(
            (self.workspace / ANYACTION_QUOTA_FILENAME).read_text(encoding="utf-8")
        )
        self.assertEqual(quota["used"], 0)
        self.assertEqual(self.sent, [])
        runs = self.state.recent_tick_runs(SESSION)
        self.assertEqual(runs[0]["terminal_action"], "skip")
        self.assertEqual(runs[0]["skip_reason"], "no_content")
        self.assertEqual(runs[0]["discarded_ids"], ["feed:c1"])


class AdmissionGateTest(_EngineCase):
    async def _expect_gate_exit(
        self, reason: str, *, cfg=None, **deps_extra
    ) -> None:
        if cfg is not None:
            self.cfg = cfg
        provider = _ScriptedProvider(REPLY_SCRIPT)
        kernel, _ = self._build(
            provider, self._gateway(contents=[CONTENT]), **deps_extra
        )
        score = await kernel.run_tick(SESSION)
        self.assertIsNone(score)
        self.assertEqual(provider.calls, [])  # 没走到 LLM
        self.assertEqual(self.sent, [])
        runs = self.state.recent_tick_runs(SESSION)
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["gate_exit"], reason)
        self.assertIsNone(runs[0]["terminal_action"])

    async def test_passive_busy_blocks(self) -> None:
        provider = _ScriptedProvider([])
        kernel, _ = self._build(
            provider, self._gateway(contents=[CONTENT]),
            passive_busy_fn=lambda key: True,
        )
        score = await kernel.run_tick(SESSION)
        self.assertIsNone(score)
        runs = self.state.recent_tick_runs(SESSION)
        self.assertEqual(runs[0]["gate_exit"], "busy")

    async def test_no_target_blocks(self) -> None:
        await self._expect_gate_exit(
            "no_target", cfg=_cfg(default_chat_id=""),
        )

    async def test_cooldown_blocks_after_a_send(self) -> None:
        provider = _ScriptedProvider(REPLY_SCRIPT)
        kernel, _ = self._build(provider, self._gateway(contents=[CONTENT]))
        await kernel.run_tick(SESSION)
        self.assertEqual(len(self.sent), 1)

        provider2 = _ScriptedProvider(REPLY_SCRIPT)
        kernel2, _ = self._build(provider2, self._gateway(contents=[CONTENT]))
        score = await kernel2.run_tick(SESSION)

        self.assertIsNone(score)
        self.assertEqual(provider2.calls, [])
        self.assertEqual(len(self.sent), 1)
        runs = self.state.recent_tick_runs(SESSION)
        self.assertEqual(runs[0]["gate_exit"], "cooldown")

    async def test_anyaction_probability_zero_blocks(self) -> None:
        await self._expect_gate_exit(
            "presence",
            cfg=_cfg(
                anyaction_probability_min=0.0,
                anyaction_probability_max=0.0,
            ),
        )

    async def test_anyaction_quota_exhausted_blocks(self) -> None:
        await self._expect_gate_exit(
            "presence", cfg=_cfg(anyaction_daily_max_actions=0),
        )

    async def test_daynight_zero_probability_blocks(self) -> None:
        # 窗口覆盖几乎全天 + 通过概率 0 → 必拦，原因是插件 gate 写的
        await self._expect_gate_exit(
            "quiet_hours",
            daynight_config=DayNightConfig(
                start="00:00", end="23:59", pass_probability=0.0,
            ),
        )

    async def test_daynight_full_probability_passes(self) -> None:
        self.cfg = _cfg()
        provider = _ScriptedProvider(REPLY_SCRIPT)
        kernel, _ = self._build(
            provider, self._gateway(contents=[CONTENT]),
            daynight_config=DayNightConfig(
                start="00:00", end="23:59", pass_probability=1.0,
            ),
        )
        score = await kernel.run_tick(SESSION)
        self.assertEqual(score, 0.0)
        self.assertEqual(self.sent, ["NAVI 夺冠了"])
        runs = self.state.recent_tick_runs(SESSION)
        self.assertEqual(
            [e["provider_name"] for e in runs[0]["effects"]],
            ["daynight_gate"],
        )

    async def test_extension_gate_module_runs_before_admission(self) -> None:
        """扩展贡献的 gate 模块写在准入选通之前执行。"""
        order: list[str] = []

        class ExtGate:
            slot = "ext.blackout"
            phase = "proactive.gate"

            async def run(self, frame):
                order.append("ext")
                frame.slots["proactive:gate:pass_probability"] = 0.0
                frame.slots["proactive:gate:reason"] = "blackout"
                return frame

        provider = _ScriptedProvider(REPLY_SCRIPT)
        kernel, _ = self._build(
            provider, self._gateway(contents=[CONTENT]),
            extra_modules=[ExtGate()],
        )
        score = await kernel.run_tick(SESSION)
        self.assertIsNone(score)
        self.assertEqual(order, ["ext"])
        runs = self.state.recent_tick_runs(SESSION)
        self.assertEqual(runs[0]["gate_exit"], "blackout")


class ContextFallbackTest(_EngineCase):
    async def _fallback_flag(self, kernel) -> bool:
        frame = await kernel._runner.run(new_frame(SESSION))
        return bool(frame.slots["context_as_fallback_open"])

    async def test_rate_limited_by_real_store(self) -> None:
        self.cfg = _cfg(agent_tick_context_prob=1.0)
        kernel, _ = self._build(None, self._gateway())
        self.assertTrue(await self._fallback_flag(kernel))

        from datetime import datetime, timezone

        self.state.mark_context_only_send(SESSION, datetime.now(timezone.utc))
        # 12 小时内已有一次回退发送 → 关闭
        self.assertFalse(await self._fallback_flag(kernel))

    async def test_closed_without_probability(self) -> None:
        kernel, _ = self._build(None, self._gateway())
        self.assertFalse(await self._fallback_flag(kernel))


class LoopThroughKernelTest(_EngineCase):
    async def test_loop_runs_gateway_prefetch_each_tick(self) -> None:
        """loop 经 kernel 执行 → 每轮都做网关预取（旧接线绕过了它）。"""
        self.cfg = _cfg(agent_tick_context_prob=0.0)
        calls: list[int] = []
        provider = _ScriptedProvider(SKIP_SCRIPT * 2)
        kernel, loop = self._build(
            provider, self._gateway(contents=[CONTENT], calls=calls),
        )

        sleeps: list[float] = []

        async def fake_sleep(seconds: float) -> None:
            sleeps.append(seconds)
            await asyncio.sleep(0)

        loop._sleep = fake_sleep
        loop._max_ticks = 2
        await loop.run()

        self.assertEqual(loop.tick_count, 2)
        self.assertEqual(calls, [5, 5])
        self.assertEqual(len(self.state.recent_tick_runs(SESSION)), 2)


class NoLlmTest(_EngineCase):
    async def test_without_llm_pipeline_still_audits(self) -> None:
        kernel, _ = self._build(None, self._gateway(contents=[CONTENT]))
        score = await kernel.run_tick(SESSION)
        self.assertIsNone(score)
        self.assertEqual(self.sent, [])
        runs = self.state.recent_tick_runs(SESSION)
        self.assertEqual(len(runs), 1)
        self.assertIsNone(runs[0]["terminal_action"])
        self.assertEqual(runs[0]["content_count"], 0)  # 没进裁决，未灌入上下文


class PresenceCompatTest(_EngineCase):
    async def test_real_presence_works_with_scheduler(self) -> None:
        """真实心跳库兼容按会话取值的调度器（旧实现会 TypeError）。"""
        from datetime import datetime, timedelta, timezone

        from initiative.proactive_schedule import ProactiveScheduler

        self.presence.record_user_message(
            datetime.now(timezone.utc) - timedelta(minutes=1)
        )
        scheduler = ProactiveScheduler(
            cfg=self.cfg, presence=self.presence,
            target_session_key_fn=lambda: SESSION,
        )
        recent = scheduler.next_interval(None)
        self.assertGreater(recent, 0)

        self.presence.record_user_message(
            datetime.now(timezone.utc) - timedelta(days=30)
        )
        idle = scheduler.next_interval(None)
        # 久未互动 → 分数高 → 短间隔
        self.assertLess(idle, recent)

    def test_presence_per_session(self) -> None:
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc)
        self.presence.record_user_message(now, session_key="tg:1")
        self.presence.record_user_message(
            now.replace(year=2020), session_key="tg:2"
        )
        self.assertEqual(
            self.presence.get_last_user_at("tg:1").astimezone(timezone.utc), now
        )
        self.assertIsNone(self.presence.get_last_user_at("tg:3"))
        self.assertEqual(
            self.presence.most_recent_user_at().astimezone(timezone.utc), now
        )
        self.assertIsNone(self.presence.get_last_user_at())
        self.presence.record_proactive_sent(now, session_key="tg:1")
        self.assertEqual(
            self.presence.get_last_proactive_at("tg:1").astimezone(timezone.utc),
            now,
        )


class DeliverySideEffectsTest(_EngineCase):
    """发送前后：主动消息入会话（带标记）、记主动推送心跳。"""

    def _sessions(self):
        from mind.session_store import SessionStore

        return SessionStore(self.workspace / "sessions.db")

    async def test_reply_persists_proactive_message_and_presence(self) -> None:
        sessions = self._sessions()
        try:
            sid = sessions.get_or_create_active_session()
            persisted: list[tuple[str, list[str]]] = []

            async def persist(message: str, evidence: list[str]) -> None:
                persisted.append((message, list(evidence)))
                sessions.append_proactive_message(
                    sid, message, evidence_item_ids=evidence,
                )

            provider = _ScriptedProvider(REPLY_SCRIPT)
            kernel, _ = self._build(
                provider, self._gateway(contents=[CONTENT]),
                persist_proactive_fn=persist,
            )
            await kernel.run_tick(SESSION)

            self.assertEqual(persisted, [("NAVI 夺冠了", ["feed:c1"])])
            pushes = sessions.recent_proactive_messages(
                sid, before_sequence=999, limit=8,
            )
            self.assertEqual([p.content for p in pushes], ["NAVI 夺冠了"])
            self.assertIn("feed:c1", pushes[0].extra)
            # 会话历史仍是干净的 OpenAI 格式
            self.assertEqual(
                sessions.load_messages(sid),
                [{"role": "assistant", "content": "NAVI 夺冠了"}],
            )
            # 主动推送心跳
            self.assertIsNotNone(
                self.presence.get_last_proactive_at(SESSION)
            )
        finally:
            sessions.close()

    async def test_skip_persists_nothing(self) -> None:
        sessions = self._sessions()
        try:
            persisted: list[str] = []

            async def persist(message: str, evidence: list[str]) -> None:
                persisted.append(message)

            provider = _ScriptedProvider(SKIP_SCRIPT)
            kernel, _ = self._build(
                provider, self._gateway(contents=[CONTENT]),
                persist_proactive_fn=persist,
            )
            await kernel.run_tick(SESSION)
            self.assertEqual(persisted, [])
            self.assertIsNone(
                self.presence.get_last_proactive_at(SESSION)
            )
        finally:
            sessions.close()

    async def test_persist_failure_does_not_block_send(self) -> None:
        async def boom(message: str, evidence: list[str]) -> None:
            raise RuntimeError("sessions.db locked")

        provider = _ScriptedProvider(REPLY_SCRIPT)
        kernel, _ = self._build(
            provider, self._gateway(contents=[CONTENT]),
            persist_proactive_fn=boom,
        )
        score = await kernel.run_tick(SESSION)
        self.assertEqual(score, 0.0)
        self.assertEqual(self.sent, ["NAVI 夺冠了"])

    async def test_send_failure_records_no_presence(self) -> None:
        async def failing_send(message: str) -> bool:
            return False

        provider = _ScriptedProvider(REPLY_SCRIPT)
        kernel, _ = self._build(
            provider, self._gateway(contents=[CONTENT]),
            send_fn=failing_send,
        )
        await kernel.run_tick(SESSION)
        self.assertIsNone(self.presence.get_last_proactive_at(SESSION))
        runs = self.state.recent_tick_runs(SESSION)
        self.assertEqual(runs[0]["delivery_status"], "failed")
        # 发送失败不落投递指纹 → 冷却不计、查重不拦
        self.assertEqual(self.state.count_deliveries_in_window(SESSION, 1), 0)


class FastSkipTest(_EngineCase):
    """没有任何候选数据时不叫醒模型。"""

    async def test_no_data_never_calls_llm(self) -> None:
        provider = _ScriptedProvider(REPLY_SCRIPT)   # 模型本来会回复
        kernel, _ = self._build(provider, self._gateway())
        score = await kernel.run_tick(SESSION)

        self.assertIsNone(score)
        self.assertEqual(provider.calls, [])
        self.assertEqual(self.sent, [])
        runs = self.state.recent_tick_runs(SESSION)
        self.assertEqual(runs[0]["terminal_action"], "skip")
        self.assertEqual(runs[0]["skip_reason"], "no_content")
        self.assertEqual(runs[0]["steps_taken"], 0)

    async def test_fallback_open_goes_to_judge_without_data(self) -> None:
        self.cfg = _cfg(agent_tick_context_prob=1.0)
        provider = _ScriptedProvider(SKIP_SCRIPT)
        kernel, _ = self._build(provider, self._gateway())
        score = await kernel.run_tick(SESSION)
        self.assertEqual(score, 0.0)
        self.assertEqual(len(provider.calls), 2)


class AckWiringTest(_EngineCase):
    """投递后按结局确认数据源。"""

    async def test_success_acks_only_cited_content(self) -> None:
        ack, alert_ack = AsyncMock(), AsyncMock()
        provider = _ScriptedProvider(REPLY_SCRIPT)
        kernel, _ = self._build(
            provider,
            self._gateway(alerts=[ALERT], contents=[CONTENT]),
            ack_fn=ack, alert_ack_fn=alert_ack,
        )
        await kernel.run_tick(SESSION)

        ack.assert_called_once_with("feed:c1", 168)
        alert_ack.assert_not_called()   # 未被引用的告警留给后面的轮次

    async def test_skip_acks_discarded(self) -> None:
        ack = AsyncMock()
        provider = _ScriptedProvider(SKIP_SCRIPT)
        kernel, _ = self._build(
            provider, self._gateway(contents=[CONTENT]), ack_fn=ack,
        )
        await kernel.run_tick(SESSION)
        ack.assert_called_once_with("feed:c1", 720)

    async def test_delivery_dedupe_acks_post_guard(self) -> None:
        self.cfg = _cfg(agent_tick_delivery_cooldown_hours=0)
        ack, alert_ack = AsyncMock(), AsyncMock()
        kernel, _ = self._build(
            _ScriptedProvider(REPLY_SCRIPT + REPLY_SCRIPT),
            self._gateway(alerts=[ALERT], contents=[CONTENT]),
            ack_fn=ack, alert_ack_fn=alert_ack,
        )
        await kernel.run_tick(SESSION)   # 首轮：发送成功
        await kernel.run_tick(SESSION)   # 次轮：投递指纹查重拦下

        # 首轮：被引用的内容 168h
        self.assertIn(call("feed:c1", 168), ack.call_args_list)
        # 次轮：被引用的内容降到 24h；全部告警走告警通道
        self.assertIn(call("feed:c1", 24), ack.call_args_list)
        alert_ack.assert_called_once_with("alarm:a1")

    async def test_send_failure_acks_discarded(self) -> None:
        ack = AsyncMock()
        script = [
            {"id": "1", "name": "mark_not_interesting",
             "input": {"item_ids": ["feed:c1"]}},
            {"id": "2", "name": "message_push", "input": {"message": "推送"}},
            {"id": "3", "name": "finish_turn", "input": {"decision": "reply"}},
        ]
        kernel, _ = self._build(
            _ScriptedProvider(script), self._gateway(contents=[CONTENT]),
            send_fn=self._failing_send, ack_fn=ack,
        )
        await kernel.run_tick(SESSION)
        ack.assert_called_once_with("feed:c1", 720)

    async def _failing_send(self, message: str) -> bool:
        return False


class LocalSourcesPathTest(_EngineCase):
    """本地三路数据源路径：条目没有显式 id 也能走完整链路。"""

    async def test_local_items_get_stable_ids_and_are_acked(self) -> None:
        from initiative.data_sources import DataSourceManager
        from initiative.proactive_source import ProactiveSourceModule

        ds = DataSourceManager()
        ds.content_source._score_threshold = 0.0
        ds.content_source.add_content("NAVI 夺冠")
        content_id = "content:" + ProactiveSourceModule._item_id(
            {"source": "content", "content": "NAVI 夺冠"}
        )

        ack = AsyncMock()
        provider = _ScriptedProvider([
            {"id": "1", "name": "mark_interesting",
             "input": {"item_ids": [content_id]}},
            {"id": "2", "name": "message_push",
             "input": {"message": "NAVI 夺冠了", "evidence": [content_id]}},
            {"id": "3", "name": "finish_turn", "input": {"decision": "reply"}},
        ])
        kernel, _ = self._build(
            provider, gateway=None, data_sources=ds, ack_fn=ack,
        )
        score = await kernel.run_tick(SESSION)

        self.assertEqual(score, 0.0)
        self.assertEqual(self.sent, ["NAVI 夺冠了"])
        ack.assert_called_once_with(content_id, 168)
        # 模型看到的第一轮消息里带着这条候选
        self.assertIn("NAVI 夺冠", str(provider.calls[0][1]["content"]))

    async def test_local_items_ids_stable_across_ticks(self) -> None:
        from initiative.data_sources import DataSourceManager
        from initiative.proactive_source import ProactiveSource, ProactiveSourceModule

        async def fetch_id() -> str:
            ds = DataSourceManager()
            ds.content_source._score_threshold = 0.0
            ds.content_source.add_content("同一条内容")
            module = ProactiveSourceModule(ProactiveSource(ds))
            frame = await module.run(new_frame("s", {}))
            return frame.slots["proactive:content_meta"][0]["id"]

        first, second = await fetch_id(), await fetch_id()
        self.assertEqual(first, second)
        self.assertTrue(first.startswith("content:"))

if __name__ == "__main__":
    unittest.main()
