"""准入选通测试：上下文回退频控 + 准入模块 + tick 审计 + 管线短路。"""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock

from initiative.proactive_audit import TickAudit, collect_effects
from initiative.proactive_frame import new_frame
from initiative.proactive_gate import (
    SLOT_ADMISSION_BLOCKED,
    SLOT_ADMISSION_REASON,
    SLOT_CONTEXT_FALLBACK_OPEN,
    GateResult,
    ProactiveAdmissionModule,
    ProactiveGateChain,
)
from initiative.proactive_phases import ProactivePhaseRunner
from initiative.proactive_state import ProactiveStateStore
from initiative.proactive_tick_context import AgentTickContext

NOW = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)


def _cfg(**overrides):
    base = {
        "default_chat_id": "u1",
        "default_channel": "web",
        "agent_tick_delivery_cooldown_hours": 1,
        "agent_tick_context_prob": 1.0,
        "context_only_daily_max": 1,
        "context_only_min_interval_hours": 12,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def _store(
    *,
    last_context_only_at: datetime | None = None,
    context_only_in_window: int = 0,
):
    store = MagicMock()
    store.count_deliveries_in_window = MagicMock(return_value=0)
    store.get_last_context_only_at = MagicMock(return_value=last_context_only_at)
    store.count_context_only_in_window = MagicMock(
        return_value=context_only_in_window
    )
    return store


class GateFallbackRateLimitTest(unittest.TestCase):
    def _check(self, store, *, now=NOW, **cfg_overrides) -> GateResult:
        chain = ProactiveGateChain(
            cfg=_cfg(**cfg_overrides), session_key="s1", state_store=store
        )
        return chain.check(AgentTickContext(now_utc=now))

    def test_no_history_under_max_open(self) -> None:
        result = self._check(_store())
        self.assertTrue(result.context_as_fallback_open)

    def test_within_min_interval_closed(self) -> None:
        store = _store(
            last_context_only_at=NOW - timedelta(hours=1),
        )
        self.assertFalse(self._check(store).context_as_fallback_open)

    def test_exactly_at_min_interval_open(self) -> None:
        store = _store(last_context_only_at=NOW - timedelta(hours=12))
        self.assertTrue(self._check(store).context_as_fallback_open)

    def test_after_min_interval_open(self) -> None:
        store = _store(last_context_only_at=NOW - timedelta(hours=13))
        self.assertTrue(self._check(store).context_as_fallback_open)

    def test_daily_max_reached_closed(self) -> None:
        store = _store(
            last_context_only_at=NOW - timedelta(hours=20),
            context_only_in_window=1,
        )
        self.assertFalse(self._check(store).context_as_fallback_open)

    def test_daily_max_raised_allows_more(self) -> None:
        store = _store(
            last_context_only_at=NOW - timedelta(hours=20),
            context_only_in_window=1,
        )
        self.assertTrue(
            self._check(store, context_only_daily_max=2).context_as_fallback_open
        )

    def test_daily_max_zero_closed(self) -> None:
        self.assertFalse(
            self._check(_store(), context_only_daily_max=0).context_as_fallback_open
        )

    def test_store_failure_closed(self) -> None:
        store = _store()
        store.get_last_context_only_at = MagicMock(
            side_effect=RuntimeError("db down")
        )
        self.assertFalse(self._check(store).context_as_fallback_open)

    def test_probability_gate_before_rate_limit(self) -> None:
        """抽样未命中时不查频控。"""
        store = _store()
        chain = ProactiveGateChain(
            cfg=_cfg(agent_tick_context_prob=0.5),
            session_key="s1",
            state_store=store,
            rng=SimpleNamespace(random=lambda: 0.9),
        )
        result = chain.check(AgentTickContext(now_utc=NOW))
        self.assertFalse(result.context_as_fallback_open)
        store.get_last_context_only_at.assert_not_called()
        store.count_context_only_in_window.assert_not_called()


def _admission(
    *,
    blocked: bool = False,
    reason: str = "cooldown",
    fallback_open: bool = False,
    audit=None,
    rng=None,
):
    chain = MagicMock()
    chain.check = MagicMock(return_value=GateResult(
        blocked=blocked,
        reason=reason if blocked else "passed",
        base_score=None,
        context_as_fallback_open=fallback_open,
    ))
    module = ProactiveAdmissionModule(chain, audit=audit, rng=rng)
    return module, chain


class AdmissionModuleTest(unittest.IsolatedAsyncioTestCase):
    async def test_pass_shares_context_and_logs_start(self) -> None:
        audit = MagicMock()
        module, chain = _admission(audit=audit, fallback_open=True)
        frame = new_frame("web:u1", {}, now=NOW)
        result = await module.run(frame)

        self.assertFalse(result.halted)
        ctx = result.slots["tick_ctx"]
        self.assertIs(chain.check.call_args.args[0], ctx)
        self.assertEqual(ctx.session_key, "web:u1")
        self.assertEqual(ctx.now_utc, NOW)
        self.assertTrue(ctx.context_as_fallback_open)
        self.assertTrue(result.slots[SLOT_CONTEXT_FALLBACK_OPEN])
        self.assertFalse(result.slots[SLOT_ADMISSION_BLOCKED])
        self.assertEqual(result.slots[SLOT_ADMISSION_REASON], "passed")
        self.assertIsNone(result.output.base_score)
        audit.start.assert_called_once_with(ctx)
        audit.gate_exit.assert_not_called()

    async def test_blocked_halts_frame(self) -> None:
        audit = MagicMock()
        module, _ = _admission(blocked=True, reason="cooldown", audit=audit)
        frame = new_frame("web:u1", {}, now=NOW)
        result = await module.run(frame)

        self.assertTrue(result.halted)
        self.assertTrue(result.slots[SLOT_ADMISSION_BLOCKED])
        self.assertEqual(result.slots[SLOT_ADMISSION_REASON], "cooldown")
        audit.gate_exit.assert_called_once_with(
            result.slots["tick_ctx"], "cooldown"
        )
        audit.start.assert_not_called()

    async def test_plugin_probability_pass(self) -> None:
        module, _ = _admission(rng=SimpleNamespace(random=lambda: 0.1))
        frame = new_frame("web:u1", {"proactive:gate:pass_probability": 0.3})
        result = await module.run(frame)
        self.assertFalse(result.halted)

    async def test_plugin_probability_blocks_with_plugin_reason(self) -> None:
        module, _ = _admission(rng=SimpleNamespace(random=lambda: 0.9))
        frame = new_frame("web:u1", {
            "proactive:gate:pass_probability": 0.3,
            "proactive:gate:reason": "quiet_hours",
        })
        result = await module.run(frame)
        self.assertTrue(result.halted)
        self.assertEqual(result.slots[SLOT_ADMISSION_REASON], "quiet_hours")
        self.assertFalse(result.slots[SLOT_CONTEXT_FALLBACK_OPEN])

    async def test_plugin_probability_one_never_blocks(self) -> None:
        module, _ = _admission(rng=SimpleNamespace(random=lambda: 0.999))
        frame = new_frame("web:u1", {"proactive:gate:pass_probability": 1.0})
        self.assertFalse((await module.run(frame)).halted)

    async def test_plugin_probability_zero_always_blocks(self) -> None:
        module, _ = _admission(rng=SimpleNamespace(random=lambda: 0.0))
        frame = new_frame("web:u1", {
            "proactive:gate:pass_probability": 0.0,
        })
        result = await module.run(frame)
        self.assertTrue(result.halted)
        self.assertEqual(result.slots[SLOT_ADMISSION_REASON], "plugin_gate")

    async def test_no_plugin_probability_untouched(self) -> None:
        rng = SimpleNamespace(random=MagicMock(return_value=0.99))
        module, _ = _admission(rng=rng)
        frame = new_frame("web:u1", {})
        self.assertFalse((await module.run(frame)).halted)
        rng.random.assert_not_called()

    async def test_chain_block_skips_plugin_gate(self) -> None:
        rng = SimpleNamespace(random=MagicMock(return_value=0.99))
        module, _ = _admission(blocked=True, rng=rng)
        frame = new_frame("web:u1", {"proactive:gate:pass_probability": 1.0})
        result = await module.run(frame)
        self.assertEqual(result.slots[SLOT_ADMISSION_REASON], "cooldown")
        rng.random.assert_not_called()


class RunnerHaltTest(unittest.IsolatedAsyncioTestCase):
    async def test_halted_frame_skips_rest_of_pipeline(self) -> None:
        ran: list[str] = []

        class Source:
            slot = "source"
            phase = "proactive.source"

            async def run(self, frame):
                ran.append("source")
                return frame

        class Judge:
            slot = "judge"
            phase = "proactive.judge"

            async def run(self, frame):
                ran.append("judge")
                return frame

        class Schedule:
            slot = "schedule"
            phase = "proactive.schedule"

            async def run(self, frame):
                ran.append("schedule")
                return frame

        admission, _ = _admission(blocked=True)
        runner = ProactivePhaseRunner([Source(), Judge(), admission, Schedule()])
        result = await runner.run(new_frame("web:u1"))
        self.assertTrue(result.halted)
        self.assertEqual(ran, [])

    async def test_not_halted_runs_all(self) -> None:
        ran: list[str] = []

        class Probe:
            slot = "probe"
            phase = "proactive.schedule"

            async def run(self, frame):
                ran.append("schedule")
                return frame

        admission, _ = _admission()
        runner = ProactivePhaseRunner([admission, Probe()])
        result = await runner.run(new_frame("web:u1"))
        self.assertFalse(result.halted)
        self.assertEqual(ran, ["schedule"])

    def test_halt_helper(self) -> None:
        frame = new_frame("s")
        self.assertIs(frame.halt(), frame)
        self.assertTrue(frame.halted)


class TickAuditTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.store = ProactiveStateStore(Path(self._tmp.name) / "st.db")
        self.audit = TickAudit(self.store)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def _ctx(self) -> AgentTickContext:
        return AgentTickContext(session_key="s1", now_utc=NOW)

    def test_disabled_is_noop(self) -> None:
        audit = TickAudit(None)
        ctx = self._ctx()
        audit.start(ctx)
        audit.gate_exit(ctx, "cooldown")
        audit.step(
            ctx, phase="loop", tool_name="x", tool_call_id="c",
            tool_args={}, tool_result_text="r",
        )
        audit.finish(ctx, {})
        self.assertFalse(audit.enabled)

    def test_start_then_finish_writes_one_run(self) -> None:
        ctx = self._ctx()
        self.audit.start(ctx)
        ctx.terminal_action = "skip"
        ctx.skip_reason = "no_content"
        ctx.steps_taken = 2
        ctx.fetched_alerts = [{"id": "a"}]
        ctx.fetched_contents = [{"id": "c"}, {"id": "d"}]
        ctx.fetched_context = [{"k": 1}]
        ctx.discarded_item_ids = {"feed:c", "feed:d"}
        self.audit.finish(ctx, {
            "proactive:effect:emotion": {"tone": "positive"},
            "proactive:effect:daynight_gate": {"pass_probability": 0.15},
            "proactive:prompt:system_bottom:emotion": "段落",
            "other": {"not": "an effect"},
        }, delivery_status="skipped")

        runs = self.store.recent_tick_runs("s1")
        self.assertEqual(len(runs), 1)
        run = runs[0]
        self.assertEqual(run["tick_id"], ctx.tick_id)
        self.assertEqual(run["terminal_action"], "skip")
        self.assertEqual(run["skip_reason"], "no_content")
        self.assertEqual(run["steps_taken"], 2)
        self.assertEqual(run["alert_count"], 1)
        self.assertEqual(run["content_count"], 2)
        self.assertEqual(run["context_count"], 1)
        self.assertEqual(run["discarded_ids"], ["feed:c", "feed:d"])
        self.assertEqual(run["interesting_ids"], [])
        self.assertEqual(run["delivery_status"], "skipped")
        self.assertIsNone(run["gate_exit"])
        self.assertIsNotNone(run["finished_at"])
        # 插件效应按键名排序汇总
        self.assertEqual(
            [e for e in run["effects"]],
            [
                {"pass_probability": 0.15},
                {"tone": "positive"},
            ],
        )

    def test_gate_exit_record(self) -> None:
        ctx = self._ctx()
        self.audit.gate_exit(ctx, "cooldown")
        runs = self.store.recent_tick_runs("s1")
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["gate_exit"], "cooldown")
        self.assertIsNone(runs[0]["terminal_action"])
        self.assertTrue(self.audit.is_finished(ctx))

    def test_finish_only_once_per_tick(self) -> None:
        ctx = self._ctx()
        self.audit.start(ctx)
        self.audit.finish(ctx, {}, delivery_status="sent")
        ctx.terminal_action = "reply"
        self.audit.finish(ctx, {}, delivery_status="skipped")
        runs = self.store.recent_tick_runs("s1")
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["delivery_status"], "sent")
        self.assertIsNone(runs[0]["terminal_action"])

    def test_same_audit_serves_multiple_ticks(self) -> None:
        """引擎只建一个审计器：不同 tick 各自收尾，互不吞并。"""
        first, second = self._ctx(), self._ctx()
        self.audit.start(first)
        first.terminal_action = "reply"
        self.audit.finish(first, {}, delivery_status="sent")
        self.audit.start(second)
        second.terminal_action = "skip"
        second.skip_reason = "no_content"
        self.audit.finish(second, {}, delivery_status="skipped")
        runs = {r["tick_id"]: r for r in self.store.recent_tick_runs("s1")}
        self.assertEqual(len(runs), 2)
        self.assertEqual(runs[first.tick_id]["terminal_action"], "reply")
        self.assertEqual(runs[second.tick_id]["terminal_action"], "skip")
        self.assertEqual(runs[second.tick_id]["delivery_status"], "skipped")
        self.assertEqual(runs[second.tick_id]["skip_reason"], "no_content")

    def test_step_recorded_with_snapshots(self) -> None:
        ctx = self._ctx()
        ctx.steps_taken = 1
        ctx.interesting_item_ids = {"feed:c"}
        self.audit.step(
            ctx, phase="loop", tool_name="mark_interesting",
            tool_call_id="call_1",
            tool_args={"item_ids": ["feed:c"]}, tool_result_text='{"ok": true}',
        )
        steps = self.store.tick_steps(ctx.tick_id)
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0]["step_index"], 1)
        self.assertEqual(steps[0]["phase"], "loop")
        self.assertEqual(steps[0]["tool_name"], "mark_interesting")
        self.assertEqual(steps[0]["tool_args"], {"item_ids": ["feed:c"]})
        self.assertEqual(steps[0]["interesting_ids_after"], ["feed:c"])

    def test_store_failure_does_not_raise(self) -> None:
        store = MagicMock()
        store.record_tick_run_start = MagicMock(side_effect=RuntimeError("ro"))
        store.record_tick_run_finish = MagicMock(side_effect=RuntimeError("ro"))
        store.record_tick_step = MagicMock(side_effect=RuntimeError("ro"))
        audit = TickAudit(store)
        ctx = self._ctx()
        audit.start(ctx)
        audit.step(ctx, phase="p", tool_name="n", tool_call_id="i",
                   tool_args={}, tool_result_text="t")
        audit.finish(ctx, {})
        audit.gate_exit(ctx, "x")

    def test_collect_effects_filters_and_sorts(self) -> None:
        effects = collect_effects({
            "proactive:effect:b": {"b": 1},
            "proactive:effect:a": {"a": 2},
            "proactive:effect:c": "不是 dict",
            "decision": {"nope": 1},
        })
        self.assertEqual(effects, [{"a": 2}, {"b": 1}])


if __name__ == "__main__":
    unittest.main()
