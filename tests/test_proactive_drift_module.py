"""drift 阶段模块测试：无数据快速收尾 / 冷却 / 进入 drift。"""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from initiative.proactive_audit import TickAudit
from initiative.proactive_drift_module import ProactiveDriftModule
from initiative.proactive_frame import new_frame
from initiative.proactive_state import ProactiveStateStore

NOW = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)


def _cfg(**overrides):
    base = {"drift_enabled": True, "drift_min_interval_hours": 3}
    base.update(overrides)
    return SimpleNamespace(**base)


class _Runner:
    def __init__(self, entered: bool = False):
        self.entered = entered
        self.calls = 0

    async def run(self, ctx) -> bool:
        self.calls += 1
        return self.entered


class DriftModuleCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.store = ProactiveStateStore(Path(self._tmp.name) / "st.db")
        self.actions: list = []

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def _frame(self, **slots):
        frame = new_frame("tg:1", slots, now=NOW)
        return frame

    def _module(self, runner=None, cfg=None, store="default", **kw):
        return ProactiveDriftModule(
            cfg=cfg or _cfg(),
            state_store=self.store if store == "default" else store,
            drift_runner=runner,
            audit=TickAudit(self.store if store == "default" else None),
            on_drift_entered_fn=lambda now: self.actions.append(now),
            **kw,
        )

    def _runs(self):
        return self.store.recent_tick_runs("tg:1")


class PassThroughTest(DriftModuleCase):
    async def test_data_present_passes_through(self) -> None:
        frame = self._frame(**{"proactive:alerts": [{"id": "alarm:a1"}]})
        result = await self._module(_Runner(True)).run(frame)
        self.assertFalse(result.halted)
        self.assertNotIn("terminal_action", result.slots)

    async def test_content_present_passes_through(self) -> None:
        frame = self._frame(**{"proactive:content_meta": [{"id": "feed:c1"}]})
        result = await self._module(_Runner(True)).run(frame)
        self.assertFalse(result.halted)

    async def test_fallback_open_passes_through_without_data(self) -> None:
        frame = self._frame(context_as_fallback_open=True)
        result = await self._module(_Runner(True)).run(frame)
        self.assertFalse(result.halted)
        self.assertTrue(result.slots["tick_ctx"].context_as_fallback_open)


class SilentSkipTest(DriftModuleCase):
    async def test_no_data_skips_silently_without_runner(self) -> None:
        frame = self._frame()
        result = await self._module().run(frame)
        self.assertTrue(result.halted)
        self.assertEqual(result.slots["terminal_action"], "skip")
        self.assertEqual(result.slots["skip_reason"], "no_content")
        self.assertIsNone(result.output)   # 分数保持 None
        runs = self._runs()
        self.assertEqual(runs[0]["terminal_action"], "skip")
        self.assertEqual(runs[0]["skip_reason"], "no_content")
        self.assertFalse(runs[0]["drift_entered"])

    async def test_runner_disabled_by_config(self) -> None:
        runner = _Runner(True)
        frame = self._frame()
        result = await self._module(runner, cfg=_cfg(drift_enabled=False)).run(frame)
        self.assertEqual(runner.calls, 0)
        self.assertEqual(result.slots["skip_reason"], "no_content")

    async def test_runner_not_entered(self) -> None:
        runner = _Runner(False)
        frame = self._frame()
        result = await self._module(runner).run(frame)
        self.assertEqual(runner.calls, 1)
        self.assertTrue(result.halted)
        self.assertEqual(result.slots["terminal_action"], "skip")
        self.assertIsNone(self.store.get_last_drift_at("tg:1"))
        self.assertEqual(self.actions, [])
        self.assertIsNone(result.output)


class DriftEnteredTest(DriftModuleCase):
    async def test_entered_marks_state_and_score(self) -> None:
        runner = _Runner(True)
        frame = self._frame()
        result = await self._module(runner).run(frame)

        self.assertTrue(result.halted)
        self.assertEqual(result.output.base_score, 0.0)
        self.assertEqual(self.store.get_last_drift_at("tg:1"), NOW)
        self.assertEqual(self.actions, [NOW])   # 频控记账
        runs = self._runs()
        self.assertTrue(runs[0]["drift_entered"])
        self.assertEqual(runs[0]["delivery_status"], "")

    async def test_second_tick_blocked_by_cooldown(self) -> None:
        runner = _Runner(True)
        module = self._module(runner)
        await module.run(self._frame())
        # 1 小时后再来一轮：冷却 3 小时 → 不进入
        later = NOW + timedelta(hours=1)
        result = await module.run(new_frame("tg:1", {}, now=later))
        self.assertEqual(runner.calls, 1)
        self.assertEqual(result.slots["skip_reason"], "no_content")
        self.assertIsNone(result.output)
        self.assertEqual(self.actions, [NOW])   # 只记了一次账

    async def test_cooldown_expired_allows_again(self) -> None:
        runner = _Runner(True)
        module = self._module(runner)
        await module.run(self._frame())
        later = NOW + timedelta(hours=3, seconds=1)
        result = await module.run(new_frame("tg:1", {}, now=later))
        self.assertEqual(runner.calls, 2)
        self.assertEqual(result.output.base_score, 0.0)

    async def test_exactly_at_cooldown_boundary_allowed(self) -> None:
        runner = _Runner(True)
        module = self._module(runner)
        await module.run(self._frame())
        result = await module.run(new_frame("tg:1", {}, now=NOW + timedelta(hours=3)))
        self.assertEqual(runner.calls, 2)

    async def test_zero_min_interval_never_cools_down(self) -> None:
        runner = _Runner(True)
        module = self._module(runner, cfg=_cfg(drift_min_interval_hours=0))
        await module.run(self._frame())
        await module.run(new_frame("tg:1", {}, now=NOW + timedelta(seconds=1)))
        self.assertEqual(runner.calls, 2)

    async def test_cooldown_scoped_to_session(self) -> None:
        runner = _Runner(True)
        module = self._module(runner)
        await module.run(self._frame())
        result = await module.run(new_frame("tg:2", {}, now=NOW))
        self.assertEqual(runner.calls, 2)

    async def test_cooldown_lookup_failure_fails_open(self) -> None:
        class Broken:
            def get_last_drift_at(self, key):
                raise RuntimeError("db locked")

        runner = _Runner(True)
        result = await self._module(runner, store=Broken()).run(self._frame())
        self.assertEqual(runner.calls, 1)
        self.assertEqual(result.output.base_score, 0.0)

    async def test_record_action_failure_not_fatal(self) -> None:
        def boom(now):
            raise RuntimeError("配额写失败")

        module = ProactiveDriftModule(
            cfg=_cfg(), state_store=self.store, drift_runner=_Runner(True),
            on_drift_entered_fn=boom,
        )
        result = await module.run(self._frame())
        self.assertEqual(result.output.base_score, 0.0)

    async def test_without_state_store_still_runs_drift(self) -> None:
        runner = _Runner(True)
        result = await self._module(runner, store=None).run(self._frame())
        self.assertEqual(runner.calls, 1)
        self.assertEqual(result.output.base_score, 0.0)

    async def test_runner_exception_propagates(self) -> None:
        class Exploding:
            async def run(self, ctx):
                raise RuntimeError("drift 崩了")

        with self.assertRaises(RuntimeError):
            await self._module(Exploding()).run(self._frame())


if __name__ == "__main__":
    unittest.main()
