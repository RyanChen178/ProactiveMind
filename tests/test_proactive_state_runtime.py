"""状态库运行期方法测试：窗口统计 / 回退频控 / drift 时间 / tick 审计流水。"""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from initiative.proactive_state import ProactiveStateStore

NOW = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)


class _StoreCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.store = ProactiveStateStore(Path(self._tmp.name) / "st.db")

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()


class DeliveryWindowTest(_StoreCase):
    def test_mark_delivery_then_count_in_window(self) -> None:
        self.store.mark_delivery("s1", "key-a", NOW - timedelta(minutes=30))
        self.store.mark_delivery("s1", "key-b", NOW - timedelta(hours=3))
        self.assertEqual(self.store.count_deliveries_in_window("s1", 1, NOW), 1)
        self.assertEqual(self.store.count_deliveries_in_window("s1", 4, NOW), 2)
        self.assertEqual(self.store.count_deliveries_in_window("s2", 4, NOW), 0)

    def test_mark_delivery_refreshes_timestamp(self) -> None:
        self.store.mark_delivery("s1", "key-a", NOW - timedelta(hours=5))
        self.store.mark_delivery("s1", "key-a", NOW - timedelta(minutes=10))
        self.assertEqual(self.store.count_deliveries_in_window("s1", 1, NOW), 1)

    def test_mark_delivery_feeds_fingerprint_lookup(self) -> None:
        self.store.mark_delivery("s1", "abc123", NOW)
        self.assertTrue(self.store.has_recent_delivery("s1", "abc123", 24))
        self.assertFalse(self.store.has_recent_delivery("s2", "abc123", 24))

    def test_legacy_records_counted_too(self) -> None:
        from initiative.proactive_state import DeliveryRecord

        self.store.record_delivery(DeliveryRecord(
            session_key="s1", message_id="m1", pushed_at=NOW,
        ))
        self.store.mark_delivery("s1", "k", NOW)
        self.assertEqual(self.store.count_deliveries_in_window("s1", 1, NOW), 2)

    def test_non_utc_now_normalized(self) -> None:
        local = NOW.astimezone(timezone(timedelta(hours=8)))
        self.store.mark_delivery("s1", "k", local)
        self.store.mark_context_only_send("s1", local)
        self.assertEqual(self.store.count_deliveries_in_window("s1", 1, NOW), 1)
        last = self.store.get_last_context_only_at("s1")
        self.assertEqual(last.astimezone(timezone.utc), NOW)


class ContextOnlySendsTest(_StoreCase):
    def test_mark_count_and_last(self) -> None:
        self.assertIsNone(self.store.get_last_context_only_at("s1"))
        self.store.mark_context_only_send("s1", NOW - timedelta(hours=30))
        self.store.mark_context_only_send("s1", NOW - timedelta(hours=2))
        self.store.mark_context_only_send("s2", NOW)
        self.assertEqual(
            self.store.count_context_only_in_window("s1", 24, NOW), 1
        )
        self.assertEqual(
            self.store.count_context_only_in_window("s1", 48, NOW), 2
        )
        self.assertEqual(
            self.store.get_last_context_only_at("s1").astimezone(timezone.utc),
            NOW - timedelta(hours=2),
        )
        self.assertEqual(self.store.count_context_only_in_window("s3", 24, NOW), 0)

    def test_independent_of_kind_based_table(self) -> None:
        """与按 kind 记最后一次的旧表互不影响。"""
        self.store.record_context_only("s1", "morning", NOW)
        self.assertEqual(self.store.count_context_only_in_window("s1", 24, NOW), 0)
        self.assertIsNone(self.store.get_last_context_only_at("s1"))


class DriftStateTest(_StoreCase):
    def test_mark_and_get(self) -> None:
        self.assertIsNone(self.store.get_last_drift_at("s1"))
        self.store.mark_drift_run("s1", NOW)
        got = self.store.get_last_drift_at("s1")
        self.assertEqual(got.astimezone(timezone.utc), NOW)
        # 再次进入覆盖时间
        self.store.mark_drift_run("s1", NOW + timedelta(hours=2))
        self.assertEqual(
            self.store.get_last_drift_at("s1").astimezone(timezone.utc),
            NOW + timedelta(hours=2),
        )
        self.assertIsNone(self.store.get_last_drift_at("s2"))


class TickRunsTest(_StoreCase):
    def _finish(self, tick_id: str, **overrides) -> None:
        params = dict(
            tick_id=tick_id, session_key="s1",
            started_at=NOW.isoformat(),
            finished_at=(NOW + timedelta(seconds=3)).isoformat(),
            terminal_action="reply", skip_reason="", steps_taken=4,
            alert_count=1, content_count=2, context_count=0,
            interesting_ids=["feed:a"], discarded_ids=["feed:b"],
            cited_ids=["feed:a"], drift_entered=False,
            final_message="你好", delivery_status="sent",
            effects=[{"provider_name": "emotion", "tone_label": "positive"}],
        )
        params.update(overrides)
        self.store.record_tick_run_finish(**params)

    def test_start_then_finish_is_single_row(self) -> None:
        self.store.record_tick_run_start(
            tick_id="t1", session_key="s1", started_at=NOW.isoformat()
        )
        self._finish("t1")
        runs = self.store.recent_tick_runs("s1")
        self.assertEqual(len(runs), 1)
        run = runs[0]
        self.assertEqual(run["tick_id"], "t1")
        self.assertEqual(run["terminal_action"], "reply")
        self.assertEqual(run["steps_taken"], 4)
        self.assertEqual(run["alert_count"], 1)
        self.assertEqual(run["interesting_ids"], ["feed:a"])
        self.assertEqual(run["discarded_ids"], ["feed:b"])
        self.assertEqual(run["cited_ids"], ["feed:a"])
        self.assertFalse(run["drift_entered"])
        self.assertEqual(run["final_message"], "你好")
        self.assertEqual(run["delivery_status"], "sent")
        self.assertEqual(
            run["effects"],
            [{"provider_name": "emotion", "tone_label": "positive"}],
        )

    def test_gate_exit_row(self) -> None:
        self.store.record_tick_run_start(
            tick_id="t2", session_key="s1", started_at=NOW.isoformat(),
            gate_exit="cooldown",
        )
        self.store.record_tick_run_finish(
            tick_id="t2", session_key="s1", started_at=NOW.isoformat(),
            finished_at=NOW.isoformat(), gate_exit="cooldown",
        )
        runs = self.store.recent_tick_runs("s1")
        self.assertEqual(runs[0]["gate_exit"], "cooldown")
        self.assertIsNone(runs[0]["terminal_action"])
        self.assertEqual(runs[0]["interesting_ids"], [])
        self.assertEqual(runs[0]["effects"], [])

    def test_finish_without_start_ok(self) -> None:
        self._finish("t3")
        self.assertEqual(len(self.store.recent_tick_runs("s1")), 1)

    def test_refinish_overwrites_same_tick(self) -> None:
        self._finish("t4", terminal_action="skip", skip_reason="no_content")
        self._finish("t4", terminal_action="reply")
        runs = self.store.recent_tick_runs("s1")
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["terminal_action"], "reply")

    def test_recent_orders_newest_first_and_filters_session(self) -> None:
        for index in range(3):
            started = NOW + timedelta(minutes=index)
            self.store.record_tick_run_finish(
                tick_id=f"t{index}", session_key="s1",
                started_at=started.isoformat(),
                finished_at=started.isoformat(),
            )
        self.store.record_tick_run_finish(
            tick_id="other", session_key="s2",
            started_at=NOW.isoformat(), finished_at=NOW.isoformat(),
        )
        runs = self.store.recent_tick_runs("s1", limit=2)
        self.assertEqual([r["tick_id"] for r in runs], ["t2", "t1"])

    def test_steps_in_order_with_decoded_fields(self) -> None:
        for index, name in enumerate(("b_tool", "a_tool"), start=1):
            self.store.record_tick_step(
                tick_id="t9", step_index=index, phase="loop",
                tool_name=name, tool_call_id=f"c{index}",
                tool_args={"item_ids": ["feed:x"]},
                tool_result_text='{"ok": true}',
                terminal_action_after=None,
                interesting_ids_after=["feed:x"],
            )
        steps = self.store.tick_steps("t9")
        self.assertEqual([s["tool_name"] for s in steps], ["b_tool", "a_tool"])
        self.assertEqual(steps[0]["tool_args"], {"item_ids": ["feed:x"]})
        self.assertEqual(steps[0]["interesting_ids_after"], ["feed:x"])
        self.assertEqual(steps[0]["cited_ids_after"], [])
        self.assertEqual(self.store.tick_steps("nope"), [])


if __name__ == "__main__":
    unittest.main()
