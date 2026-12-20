"""反馈统计模块测试：prompt 阶段快照。"""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from initiative.proactive_feedback_module import (
    SLOT_FEEDBACK_STATS,
    FeedbackStatsModule,
    _busiest_session,
)
from initiative.proactive_frame import new_frame
from mind.feedback_db import FeedbackEvent, insert_feedback, open_db


class _TmpDb:
    def __init__(self) -> None:
        self._tmp = TemporaryDirectory()
        self.path = Path(self._tmp.name) / "feedback" / "feedback.db"

    def cleanup(self) -> None:
        self._tmp.cleanup()


def _event(session, user_id, feedback_type, confidence):
    return FeedbackEvent(
        session_key=session, user_message_id=user_id,
        assistant_message_id=f"a-{user_id}", proactive_message_id="p1",
        feedback_type=feedback_type, confidence=confidence,
        pa_score=0.9, pua_score=0.9, lag_seconds=5, candidate_count=1,
        matched_by="recent_pua", reason="r",
    )


class BusiestSessionTest(unittest.TestCase):
    def test_picks_largest(self) -> None:
        self.assertEqual(_busiest_session({"a": 1, "b": 3, "c": 2}), "b")

    def test_empty(self) -> None:
        self.assertEqual(_busiest_session({}), "")


class FeedbackStatsModuleTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.db = _TmpDb()
        conn = open_db(self.db.path)
        try:
            insert_feedback(conn, _event("s1", "u1", "explicit_quote", "gold"))
            insert_feedback(conn, _event("s1", "u2", "topic_follow", "high"))
            insert_feedback(conn, _event("s2", "u3", "no_topic_follow", "low"))
        finally:
            conn.close()

    def tearDown(self) -> None:
        self.db.cleanup()

    def _mod(self) -> FeedbackStatsModule:
        return FeedbackStatsModule(self.db.path)

    async def test_writes_stats_slot(self) -> None:
        frame = await self._mod().run(new_frame("web:u1"))
        stats = frame.slots[SLOT_FEEDBACK_STATS]
        self.assertEqual(stats["total_events"], 3)
        self.assertEqual(stats["by_type"]["explicit_quote"], 1)
        self.assertAlmostEqual(stats["engagement_rate"], 2 / 3, places=4)
        self.assertAlmostEqual(stats["deflection_rate"], 1 / 3, places=4)
        self.assertEqual(stats["session_count"], 2)
        # 主要会话（s1）的最近事件附带
        self.assertEqual(len(stats["latest_events"]), 2)
        self.assertTrue(
            all(e["session_key"] == "s1" for e in stats["latest_events"])
        )

    async def test_unscored_counts_in_total_not_engaged(self) -> None:
        conn = open_db(self.db.path)
        try:
            insert_feedback(conn, _event("s2", "u9", "unscored", "low"))
        finally:
            conn.close()
        stats = self._mod().collect()
        self.assertEqual(stats["total_events"], 4)
        self.assertEqual(stats["by_type"]["unscored"], 1)
        self.assertAlmostEqual(stats["engagement_rate"], 0.5, places=4)

    async def test_empty_db_writes_zero_stats(self) -> None:
        empty = _TmpDb()
        try:
            frame = await FeedbackStatsModule(empty.path).run(new_frame("s"))
            stats = frame.slots[SLOT_FEEDBACK_STATS]
            self.assertEqual(stats["total_events"], 0)
            self.assertEqual(stats["engagement_rate"], 0.0)
            self.assertEqual(stats["latest_events"], [])
        finally:
            empty.cleanup()

    async def test_db_failure_skips_silently(self) -> None:
        mod = FeedbackStatsModule(Path("Z::\\bad\x00path"))
        frame = await mod.run(new_frame("s"))
        self.assertNotIn(SLOT_FEEDBACK_STATS, frame.slots)

    async def test_declares_slot_and_phase(self) -> None:
        mod = self._mod()
        self.assertEqual(mod.slot, "proactive.prompt.feedback_stats")
        self.assertEqual(mod.phase, "proactive.prompt")

    async def test_composes_with_runner(self) -> None:
        from initiative.proactive_phases import ProactivePhaseRunner

        runner = ProactivePhaseRunner([self._mod()])
        frame = await runner.run(new_frame("web:u1"))
        self.assertIn(SLOT_FEEDBACK_STATS, frame.slots)


if __name__ == "__main__":
    unittest.main()
