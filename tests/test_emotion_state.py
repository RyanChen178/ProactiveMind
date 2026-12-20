"""VAD 情绪状态测试：持久化、衰减、反馈增量、tick effect。"""

from __future__ import annotations

import json
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from mind.emotion_state import (
    DECAY_TIME_CONSTANT_HOURS,
    THRESHOLD_MAX,
    THRESHOLD_MIN,
    EmotionState,
    apply_feedback,
    arousal_from_energy,
    classify_feedback_delta,
    compute_tick_effect,
    get_state,
    open_db,
)

NOW = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)


class _DbMixin:
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "emotion.db"
        self.conn = open_db(self.db_path)

    def tearDown(self) -> None:
        self.conn.close()
        self._tmp.cleanup()

    def _seed(self, *, hours_ago: float, valence: float = 0.8,
              dominance: float = 0.4, arousal: float = 0.0) -> None:
        """把状态与更新时间直接写成 hours_ago 之前。"""
        old = (NOW - timedelta(hours=hours_ago)).isoformat()
        self.conn.execute(
            "UPDATE emotion_state SET valence = ?, arousal = ?, dominance = ?, "
            "updated_at = ? WHERE id = 1",
            (valence, arousal, dominance, old),
        )
        self.conn.commit()


class OpenDbTest(_DbMixin, unittest.TestCase):
    def test_initial_state_is_neutral(self) -> None:
        state = get_state(self.conn)
        self.assertEqual((state.valence, state.arousal, state.dominance),
                         (0.0, 0.0, 0.0))

    def test_idempotent_open(self) -> None:
        self.conn.close()
        self.conn = open_db(self.db_path)
        self.assertEqual(get_state(self.conn).valence, 0.0)

    def test_old_db_without_metadata_column_migrated(self) -> None:
        """旧库的效应表没有 metadata 列：重新打开时自动补上。"""
        self.conn.close()
        import sqlite3

        legacy = sqlite3.connect(self.db_path)
        legacy.executescript(
            """
            DROP TABLE emotion_effects;
            CREATE TABLE emotion_effects (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                tick_id TEXT NOT NULL UNIQUE,
                session_key TEXT NOT NULL,
                valence REAL NOT NULL,
                arousal REAL NOT NULL,
                dominance REAL NOT NULL,
                base_threshold REAL NOT NULL,
                final_threshold REAL NOT NULL,
                threshold_delta REAL NOT NULL,
                tone_label TEXT NOT NULL,
                expected_effect TEXT NOT NULL,
                prompt_section TEXT NOT NULL
            );
            """
        )
        legacy.commit()
        legacy.close()

        self.conn = open_db(self.db_path)
        compute_tick_effect(
            self.conn, tick_id="t1", session_key="s1", base_threshold=0.6,
            now=NOW,
        )
        row = self.conn.execute(
            "SELECT metadata_json FROM emotion_effects WHERE tick_id = 't1'"
        ).fetchone()
        self.assertEqual(json.loads(row["metadata_json"])["tone_label"], "neutral")


class FeedbackDeltaTest(unittest.TestCase):
    def test_explicit_quote(self) -> None:
        self.assertEqual(
            classify_feedback_delta("explicit_quote"),
            (0.03, 0.08, "explicit_quote"),
        )

    def test_topic_follow_high(self) -> None:
        self.assertEqual(
            classify_feedback_delta("topic_follow", confidence="high"),
            (0.02, 0.05, "topic_follow_high"),
        )

    def test_topic_follow_gold(self) -> None:
        self.assertEqual(
            classify_feedback_delta("topic_follow", confidence="gold"),
            (0.02, 0.05, "topic_follow_high"),
        )

    def test_topic_follow_medium(self) -> None:
        self.assertEqual(
            classify_feedback_delta("topic_follow", confidence="medium"),
            (0.01, 0.03, "topic_follow_medium"),
        )
        # 缺省置信度按中等处理
        self.assertEqual(
            classify_feedback_delta("topic_follow")[2], "topic_follow_medium"
        )

    def test_no_topic_follow_only_touches_dominance(self) -> None:
        v, d, reason = classify_feedback_delta("no_topic_follow")
        self.assertEqual((v, d, reason), (0.0, -0.015, "no_topic_follow"))

    def test_unknown_falls_back_to_neutral(self) -> None:
        self.assertEqual(
            classify_feedback_delta("totally_unknown_type"),
            (0.0, 0.0, "neutral_feedback"),
        )


class ApplyFeedbackTest(_DbMixin, unittest.TestCase):
    def test_explicit_quote_increases_valence_and_dominance(self) -> None:
        after = apply_feedback(
            self.conn, source_event_id="evt-1", session_key="s1",
            feedback_type="explicit_quote", now=NOW,
        )
        self.assertAlmostEqual(after.valence, 0.03)
        self.assertAlmostEqual(after.dominance, 0.08)
        self.assertEqual(after, get_state(self.conn))

    def test_no_topic_follow_decreases_dominance(self) -> None:
        apply_feedback(
            self.conn, source_event_id="evt-1", session_key="s1",
            feedback_type="explicit_quote", now=NOW,
        )
        first = get_state(self.conn)
        apply_feedback(
            self.conn, source_event_id="evt-2", session_key="s1",
            feedback_type="no_topic_follow", now=NOW,
        )
        second = get_state(self.conn)
        self.assertAlmostEqual(first.dominance - second.dominance, 0.015)
        self.assertEqual(second.valence, first.valence)  # valence 不动

    def test_clamps_within_bounds(self) -> None:
        for i in range(50):
            apply_feedback(
                self.conn, source_event_id=f"evt-{i}", session_key="s1",
                feedback_type="explicit_quote", now=NOW,
            )
        state = get_state(self.conn)
        self.assertLessEqual(state.valence, 1.0)
        self.assertEqual(state.dominance, 1.0)  # 50 × 0.08 → 钳到上限

    def test_same_event_id_is_idempotent(self) -> None:
        """同一事件重复到达：状态不变（事件表唯一约束兜底）。"""
        apply_feedback(
            self.conn, source_event_id="evt-1", session_key="s1",
            feedback_type="explicit_quote", now=NOW,
        )
        first = get_state(self.conn)
        second = apply_feedback(
            self.conn, source_event_id="evt-1", session_key="s1",
            feedback_type="explicit_quote", now=NOW,
        )
        self.assertEqual(second, first)
        count = self.conn.execute(
            "SELECT COUNT(*) AS n FROM emotion_events WHERE source_event_id = ?",
            ("evt-1",),
        ).fetchone()["n"]
        self.assertEqual(count, 1)

    def test_event_audit_recorded_with_before_after(self) -> None:
        self._seed(hours_ago=0, valence=0.5, dominance=0.2)
        apply_feedback(
            self.conn, source_event_id="evt-1", session_key="sess-x",
            feedback_type="topic_follow", confidence="high",
            payload={"detail": "x"}, now=NOW,
        )
        row = self.conn.execute(
            "SELECT * FROM emotion_events WHERE source_event_id = ?", ("evt-1",)
        ).fetchone()
        self.assertEqual(row["source_plugin"], "proactive_feedback")
        self.assertEqual(row["source_type"], "topic_follow")
        self.assertEqual(row["session_key"], "sess-x")
        self.assertEqual(row["reason"], "topic_follow_high")
        self.assertAlmostEqual(row["valence_before"], 0.5)
        self.assertAlmostEqual(row["valence_delta"], 0.02)
        self.assertAlmostEqual(row["dominance_delta"], 0.05)
        self.assertAlmostEqual(row["valence_after"], 0.52)
        self.assertAlmostEqual(row["arousal_delta"], 0.0)
        self.assertIn('"detail"', row["payload_json"])


class DecayTest(_DbMixin, unittest.TestCase):
    def test_recent_state_barely_decays(self) -> None:
        self._seed(hours_ago=10 / 60)
        after = apply_feedback(
            self.conn, source_event_id="e1", session_key="s1",
            feedback_type="neutral", now=NOW,
        )
        self.assertAlmostEqual(after.valence, 0.8, delta=0.01)

    def test_one_time_constant_keeps_1_over_e(self) -> None:
        self._seed(hours_ago=DECAY_TIME_CONSTANT_HOURS)
        after = apply_feedback(
            self.conn, source_event_id="e1", session_key="s1",
            feedback_type="neutral", now=NOW,
        )
        self.assertAlmostEqual(after.valence, 0.8 / 2.718281828, places=4)

    def test_very_old_state_near_neutral(self) -> None:
        self._seed(hours_ago=DECAY_TIME_CONSTANT_HOURS * 6)
        after = apply_feedback(
            self.conn, source_event_id="e1", session_key="s1",
            feedback_type="neutral", now=NOW,
        )
        self.assertLess(abs(after.valence), 0.01)

    def test_feedback_applies_after_decay(self) -> None:
        """先衰减再加增量。"""
        self._seed(hours_ago=DECAY_TIME_CONSTANT_HOURS, valence=0.5)
        after = apply_feedback(
            self.conn, source_event_id="e1", session_key="s1",
            feedback_type="explicit_quote", now=NOW,
        )
        self.assertAlmostEqual(after.valence, 0.5 / 2.718281828 + 0.03, places=4)


class ArousalTest(unittest.TestCase):
    def test_from_energy(self) -> None:
        self.assertAlmostEqual(arousal_from_energy(0.0), 1.0)   # 久未互动
        self.assertAlmostEqual(arousal_from_energy(0.5), 0.0)
        self.assertAlmostEqual(arousal_from_energy(1.0), -1.0)  # 刚聊完
        self.assertAlmostEqual(arousal_from_energy(3.0), -1.0)  # 越界钳值
        self.assertAlmostEqual(arousal_from_energy(-1.0), 1.0)


class ComputeTickEffectTest(_DbMixin, unittest.TestCase):
    def test_neutral_state_keeps_threshold(self) -> None:
        effect = compute_tick_effect(
            self.conn, tick_id="t1", session_key="s1", base_threshold=0.6,
            now=NOW,
        )
        self.assertEqual(effect.tone_label, "neutral")
        self.assertEqual(effect.threshold_delta, 0.0)
        self.assertEqual(effect.final_threshold, 0.6)
        self.assertEqual(effect.expected_effect, "tone_only")

    def test_arousal_derived_from_energy_and_saved(self) -> None:
        effect = compute_tick_effect(
            self.conn, tick_id="t1", session_key="s1", base_threshold=0.6,
            energy=0.5, now=NOW,
        )
        self.assertAlmostEqual(effect.arousal, 0.0)
        effect = compute_tick_effect(
            self.conn, tick_id="t2", session_key="s1", base_threshold=0.6,
            energy=0.98, now=NOW,
        )
        self.assertAlmostEqual(effect.arousal, -0.96)
        self.assertAlmostEqual(get_state(self.conn).arousal, -0.96)

    def test_recently_active_user_gives_calm_tone(self) -> None:
        effect = compute_tick_effect(
            self.conn, tick_id="t1", session_key="s1", base_threshold=0.6,
            energy=1.0, now=NOW,
        )
        self.assertEqual(effect.tone_label, "calm")
        self.assertIn(effect.tone_instruction, effect.prompt_section)

    def test_high_dominance_lowers_threshold_in_steps(self) -> None:
        # dominance 0.64（8 次 explicit_quote）→ -0.04
        for i in range(8):
            apply_feedback(
                self.conn, source_event_id=f"e{i}", session_key="s1",
                feedback_type="explicit_quote", now=NOW,
            )
        effect = compute_tick_effect(
            self.conn, tick_id="t1", session_key="s1", base_threshold=0.6,
            now=NOW,
        )
        self.assertEqual(effect.threshold_delta, -0.04)
        self.assertAlmostEqual(effect.final_threshold, 0.56)
        self.assertEqual(effect.expected_effect, "lower_send_bar")

    def test_moderate_dominance_small_drop(self) -> None:
        # dominance 0.32（4 次）→ -0.02
        for i in range(4):
            apply_feedback(
                self.conn, source_event_id=f"e{i}", session_key="s1",
                feedback_type="explicit_quote", now=NOW,
            )
        effect = compute_tick_effect(
            self.conn, tick_id="t1", session_key="s1", base_threshold=0.6,
            now=NOW,
        )
        self.assertEqual(effect.threshold_delta, -0.02)

    def test_low_dominance_raises_threshold(self) -> None:
        # dominance -0.30（20 次 no_topic_follow）→ +0.04，语气 low_confidence
        for i in range(20):
            apply_feedback(
                self.conn, source_event_id=f"e{i}", session_key="s1",
                feedback_type="no_topic_follow", now=NOW,
            )
        effect = compute_tick_effect(
            self.conn, tick_id="t1", session_key="s1", base_threshold=0.6,
            energy=1.0, now=NOW,
        )
        self.assertAlmostEqual(effect.dominance, -0.30)
        self.assertEqual(effect.threshold_delta, 0.04)
        self.assertAlmostEqual(effect.final_threshold, 0.64)
        self.assertEqual(effect.expected_effect, "raise_send_bar")
        self.assertEqual(effect.tone_label, "low_confidence")

    def test_very_low_dominance_bigger_raise(self) -> None:
        for i in range(45):
            apply_feedback(
                self.conn, source_event_id=f"e{i}", session_key="s1",
                feedback_type="no_topic_follow", now=NOW,
            )
        effect = compute_tick_effect(
            self.conn, tick_id="t1", session_key="s1", base_threshold=0.6,
            now=NOW,
        )
        self.assertAlmostEqual(effect.dominance, -0.675)
        self.assertEqual(effect.threshold_delta, 0.08)

    def test_bright_confident_tone(self) -> None:
        for i in range(8):
            apply_feedback(
                self.conn, source_event_id=f"e{i}", session_key="s1",
                feedback_type="explicit_quote", now=NOW,
            )
        effect = compute_tick_effect(
            self.conn, tick_id="t1", session_key="s1", base_threshold=0.6,
            energy=0.0, now=NOW,   # arousal = 1.0
        )
        self.assertEqual(effect.tone_label, "bright_confident")

    def test_careful_tentative_tone(self) -> None:
        """valence 为负需要先有负反馈路径：这里直接写入状态验证分档。"""
        self._seed(hours_ago=0, valence=-0.3, dominance=0.3)
        effect = compute_tick_effect(
            self.conn, tick_id="t1", session_key="s1", base_threshold=0.6,
            energy=0.0, now=NOW,
        )
        self.assertEqual(effect.tone_label, "careful_tentative")

    def test_final_threshold_clamped(self) -> None:
        effect = compute_tick_effect(
            self.conn, tick_id="t1", session_key="s1", base_threshold=1.0,
            now=NOW,
        )
        self.assertEqual(effect.final_threshold, THRESHOLD_MAX)
        self.assertEqual(effect.base_threshold, 1.0)
        effect = compute_tick_effect(
            self.conn, tick_id="t2", session_key="s1", base_threshold=0.0,
            now=NOW,
        )
        self.assertEqual(effect.final_threshold, THRESHOLD_MIN)

    def test_effect_recorded_with_metadata_and_upsert(self) -> None:
        compute_tick_effect(
            self.conn, tick_id="t-u", session_key="s1", base_threshold=0.5,
            now=NOW,
        )
        compute_tick_effect(
            self.conn, tick_id="t-u", session_key="s1", base_threshold=0.7,
            now=NOW,
        )
        rows = self.conn.execute(
            "SELECT * FROM emotion_effects WHERE tick_id = 't-u'"
        ).fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["base_threshold"], 0.7)
        metadata = json.loads(rows[0]["metadata_json"])
        self.assertEqual(metadata["tone_label"], "neutral")
        self.assertEqual(metadata["expected_effect"], "tone_only")

    def test_prompt_section_shape_and_effect_dict(self) -> None:
        effect = compute_tick_effect(
            self.conn, tick_id="t1", session_key="s1", base_threshold=0.6,
            now=NOW,
        )
        self.assertIn("valence=0.00", effect.prompt_section)
        self.assertIn("arousal=1.00", effect.prompt_section)
        self.assertIn("语气约束", effect.prompt_section)
        self.assertIn("base_threshold=0.60", effect.prompt_section)
        self.assertIn("effective_threshold=0.60", effect.prompt_section)
        as_dict = effect.as_effect_dict()
        self.assertEqual(as_dict["provider_name"], "emotion")
        self.assertEqual(as_dict["threshold_delta"], 0.0)
        self.assertEqual(as_dict["prompt_section"], effect.prompt_section)
        self.assertEqual(as_dict["metadata"]["base_threshold"], 0.6)


class EmotionStateDataclassTest(unittest.TestCase):
    def test_as_dict_round_trip(self) -> None:
        state = EmotionState(0.5, -0.2, 0.1, "2026-01-01T00:00:00+00:00")
        d = state.as_dict()
        self.assertEqual(d["valence"], 0.5)
        self.assertEqual(d["updated_at"], "2026-01-01T00:00:00+00:00")


if __name__ == "__main__":
    unittest.main()
