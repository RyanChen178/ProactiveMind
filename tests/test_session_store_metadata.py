"""会话库测试：消息元数据列、主动推送标记、反馈归因查询。"""

from __future__ import annotations

import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from mind.feedback_scorer import is_proactive
from mind.session_store import SessionStore


class _StoreCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.path = Path(self._tmp.name) / "sessions.db"
        self.store = SessionStore(self.path)
        self.sid = self.store.create_active_session()

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()


class ExtraColumnTest(_StoreCase):
    def test_append_returns_row_id(self) -> None:
        first = self.store.append_message(self.sid, {"role": "user", "content": "a"})
        second = self.store.append_message(self.sid, {"role": "user", "content": "b"})
        self.assertEqual(second, first + 1)

    def test_extra_dict_persisted_as_json(self) -> None:
        self.store.append_message(self.sid, {
            "role": "assistant", "content": "推送",
            "extra": {"proactive": True, "evidence_item_ids": ["feed:c1"]},
        })
        row = self.store._connection.execute(
            "SELECT extra FROM messages WHERE session_id = ?", (self.sid,)
        ).fetchone()
        self.assertTrue(is_proactive(row["extra"]))
        self.assertIn("feed:c1", row["extra"])

    def test_extra_string_passthrough(self) -> None:
        self.store.append_message(self.sid, {
            "role": "assistant", "content": "x", "extra": '{"proactive": false}',
        })
        row = self.store._connection.execute(
            "SELECT extra FROM messages WHERE session_id = ?", (self.sid,)
        ).fetchone()
        self.assertEqual(row["extra"], '{"proactive": false}')

    def test_no_extra_stays_null(self) -> None:
        self.store.append_message(self.sid, {"role": "user", "content": "x"})
        row = self.store._connection.execute(
            "SELECT extra FROM messages WHERE session_id = ?", (self.sid,)
        ).fetchone()
        self.assertIsNone(row["extra"])

    def test_load_messages_stays_openai_clean(self) -> None:
        """load_messages 不带元数据字段，可直接用于模型请求。"""
        self.store.append_proactive_message(self.sid, "推送", evidence_item_ids=["a:1"])
        self.store.append_message(self.sid, {"role": "user", "content": "回复"})
        messages = self.store.load_messages(self.sid)
        self.assertEqual(
            messages,
            [
                {"role": "assistant", "content": "推送"},
                {"role": "user", "content": "回复"},
            ],
        )

    def test_legacy_db_without_extra_column_is_migrated(self) -> None:
        self.store.close()
        Path(self.path).unlink()
        legacy = sqlite3.connect(self.path)
        legacy.executescript(
            """
            CREATE TABLE sessions (id TEXT PRIMARY KEY, created_at TEXT NOT NULL);
            CREATE TABLE session_state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY,
                session_id TEXT NOT NULL REFERENCES sessions(id),
                sequence INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                tool_call_id TEXT,
                tool_calls_json TEXT,
                created_at TEXT NOT NULL,
                UNIQUE(session_id, sequence)
            );
            """
        )
        legacy.execute(
            "INSERT INTO sessions(id, created_at) VALUES('old', '2026-01-01T00:00:00+00:00')"
        )
        legacy.execute(
            "INSERT INTO messages(session_id, sequence, role, content, created_at) "
            "VALUES('old', 1, 'user', '旧消息', '2026-01-01T00:00:00+00:00')"
        )
        legacy.commit()
        legacy.close()

        self.store = SessionStore(self.path)
        self.store.append_proactive_message("old", "新推送")
        rows = self.store.recent_proactive_messages("old", before_sequence=99, limit=8)
        self.assertEqual([row.content for row in rows], ["新推送"])
        # 旧消息的 extra 为空 → 不算主动推送
        self.assertEqual(len(self.store.load_messages("old")), 2)


class ProactiveMessageTest(_StoreCase):
    def test_append_proactive_marks_message(self) -> None:
        message_id = self.store.append_proactive_message(
            self.sid, "今晚有流星雨", evidence_item_ids=["feed:c1", "feed:c2"],
        )
        rows = self.store.recent_proactive_messages(
            self.sid, before_sequence=100, limit=8
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].message_id, str(message_id))
        self.assertEqual(rows[0].role, "assistant")
        self.assertEqual(rows[0].content, "今晚有流星雨")
        self.assertTrue(is_proactive(rows[0].extra))
        self.assertIn("feed:c2", rows[0].extra)

    def test_plain_assistant_not_proactive(self) -> None:
        self.store.append_message(self.sid, {"role": "assistant", "content": "普通回复"})
        self.assertEqual(
            self.store.recent_proactive_messages(self.sid, before_sequence=99, limit=8),
            [],
        )

    def test_newest_first_and_limit(self) -> None:
        for index in range(5):
            self.store.append_proactive_message(self.sid, f"推送{index}")
        rows = self.store.recent_proactive_messages(self.sid, before_sequence=99, limit=3)
        self.assertEqual(
            [row.content for row in rows], ["推送4", "推送3", "推送2"]
        )

    def test_before_sequence_excludes_later_pushes(self) -> None:
        self.store.append_proactive_message(self.sid, "旧推送")
        self.store.append_message(self.sid, {"role": "user", "content": "回复"})
        self.store.append_proactive_message(self.sid, "新推送")
        user_position = self.store._connection.execute(
            "SELECT sequence FROM messages WHERE content = '回复'"
        ).fetchone()["sequence"]
        rows = self.store.recent_proactive_messages(
            self.sid, before_sequence=user_position, limit=8
        )
        self.assertEqual([row.content for row in rows], ["旧推送"])

    def test_scoped_to_session(self) -> None:
        self.store.append_proactive_message(self.sid, "推送")
        other = self.store.create_active_session()
        self.assertEqual(
            self.store.recent_proactive_messages(other, before_sequence=99, limit=8),
            [],
        )

    def test_evidence_omitted_when_empty(self) -> None:
        self.store.append_proactive_message(self.sid, "推送")
        row = self.store.recent_proactive_messages(self.sid, before_sequence=99, limit=8)[0]
        self.assertNotIn("evidence_item_ids", row.extra)

    def test_metadata_merged(self) -> None:
        self.store.append_proactive_message(
            self.sid, "推送", metadata={"source_mode": "content"},
        )
        row = self.store.recent_proactive_messages(self.sid, before_sequence=99, limit=8)[0]
        self.assertIn("content", row.extra)


class LatestTurnTest(_StoreCase):
    def test_finds_latest_matching_pair(self) -> None:
        self.store.append_message(self.sid, {"role": "user", "content": "在吗"})
        self.store.append_message(self.sid, {"role": "assistant", "content": "在"})
        turn = self.store.latest_turn_messages(
            self.sid, user_content="在吗", assistant_content="在",
        )
        user, assistant = turn
        self.assertEqual((user.role, user.content), ("user", "在吗"))
        self.assertEqual((assistant.role, assistant.content), ("assistant", "在"))
        self.assertGreater(assistant.position, user.position)
        self.assertTrue(user.message_id and assistant.message_id)

    def test_missing_side_returns_none(self) -> None:
        self.store.append_message(self.sid, {"role": "user", "content": "在吗"})
        self.assertIsNone(self.store.latest_turn_messages(
            self.sid, user_content="在吗", assistant_content="在",
        ))
        self.assertIsNone(self.store.latest_turn_messages(
            self.sid, user_content="不在", assistant_content="在",
        ))

    def test_prefers_latest_duplicate(self) -> None:
        for _ in range(2):
            self.store.append_message(self.sid, {"role": "user", "content": "好的"})
            self.store.append_message(self.sid, {"role": "assistant", "content": "嗯"})
        user, assistant = self.store.latest_turn_messages(
            self.sid, user_content="好的", assistant_content="嗯",
        )
        self.assertEqual(user.position, 3)
        self.assertEqual(assistant.position, 4)


class RecentMessageFlagsTest(_StoreCase):
    def test_flags_oldest_to_newest(self) -> None:
        self.store.append_message(self.sid, {"role": "user", "content": "u1"})
        self.store.append_proactive_message(self.sid, "p1")
        self.store.append_message(self.sid, {"role": "assistant", "content": "a1"})
        self.store.append_message(self.sid, {"role": "user", "content": "u2"})
        self.assertEqual(
            self.store.recent_message_flags(self.sid, 3),
            [
                {"role": "assistant", "content": "p1", "proactive": True},
                {"role": "assistant", "content": "a1", "proactive": False},
                {"role": "user", "content": "u2", "proactive": False},
            ],
        )


class IterTurnsTest(_StoreCase):
    def test_pairs_user_with_first_assistant_having_text(self) -> None:
        self.store.append_message(self.sid, {"role": "user", "content": "几点了"})
        # 只有工具调用、正文为空的助手消息被跳过
        self.store.append_message(self.sid, {
            "role": "assistant", "content": "",
            "tool_calls": [{"id": "c1", "type": "function",
                            "function": {"name": "get_time", "arguments": "{}"}}],
        })
        self.store.append_message(self.sid, {
            "role": "tool", "tool_call_id": "c1", "content": "12:00",
        })
        self.store.append_message(self.sid, {"role": "assistant", "content": "现在 12 点"})
        self.store.append_message(self.sid, {"role": "user", "content": "谢谢"})
        self.store.append_message(self.sid, {"role": "assistant", "content": "不客气"})

        turns = self.store.iter_user_assistant_turns()
        self.assertEqual(len(turns), 2)
        self.assertEqual(turns[0][0], self.sid)
        self.assertEqual(turns[0][1].content, "几点了")
        self.assertEqual(turns[0][2].content, "现在 12 点")
        self.assertEqual(turns[1][1].content, "谢谢")
        self.assertEqual(turns[1][2].content, "不客气")

    def test_user_without_reply_skipped(self) -> None:
        self.store.append_message(self.sid, {"role": "user", "content": "在吗"})
        self.assertEqual(self.store.iter_user_assistant_turns(), [])

    def test_multiple_sessions(self) -> None:
        self.store.append_message(self.sid, {"role": "user", "content": "a"})
        self.store.append_message(self.sid, {"role": "assistant", "content": "b"})
        other = self.store.create_active_session()
        self.store.append_message(other, {"role": "user", "content": "c"})
        self.store.append_message(other, {"role": "assistant", "content": "d"})
        turns = self.store.iter_user_assistant_turns()
        self.assertEqual([t[0] for t in turns], sorted([self.sid, other]))


if __name__ == "__main__":
    unittest.main()
