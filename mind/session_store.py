"""SQLite 会话持久化。

消息除 OpenAI 格式的 role / content / tool_calls 外，可带一份 extra
元数据（JSON 文本列），例如主动推送的 proactive 标记与引用条目。
load_messages 只返回 OpenAI 格式字段（直接可用于模型请求）；
需要元数据的调用方走 MessageRow 系列查询。
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mind.feedback_scorer import MessageRow, is_proactive


class SessionStore:
    """保存活动会话及其只追加消息。"""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(path)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._initialize()

    def _initialize(self) -> None:
        """创建最小会话 schema。"""

        with self._connection:
            self._connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS session_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES sessions(id),
                    sequence INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tool_call_id TEXT,
                    tool_calls_json TEXT,
                    created_at TEXT NOT NULL,
                    extra TEXT,
                    UNIQUE(session_id, sequence)
                );

                CREATE INDEX IF NOT EXISTS messages_session_id_id
                ON messages(session_id, id);
                """
            )
        # 旧库的消息表没有 extra 列：补上
        columns = {
            str(row["name"])
            for row in self._connection.execute("PRAGMA table_info(messages)")
        }
        if "extra" not in columns:
            with self._connection:
                self._connection.execute("ALTER TABLE messages ADD COLUMN extra TEXT")

    def get_or_create_active_session(self) -> str:
        """返回活动会话；首次使用时创建。"""

        row = self._connection.execute(
            "SELECT value FROM session_state WHERE key = 'active_session_id'"
        ).fetchone()
        if row is None:
            return self.create_active_session()

        session_id = row["value"]
        exists = self._connection.execute(
            "SELECT 1 FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        if exists is None:
            raise RuntimeError(f"活动会话不存在: {session_id}")
        return session_id

    def create_active_session(self) -> str:
        """创建并切换到新的活动会话。"""

        session_id = uuid.uuid4().hex
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connection:
            self._connection.execute(
                "INSERT INTO sessions (id, created_at) VALUES (?, ?)",
                (session_id, created_at),
            )
            self._connection.execute(
                """
                INSERT INTO session_state (key, value)
                VALUES ('active_session_id', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (session_id,),
            )
        return session_id

    def append_message(self, session_id: str, message: dict[str, Any]) -> int:
        """向指定会话追加一条 OpenAI 格式消息，返回该行的 id。

        message 可带 extra（dict 或 JSON 字符串）：存进元数据列，
        不参与模型请求。
        """

        role = message.get("role")
        content = message.get("content")
        tool_call_id = message.get("tool_call_id")
        tool_calls = message.get("tool_calls")

        if not isinstance(role, str) or not isinstance(content, str):
            raise ValueError("消息必须包含字符串 role 和 content")
        if tool_call_id is not None and not isinstance(tool_call_id, str):
            raise ValueError("tool_call_id 必须是字符串")
        if tool_calls is not None and not isinstance(tool_calls, list):
            raise ValueError("tool_calls 必须是列表")

        tool_calls_json = None
        if tool_calls is not None:
            tool_calls_json = json.dumps(tool_calls, ensure_ascii=False)

        extra = message.get("extra")
        extra_json: str | None = None
        if isinstance(extra, dict):
            extra_json = json.dumps(extra, ensure_ascii=False)
        elif isinstance(extra, str) and extra:
            extra_json = extra

        with self._connection:
            row = self._connection.execute(
                """
                SELECT COALESCE(MAX(sequence), 0) + 1 AS next_sequence
                FROM messages
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()
            cursor = self._connection.execute(
                """
                INSERT INTO messages (
                    session_id, sequence, role, content, tool_call_id,
                    tool_calls_json, created_at, extra
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    row["next_sequence"],
                    role,
                    content,
                    tool_call_id,
                    tool_calls_json,
                    datetime.now(timezone.utc).isoformat(),
                    extra_json,
                ),
            )
        return int(cursor.lastrowid or 0)

    def append_proactive_message(
        self,
        session_id: str,
        content: str,
        *,
        evidence_item_ids: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """把一条主动推送记进会话（带 proactive 标记与引用条目）。

        之后的用户回复靠这个标记找到"被跟进的那条推送"。
        """
        extra: dict[str, Any] = {"proactive": True}
        if evidence_item_ids:
            extra["evidence_item_ids"] = [str(item) for item in evidence_item_ids]
        if metadata:
            extra.update(metadata)
        return self.append_message(session_id, {
            "role": "assistant", "content": content, "extra": extra,
        })

    def load_messages(self, session_id: str) -> list[dict[str, Any]]:
        """按追加顺序读取完整会话消息。"""

        rows = self._connection.execute(
            """
            SELECT id, role, content, tool_call_id, tool_calls_json
            FROM messages
            WHERE session_id = ?
            ORDER BY sequence
            """,
            (session_id,),
        ).fetchall()

        messages: list[dict[str, Any]] = []
        for row in rows:
            message: dict[str, Any] = {
                "role": row["role"],
                "content": row["content"],
            }
            if row["tool_call_id"] is not None:
                message["tool_call_id"] = row["tool_call_id"]
            if row["tool_calls_json"] is not None:
                try:
                    tool_calls = json.loads(row["tool_calls_json"])
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"消息 {row['id']} 的 tool_calls_json 损坏"
                    ) from exc
                if not isinstance(tool_calls, list):
                    raise ValueError(
                        f"消息 {row['id']} 的 tool_calls_json 不是列表"
                    )
                message["tool_calls"] = tool_calls
            messages.append(message)
        return messages

    def list_sessions(self) -> list[dict[str, Any]]:
        """列出所有会话及其消息数。"""
        rows = self._connection.execute(
            """
            SELECT s.id, s.created_at,
                   COUNT(m.id) AS message_count,
                   MAX(m.created_at) AS last_message_at
            FROM sessions s
            LEFT JOIN messages m ON m.session_id = s.id
            GROUP BY s.id, s.created_at
            ORDER BY s.created_at DESC
            """
        ).fetchall()

        active_id = self.get_or_create_active_session()
        return [
            {
                "id": row["id"],
                "created_at": row["created_at"],
                "message_count": row["message_count"],
                "last_message_at": row["last_message_at"],
                "is_active": row["id"] == active_id,
            }
            for row in rows
        ]

    def get_session_id_for_export(self, session_id: str) -> dict[str, Any] | None:
        """返回会话元信息（用于导出）。"""
        row = self._connection.execute(
            "SELECT id, created_at FROM sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
        if row is None:
            return None
        return {"id": row["id"], "created_at": row["created_at"]}

    # ------------------------------------------------------------------
    # 反馈归因用的消息查询（返回带元数据的 MessageRow）
    # ------------------------------------------------------------------

    def latest_turn_messages(
        self,
        session_id: str,
        *,
        user_content: str,
        assistant_content: str,
    ) -> tuple[MessageRow, MessageRow] | None:
        """按内容找到最近一轮对话的 user / assistant 两行。"""
        user = self._connection.execute(
            """
            SELECT id, session_id, sequence, role, content, extra, created_at
            FROM messages
            WHERE session_id = ? AND role = 'user' AND content = ?
            ORDER BY sequence DESC LIMIT 1
            """,
            (session_id, user_content),
        ).fetchone()
        assistant = self._connection.execute(
            """
            SELECT id, session_id, sequence, role, content, extra, created_at
            FROM messages
            WHERE session_id = ? AND role = 'assistant' AND content = ?
            ORDER BY sequence DESC LIMIT 1
            """,
            (session_id, assistant_content),
        ).fetchone()
        if user is None or assistant is None:
            return None
        return _to_message_row(user), _to_message_row(assistant)

    def recent_proactive_messages(
        self, session_id: str, *, before_sequence: int, limit: int
    ) -> list[MessageRow]:
        """某条消息之前的近期主动推送（新 → 旧）。"""
        rows = self._connection.execute(
            """
            SELECT id, session_id, sequence, role, content, extra, created_at
            FROM messages
            WHERE session_id = ? AND role = 'assistant'
              AND sequence < ? AND content IS NOT NULL
            ORDER BY sequence DESC
            LIMIT ?
            """,
            (session_id, before_sequence, max(1, int(limit)) * 4),
        ).fetchall()
        return [_to_message_row(row) for row in rows if is_proactive(row["extra"])][
            : max(1, int(limit))
        ]

    def recent_message_flags(
        self, session_id: str, limit: int = 20
    ) -> list[dict[str, Any]]:
        """最近若干条消息的精简视图（旧 → 新）。

        每项含 role / content / proactive（是否主动推送）；
        供"最近对话"类工具过滤主动消息用。
        """
        rows = self._connection.execute(
            """
            SELECT role, content, extra FROM messages
            WHERE session_id = ?
            ORDER BY sequence DESC
            LIMIT ?
            """,
            (session_id, max(1, int(limit))),
        ).fetchall()
        return [
            {
                "role": str(row["role"]),
                "content": str(row["content"] or ""),
                "proactive": is_proactive(row["extra"]),
            }
            for row in reversed(rows)
        ]

    def iter_user_assistant_turns(self) -> list[tuple[str, MessageRow, MessageRow]]:
        """遍历全部会话的 (user, 其后首条有正文的 assistant) 对（历史回填用）。"""
        rows = self._connection.execute(
            """
            SELECT u.id AS user_id, u.session_id, u.sequence AS user_sequence,
                   u.role AS user_role, u.content AS user_content,
                   u.extra AS user_extra, u.created_at AS user_created_at,
                   a.id AS assistant_id, a.sequence AS assistant_sequence,
                   a.role AS assistant_role, a.content AS assistant_content,
                   a.extra AS assistant_extra, a.created_at AS assistant_created_at
            FROM messages u
            JOIN messages a
              ON a.id = (
                  SELECT m.id FROM messages m
                  WHERE m.session_id = u.session_id
                    AND m.sequence > u.sequence
                    AND m.role = 'assistant' AND m.content <> ''
                  ORDER BY m.sequence ASC LIMIT 1
              )
            WHERE u.role = 'user' AND u.content IS NOT NULL
            ORDER BY u.session_id ASC, u.sequence ASC
            """
        ).fetchall()
        turns: list[tuple[str, MessageRow, MessageRow]] = []
        for row in rows:
            turns.append((
                str(row["session_id"]),
                MessageRow(
                    message_id=str(row["user_id"]),
                    position=int(row["user_sequence"]),
                    role=str(row["user_role"]),
                    content=str(row["user_content"] or ""),
                    extra=row["user_extra"],
                    created_at=str(row["user_created_at"]),
                ),
                MessageRow(
                    message_id=str(row["assistant_id"]),
                    position=int(row["assistant_sequence"]),
                    role=str(row["assistant_role"]),
                    content=str(row["assistant_content"] or ""),
                    extra=row["assistant_extra"],
                    created_at=str(row["assistant_created_at"]),
                ),
            ))
        return turns

    def close(self) -> None:
        """关闭数据库连接。"""
        self._connection.close()


def _to_message_row(row: sqlite3.Row) -> MessageRow:
    return MessageRow(
        message_id=str(row["id"]),
        position=int(row["sequence"]),
        role=str(row["role"]),
        content=str(row["content"] or ""),
        extra=row["extra"],
        created_at=str(row["created_at"]),
    )
