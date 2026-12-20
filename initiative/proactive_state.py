"""主动链路 SQLite 状态持久化。

设计思想：

  - 表按用途分组：
      deliveries              —— 推送记录：冷却窗口计数 + 投递指纹查重
      context_only_timestamps —— 按 kind 记"仅作背景"的最后一次时间
      context_only_sends      —— "仅作背景"发送的时间流水（频控）
      session_state           —— 会话级键值（drift 进入时间等）
      tick_runs / tick_steps  —— 每轮 tick 的审计流水与工具步骤
      tick_log                —— 投递结果流水（sent / deduped / failed）
  - 单一连接 + RLock 串行化（跨线程安全）
  - WAL + NORMAL synchronous 平衡吞吐与持久性
  - 库内时间统一存 UTC ISO 文本，窗口查询按文本比较
  - close() 幂等；__del__ 兜底回收

"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

log = logging.getLogger(__name__)

DEFAULT_DB_NAME = "proactive_state.db"

@dataclass
class DeliveryRecord:
    """一条已推送的记录（去重与 ack）。"""

    session_key: str
    message_id: str
    pushed_at: datetime
    payload_kind: str | None = None
    payload_preview: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_key": self.session_key,
            "message_id": self.message_id,
            "pushed_at": self.pushed_at.isoformat(),
            "payload_kind": self.payload_kind,
            "payload_preview": self.payload_preview,
        }

def _utcnow() -> datetime:
    """统一取 UTC 当前时间，便于测试 patch。"""
    return datetime.now(timezone.utc)

def _parse_iso(text: str) -> datetime | None:
    """解析 ISO 时间字符串，失败返回 None。"""
    try:
        return datetime.fromisoformat(text)
    except (ValueError, TypeError):
        return None

def _iso_utc(value: datetime) -> str:
    """统一成 UTC ISO 文本（库内时间按文本比较，格式必须一致）。"""
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()

class ProactiveStateStore:
    """主动链路本地状态持久化。"""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._closed = False
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=NORMAL")
            self._init_schema()

    def _init_schema(self) -> None:
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS deliveries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_key TEXT NOT NULL,
                message_id TEXT NOT NULL,
                pushed_at TEXT NOT NULL,
                payload_kind TEXT,
                payload_preview TEXT,
                UNIQUE(session_key, message_id)
            );

            CREATE TABLE IF NOT EXISTS context_only_timestamps (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_key TEXT NOT NULL,
                kind TEXT NOT NULL,
                occurred_at TEXT NOT NULL,
                UNIQUE(session_key, kind)
            );

            CREATE TABLE IF NOT EXISTS tick_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_key TEXT NOT NULL,
                occurred_at TEXT NOT NULL,
                action TEXT NOT NULL,
                base_score REAL,
                pushed_message_id TEXT,
                note TEXT
            );

            CREATE TABLE IF NOT EXISTS session_state (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_key TEXT NOT NULL,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(session_key, key)
            );

            CREATE TABLE IF NOT EXISTS context_only_sends (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_key TEXT NOT NULL,
                sent_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_context_only_sends_session
            ON context_only_sends(session_key, sent_at);

            CREATE TABLE IF NOT EXISTS tick_runs (
                tick_id TEXT PRIMARY KEY,
                session_key TEXT NOT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                gate_exit TEXT,
                terminal_action TEXT,
                skip_reason TEXT NOT NULL DEFAULT '',
                steps_taken INTEGER NOT NULL DEFAULT 0,
                alert_count INTEGER NOT NULL DEFAULT 0,
                content_count INTEGER NOT NULL DEFAULT 0,
                context_count INTEGER NOT NULL DEFAULT 0,
                interesting_ids TEXT NOT NULL DEFAULT '[]',
                discarded_ids TEXT NOT NULL DEFAULT '[]',
                cited_ids TEXT NOT NULL DEFAULT '[]',
                drift_entered INTEGER NOT NULL DEFAULT 0,
                final_message TEXT NOT NULL DEFAULT '',
                delivery_status TEXT NOT NULL DEFAULT '',
                effects_json TEXT NOT NULL DEFAULT '[]'
            );

            CREATE INDEX IF NOT EXISTS idx_tick_runs_session
            ON tick_runs(session_key, started_at);

            CREATE TABLE IF NOT EXISTS tick_steps (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tick_id TEXT NOT NULL,
                step_index INTEGER NOT NULL,
                phase TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                tool_call_id TEXT NOT NULL,
                tool_args_json TEXT NOT NULL,
                tool_result_text TEXT NOT NULL,
                terminal_action_after TEXT,
                skip_reason_after TEXT NOT NULL DEFAULT '',
                interesting_ids_after TEXT NOT NULL DEFAULT '[]',
                discarded_ids_after TEXT NOT NULL DEFAULT '[]',
                cited_ids_after TEXT NOT NULL DEFAULT '[]',
                final_message_after TEXT NOT NULL DEFAULT ''
            );

            CREATE INDEX IF NOT EXISTS idx_tick_steps_tick
            ON tick_steps(tick_id, step_index);
            """
        )
        self._db.commit()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._db.close()
            except Exception:
                pass

    def __del__(self) -> None:  # noqa: D401
        try:
            self.close()
        except Exception:
            pass

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            yield self._db

    # ------------------------------------------------------------------
    # deliveries
    # ------------------------------------------------------------------

    def record_delivery(self, record: DeliveryRecord) -> bool:
        """记录一条推送；返回是否新插入（False 表示已存在 = 重复推送）。"""
        with self._tx() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO deliveries
                    (session_key, message_id, pushed_at, payload_kind, payload_preview)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        record.session_key,
                        record.message_id,
                        record.pushed_at.isoformat(),
                        record.payload_kind,
                        record.payload_preview,
                    ),
                )
                conn.commit()
                return True
            except sqlite3.IntegrityError:
                return False

    def recent_delivery_messages(
        self, session_key: str, limit: int = 5
    ) -> list[str]:
        """最近推送的 message_id 列表（用于去重）。"""
        with self._tx() as conn:
            rows = conn.execute(
                """
                SELECT message_id FROM deliveries
                WHERE session_key = ?
                ORDER BY pushed_at DESC, id DESC
                LIMIT ?
                """,
                (session_key, limit),
            ).fetchall()
        return [row["message_id"] for row in rows]

    def has_recent_delivery(
        self, session_key: str, message_id: str, hours: int
    ) -> bool:
        """时间窗内是否已推送过同指纹（投递级查重）。"""
        cutoff = (
            _utcnow() - timedelta(hours=max(0, hours))
        ).isoformat()
        with self._tx() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS n FROM deliveries
                WHERE session_key = ? AND message_id = ?
                  AND pushed_at >= ?
                """,
                (session_key, message_id, cutoff),
            ).fetchone()
        return bool(row["n"])

    def last_delivery_at(self, session_key: str) -> datetime | None:
        """最近一次推送时间（按 session）。"""
        with self._tx() as conn:
            row = conn.execute(
                """
                SELECT pushed_at FROM deliveries
                WHERE session_key = ?
                ORDER BY pushed_at DESC, id DESC
                LIMIT 1
                """,
                (session_key,),
            ).fetchone()
        if row is None:
            return None
        return _parse_iso(row["pushed_at"])

    def mark_delivery(
        self,
        session_key: str,
        delivery_key: str,
        now: datetime | None = None,
    ) -> None:
        """按投递指纹落库；同指纹再次发送时刷新时间。"""
        ts = _iso_utc(now or _utcnow())
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO deliveries(session_key, message_id, pushed_at, payload_kind)
                VALUES(?, ?, ?, 'delivery_key')
                ON CONFLICT(session_key, message_id) DO UPDATE SET
                    pushed_at = excluded.pushed_at
                """,
                (session_key, delivery_key, ts),
            )
            conn.commit()

    def count_deliveries_in_window(
        self,
        session_key: str,
        window_hours: float,
        now: datetime | None = None,
    ) -> int:
        """时间窗内的推送条数（冷却 gate 用）。"""
        cutoff = _iso_utc(
            (now or _utcnow()) - timedelta(hours=max(0.0, window_hours))
        )
        with self._tx() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS n FROM deliveries
                WHERE session_key = ? AND pushed_at >= ?
                """,
                (session_key, cutoff),
            ).fetchone()
        return int(row["n"] or 0)

    # ------------------------------------------------------------------
    # context_only_timestamps（按 kind 记最后一次）
    # ------------------------------------------------------------------

    def record_context_only(
        self, session_key: str, kind: str, when: datetime
    ) -> None:
        """记录"仅作背景"事件的时间戳（用于按 kind 去重）。"""
        with self._tx() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO context_only_timestamps
                (session_key, kind, occurred_at)
                VALUES (?, ?, ?)
                """,
                (session_key, kind, when.isoformat()),
            )
            conn.commit()

    def last_context_only_at(
        self, session_key: str, kind: str
    ) -> datetime | None:
        with self._tx() as conn:
            row = conn.execute(
                """
                SELECT occurred_at FROM context_only_timestamps
                WHERE session_key = ? AND kind = ?
                """,
                (session_key, kind),
            ).fetchone()
        if row is None:
            return None
        return _parse_iso(row["occurred_at"])

    # ------------------------------------------------------------------
    # tick_log
    # ------------------------------------------------------------------

    def log_tick(
        self,
        session_key: str,
        action: str,
        *,
        base_score: float | None = None,
        pushed_message_id: str | None = None,
        note: dict[str, Any] | None = None,
    ) -> None:
        """记录一轮 tick 结果（action: 'executed' / 'idle' / 'skipped'）。"""
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO tick_log
                (session_key, occurred_at, action, base_score, pushed_message_id, note)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    session_key,
                    _utcnow().isoformat(),
                    action,
                    base_score,
                    pushed_message_id,
                    json.dumps(note or {}, ensure_ascii=False),
                ),
            )
            conn.commit()

    def recent_ticks(
        self, session_key: str, limit: int = 20
    ) -> list[dict[str, Any]]:
        with self._tx() as conn:
            rows = conn.execute(
                """
                SELECT * FROM tick_log
                WHERE session_key = ?
                ORDER BY occurred_at DESC, id DESC
                LIMIT ?
                """,
                (session_key, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # context_only_sends（"仅作背景"发送的时间流水，用于频控）
    # ------------------------------------------------------------------

    def mark_context_only_send(
        self, session_key: str, now: datetime | None = None
    ) -> None:
        """记录一次"仅作背景"的发送。"""
        ts = _iso_utc(now or _utcnow())
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO context_only_sends(session_key, sent_at) VALUES(?, ?)",
                (session_key, ts),
            )
            conn.commit()

    def count_context_only_in_window(
        self,
        session_key: str,
        window_hours: float = 24,
        now: datetime | None = None,
    ) -> int:
        """时间窗内"仅作背景"的发送次数。"""
        cutoff = _iso_utc(
            (now or _utcnow()) - timedelta(hours=max(0.0, window_hours))
        )
        with self._tx() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS n FROM context_only_sends
                WHERE session_key = ? AND sent_at >= ?
                """,
                (session_key, cutoff),
            ).fetchone()
        return int(row["n"] or 0)

    def get_last_context_only_at(self, session_key: str) -> datetime | None:
        """最近一次"仅作背景"发送的时间。"""
        with self._tx() as conn:
            row = conn.execute(
                """
                SELECT sent_at FROM context_only_sends
                WHERE session_key = ?
                ORDER BY sent_at DESC, id DESC
                LIMIT 1
                """,
                (session_key,),
            ).fetchone()
        return _parse_iso(row["sent_at"]) if row is not None else None

    # ------------------------------------------------------------------
    # session_state（会话级键值：drift 时间等）
    # ------------------------------------------------------------------

    def _set_session_state(self, session_key: str, key: str, value: str) -> None:
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO session_state(session_key, key, value, updated_at)
                VALUES(?, ?, ?, ?)
                ON CONFLICT(session_key, key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (session_key, key, value, _iso_utc(_utcnow())),
            )
            conn.commit()

    def _get_session_state(self, session_key: str, key: str) -> str | None:
        with self._tx() as conn:
            row = conn.execute(
                "SELECT value FROM session_state WHERE session_key = ? AND key = ?",
                (session_key, key),
            ).fetchone()
        return str(row["value"]) if row is not None else None

    def mark_drift_run(
        self, session_key: str, now: datetime | None = None
    ) -> None:
        """记录一次 drift 进入。"""
        self._set_session_state(
            session_key, "drift_last_at", _iso_utc(now or _utcnow())
        )

    def get_last_drift_at(self, session_key: str) -> datetime | None:
        return _parse_iso(self._get_session_state(session_key, "drift_last_at"))

    # ------------------------------------------------------------------
    # tick_runs / tick_steps（每轮 tick 的审计流水）
    # ------------------------------------------------------------------

    def record_tick_run_start(
        self,
        *,
        tick_id: str,
        session_key: str,
        started_at: str,
        gate_exit: str | None = None,
    ) -> None:
        """登记一轮 tick 的开始（或 gate 直接拦下）；同 tick_id 覆盖。"""
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO tick_runs(tick_id, session_key, started_at, gate_exit)
                VALUES(?, ?, ?, ?)
                ON CONFLICT(tick_id) DO UPDATE SET
                    session_key = excluded.session_key,
                    started_at = excluded.started_at,
                    gate_exit = excluded.gate_exit
                """,
                (tick_id, session_key, started_at, gate_exit),
            )
            conn.commit()

    def record_tick_run_finish(
        self,
        *,
        tick_id: str,
        session_key: str,
        started_at: str,
        finished_at: str,
        gate_exit: str | None = None,
        terminal_action: str | None = None,
        skip_reason: str = "",
        steps_taken: int = 0,
        alert_count: int = 0,
        content_count: int = 0,
        context_count: int = 0,
        interesting_ids: list[str] | None = None,
        discarded_ids: list[str] | None = None,
        cited_ids: list[str] | None = None,
        drift_entered: bool = False,
        final_message: str = "",
        delivery_status: str = "",
        effects: list[dict[str, Any]] | None = None,
    ) -> None:
        """登记一轮 tick 的完整结果（含插件效应审计）。"""
        interesting_ids = interesting_ids or []
        discarded_ids = discarded_ids or []
        cited_ids = cited_ids or []
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO tick_runs(
                    tick_id, session_key, started_at, finished_at, gate_exit,
                    terminal_action, skip_reason, steps_taken, alert_count,
                    content_count, context_count, interesting_ids, discarded_ids,
                    cited_ids, drift_entered, final_message, delivery_status,
                    effects_json
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tick_id) DO UPDATE SET
                    session_key = excluded.session_key,
                    started_at = excluded.started_at,
                    finished_at = excluded.finished_at,
                    gate_exit = excluded.gate_exit,
                    terminal_action = excluded.terminal_action,
                    skip_reason = excluded.skip_reason,
                    steps_taken = excluded.steps_taken,
                    alert_count = excluded.alert_count,
                    content_count = excluded.content_count,
                    context_count = excluded.context_count,
                    interesting_ids = excluded.interesting_ids,
                    discarded_ids = excluded.discarded_ids,
                    cited_ids = excluded.cited_ids,
                    drift_entered = excluded.drift_entered,
                    final_message = excluded.final_message,
                    delivery_status = excluded.delivery_status,
                    effects_json = excluded.effects_json
                """,
                (
                    tick_id, session_key, started_at, finished_at, gate_exit,
                    terminal_action, skip_reason, int(steps_taken),
                    int(alert_count), int(content_count), int(context_count),
                    json.dumps(interesting_ids, ensure_ascii=False),
                    json.dumps(discarded_ids, ensure_ascii=False),
                    json.dumps(cited_ids, ensure_ascii=False),
                    int(bool(drift_entered)), final_message, delivery_status,
                    json.dumps(effects or [], ensure_ascii=False),
                ),
            )
            conn.commit()

    def record_tick_step(
        self,
        *,
        tick_id: str,
        step_index: int,
        phase: str,
        tool_name: str,
        tool_call_id: str,
        tool_args: dict[str, Any],
        tool_result_text: str,
        terminal_action_after: str | None = None,
        skip_reason_after: str = "",
        interesting_ids_after: list[str] | None = None,
        discarded_ids_after: list[str] | None = None,
        cited_ids_after: list[str] | None = None,
        final_message_after: str = "",
    ) -> None:
        """登记一次工具调用步骤（裁决循环逐步落库）。"""
        interesting_ids_after = interesting_ids_after or []
        discarded_ids_after = discarded_ids_after or []
        cited_ids_after = cited_ids_after or []
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO tick_steps(
                    tick_id, step_index, phase, tool_name, tool_call_id,
                    tool_args_json, tool_result_text, terminal_action_after,
                    skip_reason_after, interesting_ids_after, discarded_ids_after,
                    cited_ids_after, final_message_after
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tick_id, int(step_index), phase, tool_name, tool_call_id,
                    json.dumps(tool_args, ensure_ascii=False), tool_result_text,
                    terminal_action_after, skip_reason_after,
                    json.dumps(interesting_ids_after, ensure_ascii=False),
                    json.dumps(discarded_ids_after, ensure_ascii=False),
                    json.dumps(cited_ids_after, ensure_ascii=False),
                    final_message_after,
                ),
            )
            conn.commit()

    def recent_tick_runs(
        self, session_key: str, limit: int = 20
    ) -> list[dict[str, Any]]:
        """最近的 tick 审计记录（新 → 旧）。"""
        with self._tx() as conn:
            rows = conn.execute(
                """
                SELECT * FROM tick_runs
                WHERE session_key = ?
                ORDER BY started_at DESC, tick_id DESC
                LIMIT ?
                """,
                (session_key, limit),
            ).fetchall()
        return [_decode_tick_run(row) for row in rows]

    def tick_steps(self, tick_id: str) -> list[dict[str, Any]]:
        """某轮 tick 的工具步骤（按步序）。"""
        with self._tx() as conn:
            rows = conn.execute(
                """
                SELECT * FROM tick_steps
                WHERE tick_id = ?
                ORDER BY step_index, id
                """,
                (tick_id,),
            ).fetchall()
        return [_decode_tick_step(row) for row in rows]


def _decode_json_list(text: Any) -> list[Any]:
    """把库里的 JSON 数组文本还原成 list；损坏时回退空列表。"""
    try:
        value = json.loads(text) if isinstance(text, str) else (text or [])
    except ValueError:
        return []
    return value if isinstance(value, list) else []


def _decode_tick_run(row: sqlite3.Row) -> dict[str, Any]:
    payload = dict(row)
    for key in ("interesting_ids", "discarded_ids", "cited_ids"):
        payload[key] = _decode_json_list(payload.get(key))
    payload["drift_entered"] = bool(payload.get("drift_entered"))
    payload["effects"] = _decode_json_list(payload.pop("effects_json", None))
    return payload


def _decode_tick_step(row: sqlite3.Row) -> dict[str, Any]:
    payload = dict(row)
    try:
        payload["tool_args"] = json.loads(payload.pop("tool_args_json") or "{}")
    except ValueError:
        payload["tool_args"] = {}
    for key in ("interesting_ids_after", "discarded_ids_after", "cited_ids_after"):
        payload[key] = _decode_json_list(payload.get(key))
    return payload
