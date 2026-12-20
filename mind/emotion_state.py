"""主动链路 VAD 情绪状态 —— 持久化、衰减与每轮效应。

机制：

  - 三维 VAD：Valence（效价）/ Arousal（唤醒度）/ Dominance（支配感），
    各维取值 [-1, 1]，单行状态存 SQLite
  - 反馈驱动：每条反馈按 (feedback_type, confidence) 映射成
    (Δvalence, Δdominance)，见 classify_feedback_delta
  - 时间衰减：valence 与 dominance 按保留比例 exp(-小时数 / 72) 向 0 回落；
    arousal 不参与衰减（每轮由用户在线能量重新推导）
  - 每轮效应（tick effect）：
      arousal = clamp((1 - energy) * 2 - 1)     energy 为用户在线能量
      threshold_delta 按 dominance 分档          见 _threshold_delta
      final_threshold = clamp(base_threshold + delta, 0.54, 0.78)
      语气五档，各配一条语气约束                  见 TONE_INSTRUCTIONS
  - 三张表：emotion_state（单行）/ emotion_events（反馈审计，
    source_event_id 唯一）/ emotion_effects（每轮效应快照，tick_id 唯一）
  - 同一 source_event_id 只生效一次：事件表冲突时状态保持不变

"""

from __future__ import annotations

import json
import logging
import math
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

# 衰减时间常数（小时）：保留比例 = exp(-间隔小时 / 该常数)
DECAY_TIME_CONSTANT_HOURS = 72.0
# 状态各维度上下限
VALUE_MIN, VALUE_MAX = -1.0, 1.0
# 生效发送阈值的取值范围
THRESHOLD_MIN, THRESHOLD_MAX = 0.54, 0.78

# 反馈 (类型, 置信度) → (valence 增量, dominance 增量, reason 标签)
FEEDBACK_DELTAS: dict[str, tuple[float, float, str]] = {
    "explicit_quote": (0.03, 0.08, "explicit_quote"),
    "topic_follow_high": (0.02, 0.05, "topic_follow_high"),
    "topic_follow_medium": (0.01, 0.03, "topic_follow_medium"),
    "no_topic_follow": (0.0, -0.015, "no_topic_follow"),
    "neutral": (0.0, 0.0, "neutral_feedback"),
}

# 高置信度的跟进反馈
_HIGH_CONFIDENCE = frozenset({"gold", "high"})

# 语气标签 → 语气约束（写进提示词区块）
TONE_INSTRUCTIONS: dict[str, str] = {
    "bright_confident": "可以带一点轻快的分享欲，但别夸张，也不要自我表现。",
    "careful_tentative": "语气更谨慎克制，先说明价值，别显得急着打扰。",
    "low_confidence": "保持简短、试探、低打扰，除非内容明显重要。",
    "calm": "语气平稳放松，少用强烈的表达。",
    "neutral": "保持自然、简洁、贴近上下文。",
}

DEFAULT_FEEDBACK_SOURCE = "proactive_feedback"


@dataclass(frozen=True)
class EmotionState:
    valence: float
    arousal: float
    dominance: float
    updated_at: str

    def as_dict(self) -> dict[str, float | str]:
        return {
            "valence": self.valence,
            "arousal": self.arousal,
            "dominance": self.dominance,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class EmotionEffect:
    """一轮 tick 时由情绪状态算出的推送效应。"""

    tick_id: str
    session_key: str
    valence: float
    arousal: float
    dominance: float
    base_threshold: float
    final_threshold: float
    threshold_delta: float
    tone_label: str
    tone_instruction: str
    expected_effect: str
    prompt_section: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_effect_dict(self) -> dict[str, Any]:
        """写进 frame.slots 的效应形态（插件效应审计用）。"""
        return {
            "provider_name": "emotion",
            "prompt_section": self.prompt_section,
            "threshold_delta": self.threshold_delta,
            "metadata": dict(self.metadata),
        }


def open_db(path: Path) -> sqlite3.Connection:
    """初始化 SQLite 数据库（WAL 模式），返回连接。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS emotion_state (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            valence REAL NOT NULL,
            arousal REAL NOT NULL,
            dominance REAL NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS emotion_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            source_plugin TEXT NOT NULL,
            source_event_id TEXT NOT NULL UNIQUE,
            source_type TEXT NOT NULL,
            session_key TEXT NOT NULL,
            valence_before REAL NOT NULL,
            arousal_before REAL NOT NULL,
            dominance_before REAL NOT NULL,
            valence_delta REAL NOT NULL,
            arousal_delta REAL NOT NULL,
            dominance_delta REAL NOT NULL,
            valence_after REAL NOT NULL,
            arousal_after REAL NOT NULL,
            dominance_after REAL NOT NULL,
            reason TEXT NOT NULL,
            payload_json TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS emotion_effects (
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
            prompt_section TEXT NOT NULL,
            metadata_json TEXT NOT NULL DEFAULT '{}'
        );
        """
    )
    _ensure_effects_metadata_column(conn)
    conn.execute(
        """
        INSERT OR IGNORE INTO emotion_state(id, valence, arousal, dominance, updated_at)
        VALUES(1, 0.0, 0.0, 0.0, ?)
        """,
        (datetime.now(timezone.utc).isoformat(),),
    )
    conn.commit()
    return conn


def _ensure_effects_metadata_column(conn: sqlite3.Connection) -> None:
    """旧库的效应表没有 metadata 列：补上。"""
    columns = {
        str(row["name"])
        for row in conn.execute("PRAGMA table_info(emotion_effects)")
    }
    if "metadata_json" not in columns:
        conn.execute(
            "ALTER TABLE emotion_effects "
            "ADD COLUMN metadata_json TEXT NOT NULL DEFAULT '{}'"
        )


def get_state(conn: sqlite3.Connection) -> EmotionState:
    """读取当前 VAD 状态（首次访问时初始化为中性）。"""
    row = conn.execute(
        "SELECT valence, arousal, dominance, updated_at FROM emotion_state WHERE id = 1"
    ).fetchone()
    if row is None:
        return EmotionState(0.0, 0.0, 0.0, datetime.now(timezone.utc).isoformat())
    return EmotionState(
        valence=float(row["valence"]),
        arousal=float(row["arousal"]),
        dominance=float(row["dominance"]),
        updated_at=str(row["updated_at"]),
    )


def _save_state(conn: sqlite3.Connection, state: EmotionState) -> None:
    conn.execute(
        """
        INSERT INTO emotion_state(id, valence, arousal, dominance, updated_at)
        VALUES(1, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            valence = excluded.valence,
            arousal = excluded.arousal,
            dominance = excluded.dominance,
            updated_at = excluded.updated_at
        """,
        (state.valence, state.arousal, state.dominance, state.updated_at),
    )


def _clamp(value: float) -> float:
    return max(VALUE_MIN, min(VALUE_MAX, value))


def _clamp_threshold(value: float) -> float:
    return max(THRESHOLD_MIN, min(THRESHOLD_MAX, value))


def _decay(state: EmotionState, now: datetime) -> EmotionState:
    """时间衰减：valence / dominance 按保留比例回落，arousal 原样。"""
    try:
        last = datetime.fromisoformat(state.updated_at)
        hours = max(0.0, (now - last).total_seconds() / 3600.0)
    except (TypeError, ValueError):
        hours = 0.0
    keep = math.exp(-hours / DECAY_TIME_CONSTANT_HOURS)
    return EmotionState(
        valence=_clamp(state.valence * keep),
        arousal=state.arousal,
        dominance=_clamp(state.dominance * keep),
        updated_at=now.isoformat(),
    )


def classify_feedback_delta(
    feedback_type: str, confidence: str = "medium"
) -> tuple[float, float, str]:
    """把反馈 (类型, 置信度) 映射成 (Δvalence, Δdominance, reason 标签)。"""
    if feedback_type == "explicit_quote":
        return FEEDBACK_DELTAS["explicit_quote"]
    if feedback_type == "topic_follow":
        key = "topic_follow_high" if confidence in _HIGH_CONFIDENCE else "topic_follow_medium"
        return FEEDBACK_DELTAS[key]
    if feedback_type == "no_topic_follow":
        return FEEDBACK_DELTAS["no_topic_follow"]
    return FEEDBACK_DELTAS["neutral"]


def apply_feedback(
    conn: sqlite3.Connection,
    *,
    source_event_id: str,
    session_key: str,
    feedback_type: str,
    confidence: str = "medium",
    payload: dict[str, Any] | None = None,
    source_plugin: str = DEFAULT_FEEDBACK_SOURCE,
    now: datetime | None = None,
) -> EmotionState:
    """应用一条反馈：读取 → 衰减 → 加增量 → 钳值 → 记审计 → 写回。

    同 source_event_id 重复调用不生效（事件表唯一约束冲突时返回
    原状态，状态不变）。
    """
    now = now or datetime.now(timezone.utc)
    before = get_state(conn)
    delta_v, delta_d, reason = classify_feedback_delta(feedback_type, confidence)
    decayed = _decay(before, now)
    after = EmotionState(
        valence=_clamp(decayed.valence + delta_v),
        arousal=decayed.arousal,
        dominance=_clamp(decayed.dominance + delta_d),
        updated_at=now.isoformat(),
    )
    try:
        conn.execute(
            """
            INSERT INTO emotion_events
            (source_plugin, source_event_id, source_type, session_key,
             valence_before, arousal_before, dominance_before,
             valence_delta, arousal_delta, dominance_delta,
             valence_after, arousal_after, dominance_after,
             reason, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                source_plugin, source_event_id, feedback_type, session_key,
                before.valence, before.arousal, before.dominance,
                delta_v, 0.0, delta_d,
                after.valence, after.arousal, after.dominance,
                reason, json.dumps(payload or {}, ensure_ascii=False),
            ),
        )
    except sqlite3.IntegrityError:
        return before
    _save_state(conn, after)
    conn.commit()
    return after


def arousal_from_energy(energy: float) -> float:
    """在线能量 → 唤醒度：刚聊完偏低（平静），久未互动偏高（跃跃欲试）。"""
    return _clamp((1.0 - max(0.0, min(1.0, energy))) * 2.0 - 1.0)


def _threshold_delta(dominance: float) -> float:
    """支配感高 → 小幅降门槛；支配感低 → 升门槛（更克制）。"""
    if dominance >= 0.60:
        return -0.04
    if dominance >= 0.25:
        return -0.02
    if dominance <= -0.60:
        return 0.08
    if dominance <= -0.25:
        return 0.04
    return 0.0


def _tone(state: EmotionState) -> tuple[str, str]:
    """VAD → (语气标签, 语气约束)。"""
    if (
        state.valence >= 0.2
        and state.arousal >= 0.2
        and state.dominance >= 0.1
    ):
        label = "bright_confident"
    elif state.valence < -0.2 and state.arousal >= 0.2:
        label = "careful_tentative"
    elif state.dominance <= -0.25:
        label = "low_confidence"
    elif state.arousal <= -0.2:
        label = "calm"
    else:
        label = "neutral"
    return label, TONE_INSTRUCTIONS[label]


def _expected_effect(threshold_delta: float) -> str:
    if threshold_delta > 0:
        return "raise_send_bar"
    if threshold_delta < 0:
        return "lower_send_bar"
    return "tone_only"


def _prompt_section(
    state: EmotionState,
    tone_instruction: str,
    base_threshold: float,
    final_threshold: float,
) -> str:
    return (
        f"当前 VAD：valence={state.valence:.2f}, "
        f"arousal={state.arousal:.2f}, dominance={state.dominance:.2f}。\n"
        f"语气约束：{tone_instruction}\n"
        f"发送克制程度：base_threshold={base_threshold:.2f}, "
        f"effective_threshold={final_threshold:.2f}。"
        "effective_threshold 越高，越要确认内容确实值得打扰用户。"
    )


def compute_tick_effect(
    conn: sqlite3.Connection,
    *,
    tick_id: str,
    session_key: str,
    base_threshold: float,
    energy: float = 0.0,
    now: datetime | None = None,
) -> EmotionEffect:
    """一轮 tick：读取情绪 → 推导唤醒度 → 计算阈值调整 → 写效应快照。

    energy 为用户在线能量（0 ~ 1）；唤醒度由它推导并写回状态。
    """
    now = now or datetime.now(timezone.utc)
    stored = _decay(get_state(conn), now)
    state = EmotionState(
        valence=stored.valence,
        arousal=arousal_from_energy(energy),
        dominance=stored.dominance,
        updated_at=now.isoformat(),
    )
    tone_label, tone_instruction = _tone(state)
    threshold_delta = _threshold_delta(state.dominance)
    final_threshold = _clamp_threshold(base_threshold + threshold_delta)
    expected_effect = _expected_effect(threshold_delta)
    effect = EmotionEffect(
        tick_id=tick_id,
        session_key=session_key,
        valence=state.valence,
        arousal=state.arousal,
        dominance=state.dominance,
        base_threshold=base_threshold,
        final_threshold=final_threshold,
        threshold_delta=threshold_delta,
        tone_label=tone_label,
        tone_instruction=tone_instruction,
        expected_effect=expected_effect,
        prompt_section=_prompt_section(
            state, tone_instruction, base_threshold, final_threshold
        ),
        metadata={
            "valence": round(state.valence, 4),
            "arousal": round(state.arousal, 4),
            "dominance": round(state.dominance, 4),
            "base_threshold": round(base_threshold, 4),
            "final_threshold": round(final_threshold, 4),
            "tone_label": tone_label,
            "expected_effect": expected_effect,
        },
    )
    try:
        _save_state(conn, state)
        conn.execute(
            """
            INSERT INTO emotion_effects
            (tick_id, session_key, valence, arousal, dominance,
             base_threshold, final_threshold, threshold_delta,
             tone_label, expected_effect, prompt_section, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(tick_id) DO UPDATE SET
                session_key = excluded.session_key,
                valence = excluded.valence,
                arousal = excluded.arousal,
                dominance = excluded.dominance,
                base_threshold = excluded.base_threshold,
                final_threshold = excluded.final_threshold,
                threshold_delta = excluded.threshold_delta,
                tone_label = excluded.tone_label,
                expected_effect = excluded.expected_effect,
                prompt_section = excluded.prompt_section,
                metadata_json = excluded.metadata_json
            """,
            (
                effect.tick_id, effect.session_key,
                effect.valence, effect.arousal, effect.dominance,
                effect.base_threshold, effect.final_threshold,
                effect.threshold_delta, effect.tone_label,
                effect.expected_effect, effect.prompt_section,
                json.dumps(effect.metadata, ensure_ascii=False),
            ),
        )
        conn.commit()
    except sqlite3.Error as exc:
        log.warning("emotion compute_tick_effect 写入失败: %s", exc)
        conn.rollback()
    return effect
