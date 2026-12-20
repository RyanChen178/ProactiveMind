"""情绪模块 —— VAD 状态接入主动链路 prompt 阶段。

设计思想：

  - 每轮 prompt 阶段读取当前 VAD 情绪状态（时间衰减后的快照），
    计算两个输出写入 frame.slots：
      1. proactive:prompt:system_bottom:emotion
         —— 附加到系统提示词底部的语气区块
         （当前 VAD + 语气约束 + 发送克制程度）
      2. proactive:effect:emotion
         —— 效应审计 dict（阈值调整量 + metadata：VAD 三维 /
            基准与生效阈值 / 语气标签 / 预期效果）
  - 阈值调整：支配感高小幅降门槛（更愿意推），支配感低升门槛
    （少打扰）；唤醒度由用户在线能量推导
  - 输入全部来自初始槽位：
      proactive:base_judge_send_threshold  基准发送阈值（缺省 0.60）
      proactive:last_user_at                会话心跳（算在线能量）
      proactive:session_key                 会话键
  - 情绪数据库不可用（连接失败等）→ 静默跳过，不阻断管线

复用 mind.emotion_state 的 compute_tick_effect。

"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from initiative.energy import compute_energy
from initiative.proactive_frame import ProactiveFrame
from mind.emotion_state import compute_tick_effect, open_db

logger = logging.getLogger(__name__)

SLOT_PROMPT_SECTION = "proactive:prompt:system_bottom:emotion"
SLOT_EFFECT = "proactive:effect:emotion"
SLOT_BASE_THRESHOLD = "proactive:base_judge_send_threshold"
SLOT_LAST_USER_AT = "proactive:last_user_at"
SLOT_SESSION_KEY = "proactive:session_key"

DEFAULT_BASE_THRESHOLD = 0.60

class EmotionPromptModule:
    """prompt 阶段：VAD 情绪 → 语气区块 + 阈值调整效应。"""

    slot = "proactive.prompt.emotion"
    phase = "proactive.prompt"

    def __init__(self, db_path: Path) -> None:
        self._db_path = Path(db_path)

    async def run(self, frame: ProactiveFrame) -> ProactiveFrame:
        section, effect = self.build(frame)
        if section:
            frame.slots[SLOT_PROMPT_SECTION] = section
        if effect is not None:
            frame.slots[SLOT_EFFECT] = effect
        return frame

    def build(
        self, frame: ProactiveFrame
    ) -> tuple[str, dict[str, Any] | None]:
        """读取情绪状态并计算 (语气区块, 效应 dict)。

        数据库不可用或任何异常 → ("", None) 静默跳过。
        """
        try:
            conn = open_db(self._db_path)
        except Exception as exc:
            logger.warning("[emotion] 情绪库打开失败，跳过: %s", exc)
            return "", None

        try:
            effect = compute_tick_effect(
                conn,
                tick_id=f"frame:{frame.input.started_at.isoformat()}",
                session_key=str(
                    frame.slots.get(SLOT_SESSION_KEY)
                    or frame.input.session_key
                ),
                base_threshold=_read_threshold(frame),
                energy=compute_energy(
                    frame.slots.get(SLOT_LAST_USER_AT),
                    frame.input.started_at,
                ),
                now=frame.input.started_at,
            )
        except Exception as exc:
            logger.warning("[emotion] 效应计算失败，跳过: %s", exc)
            return "", None
        finally:
            try:
                conn.close()
            except Exception:
                pass

        return effect.prompt_section, effect.as_effect_dict()

def _read_threshold(frame: ProactiveFrame) -> float:
    """从 frame.slots 读基准阈值（缺省 0.60），越界裁到 [0, 1]。"""
    raw = frame.slots.get(SLOT_BASE_THRESHOLD)
    if raw is None:
        return DEFAULT_BASE_THRESHOLD
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_BASE_THRESHOLD
    return max(0.0, min(1.0, value))
