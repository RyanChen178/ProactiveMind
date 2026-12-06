"""主动推送出站文本规范化 —— 修复被转义污染的换行。

背景：LLM 偶尔会把真实换行输出成字面 "\\n" / "\\r\\n" 转义序列，
直接推送给用户会出现难看的一整行。发送前统一走本模块清洗。

策略：
  1. 真实换行统一：CRLF / 孤立 CR 归一为 LF
  2. 字面转义解码（保守启发式，仅在转义明显占主导时触发）：
      - 出现字面 "\\n\\n" 或 "\\r\\n"（成段换行的强信号）→ 解码
      - 或转义次数 >= 2 且多于真实换行 → 解码
      - 单个孤立转义保留原样（可能是正文里的合法反斜杠内容）
"""

from __future__ import annotations

import re

# 未被二次转义的孤立换行转义（前面不是反斜杠）
_ESCAPED_BREAK_RE = re.compile(r"(?<!\\)\\[nr]")
# 成对出现的换行转义：\r\n / \n\r 字面形式
_ESCAPED_PAIR_RE = re.compile(r"(?<!\\)\\(?:r\\n|n\\r)")


def normalize_outbound_text(text: str) -> str:
    """规范化出站文本：统一换行 + 按需解码字面转义。"""
    if not text:
        return text
    # 1) 真实换行统一为 LF
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    # 2) 判断是否需要解码字面转义
    if not _should_decode_escapes(normalized):
        return normalized
    # 成对转义 collapsing 为单个换行，再处理单个转义
    normalized = _ESCAPED_PAIR_RE.sub("\n", normalized)
    normalized = _ESCAPED_BREAK_RE.sub("\n", normalized)
    return normalized


def _should_decode_escapes(text: str) -> bool:
    """保守启发式：转义信号明显占主导才解码。"""
    escaped_count = len(_ESCAPED_BREAK_RE.findall(text))
    if escaped_count == 0:
        return False
    # 成段转义是强信号
    if "\\n\\n" in text or "\\r\\n" in text:
        return True
    # 多次转义且超过真实换行数 → 大概率是输出污染
    return escaped_count >= 2 and escaped_count > text.count("\n")
