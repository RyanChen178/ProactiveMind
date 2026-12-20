"""主动推送反馈评分 —— 用户对近期主动推送的跟进程度判定。

机制：

  1. 候选：本轮用户消息之前的近期主动推送（助手消息且带
     proactive 标记），按时间倒序，最多 CANDIDATE_LIMIT 条
  2. 显式引用：用户消息形如"被回复消息 X：【你当前新消息】 Y"时，
     归一化后的 X（不少于 MIN_QUOTE_CHARS 字）是某条候选正文的子串
     → explicit_quote / gold，pa = pua = 1.0
  3. 否则只看最近一条候选，做向量比对：
     P  = 推送正文
     A  = 助手本轮回复
     UA = 用户当前消息 + 助手本轮回复
     pa  = cos(P, A)
     pua = cos(P, UA)
     pua >= 0.62 → topic_follow / high    （pua_high）
     pua >= 0.54 → topic_follow / medium  （pua_medium）
     其余         → no_topic_follow / low （pua_low）
  4. 向量由注入的 embed_batch(texts) 异步提供；没有配置向量服务时
     用 local_embed_batch（本地词袋向量）兜底
  5. lag_seconds：推送发出到用户回复之间的秒数

"""

from __future__ import annotations

import asyncio
import math
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Awaitable, Callable, Sequence

from mind.vector_store import tokenize

# 用户消息中由系统注入的标记，用于拆分"被回复内容"与"当前内容"
QUOTE_MARKER = "【你当前新消息】"
QUOTE_PREFIX = "被回复消息"

# 一轮最多回看的主动推送条数
CANDIDATE_LIMIT = 8
# 引用原文至少要有这么长才认作显式引用
MIN_QUOTE_CHARS = 12
# 跟进程度分级阈值（pua 余弦）
PUA_HIGH_THRESHOLD = 0.62
PUA_MEDIUM_THRESHOLD = 0.54

EmbedBatch = Callable[[list[str]], Awaitable[list[list[float]]]]


@dataclass(frozen=True)
class MessageRow:
    """会话库里的一条消息。"""

    message_id: str
    position: int
    role: str
    content: str
    extra: str | None
    created_at: str


@dataclass(frozen=True)
class QuoteParts:
    """用户消息拆出的引用片段与当前内容。"""

    quoted_text: str | None
    current_text: str


@dataclass(frozen=True)
class FeedbackScore:
    """一条主动推送获得的反馈评分。"""

    proactive: MessageRow
    pa_score: float  # 推送正文 ↔ 助手回复 的余弦
    pua_score: float  # 推送正文 ↔ 用户消息 + 助手回复 的余弦
    matched_by: str  # explicit_quote / recent_pua
    feedback_type: str  # explicit_quote / topic_follow / no_topic_follow
    confidence: str  # gold / high / medium / low
    reason: str
    candidate_count: int
    lag_seconds: int | None


def clean_text(text: str | None, max_chars: int = 1200) -> str:
    """合并空白、去首尾空白、截断。"""
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()[:max_chars]


def normalize_quote_text(text: str | None, max_chars: int = 1200) -> str:
    """引用比对用的归一化：清洗、小写、去 Markdown 标记。"""
    cleaned = clean_text(text, max_chars=max_chars).lower()
    cleaned = re.sub(r"[*_`#>\[\]()]", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def parse_quote_parts(content: str | None) -> QuoteParts:
    """拆分"被回复消息 X：【你当前新消息】 Y"格式。

    没有标记时整条消息都是当前内容。
    """
    if not content or QUOTE_MARKER not in content:
        return QuoteParts(quoted_text=None, current_text=(content or "").strip())

    before, after = content.split(QUOTE_MARKER, 1)
    quoted = before
    if QUOTE_PREFIX in quoted:
        quoted = quoted.split(QUOTE_PREFIX, 1)[1]
    if "：" in quoted:
        quoted = quoted.split("：", 1)[1]
    return QuoteParts(
        quoted_text=clean_text(quoted, max_chars=300) or None,
        current_text=after.strip(),
    )


def is_proactive(extra: str | dict | None) -> bool:
    """一条消息是否由主动推送产生（元数据里的 proactive 标记）。"""
    if not extra:
        return False
    if isinstance(extra, dict):
        return bool(extra.get("proactive"))
    import json

    try:
        payload = json.loads(extra)
    except ValueError:
        return "proactive" in extra and "true" in extra.lower()
    return isinstance(payload, dict) and bool(payload.get("proactive"))


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """两个向量的余弦相似度（按较短维度对齐，任一为零向量返回 0）。"""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def classify_pua(score: float) -> tuple[str, str, str]:
    """pua 余弦 → (feedback_type, confidence, reason)。"""
    if score >= PUA_HIGH_THRESHOLD:
        return "topic_follow", "high", "pua_high"
    if score >= PUA_MEDIUM_THRESHOLD:
        return "topic_follow", "medium", "pua_medium"
    return "no_topic_follow", "low", "pua_low"


def lag_seconds_between(start: str | None, end: str | None) -> int | None:
    """两条消息之间的秒数；时间无法解析返回 None。"""
    if not start or not end:
        return None
    try:
        begin = datetime.fromisoformat(start)
        finish = datetime.fromisoformat(end)
    except ValueError:
        return None
    return int((finish - begin).total_seconds())


def match_quoted(
    candidates: Sequence[MessageRow], quoted_text: str | None
) -> MessageRow | None:
    """引用原文是哪条候选推送的子串（按候选顺序取第一条命中）。"""
    if not quoted_text:
        return None
    needle = normalize_quote_text(quoted_text, max_chars=220)
    if len(needle) < MIN_QUOTE_CHARS:
        return None
    for candidate in candidates:
        haystack = normalize_quote_text(candidate.content, max_chars=3000)
        if needle in haystack:
            return candidate
    return None


async def score_followup(
    *,
    embed_batch: EmbedBatch,
    user: MessageRow,
    assistant: MessageRow,
    candidates: Sequence[MessageRow],
    allow_pua: bool = True,
) -> FeedbackScore | None:
    """给"用户对最近一次主动推送的跟进"打分。

    没有候选推送（本轮之前没推过）返回 None。
    """
    if not candidates:
        return None

    quote = parse_quote_parts(user.content)
    quoted_match = match_quoted(candidates, quote.quoted_text)
    if quoted_match is not None:
        return FeedbackScore(
            proactive=quoted_match,
            pa_score=1.0,
            pua_score=1.0,
            matched_by="explicit_quote",
            feedback_type="explicit_quote",
            confidence="gold",
            reason="explicit_quote",
            candidate_count=len(candidates),
            lag_seconds=lag_seconds_between(quoted_match.created_at, user.created_at),
        )
    if not allow_pua:
        return None

    # 没有显式引用：只跟最近的一条推送比
    target = candidates[0]
    p_text = clean_text(target.content)
    a_text = clean_text(assistant.content)
    ua_text = clean_text(f"{quote.current_text}\n\n{assistant.content}")
    vectors = await embed_batch([p_text, a_text, ua_text])
    pa_score = cosine(vectors[0], vectors[1])
    pua_score = cosine(vectors[0], vectors[2])
    feedback_type, confidence, reason = classify_pua(pua_score)
    return FeedbackScore(
        proactive=target,
        pa_score=pa_score,
        pua_score=pua_score,
        matched_by="recent_pua",
        feedback_type=feedback_type,
        confidence=confidence,
        reason=reason,
        candidate_count=len(candidates),
        lag_seconds=lag_seconds_between(target.created_at, user.created_at),
    )


# ── 向量来源 ───────────────────────────────────────────────────────────────

def _local_tokens(text: str) -> list[str]:
    """本地词袋特征：英文单词 + 中文单字 + 中文相邻双字。"""
    tokens = list(tokenize(text))
    chars = [ch for ch in text if "\u4e00" <= ch <= "\u9fff"]
    tokens.extend(first + second for first, second in zip(chars, chars[1:]))
    return tokens


async def local_embed_batch(texts: list[str]) -> list[list[float]]:
    """不依赖外部服务的本地向量：批内词表的词频向量（L2 归一化）。

    只能捕捉字面重叠；配置了向量服务后应改用语义向量。
    """
    token_lists = [_local_tokens(text) for text in texts]
    vocabulary = sorted({token for tokens in token_lists for token in tokens})
    index = {token: i for i, token in enumerate(vocabulary)}
    vectors: list[list[float]] = []
    for tokens in token_lists:
        vector = [0.0] * len(vocabulary)
        for token in tokens:
            vector[index[token]] += 1.0
        norm = math.sqrt(sum(value * value for value in vector))
        if norm > 0.0:
            vector = [value / norm for value in vector]
        vectors.append(vector)
    return vectors


def embed_batch_for(backend: Any) -> EmbedBatch:
    """把向量后端适配成 embed_batch。

    异步后端（带 _embed_async）直接调用；同步后端丢进线程池执行。
    """
    async_embed = getattr(backend, "_embed_async", None)

    async def embed_batch(texts: list[str]) -> list[list[float]]:
        if async_embed is not None:
            return await async_embed(texts)
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, lambda: [list(v) for v in backend.embed_corpus(list(texts))]
        )

    return embed_batch
