"""反馈系统测试：scorer + db + stats 三件套。"""

from __future__ import annotations

import math
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from mind.feedback_db import (
    FeedbackEvent,
    avg_metric_by_type,
    delete_session_events,
    event_count_by_type,
    events_for_proactive,
    insert_feedback,
    list_session_events,
    open_db,
)
from mind.feedback_scorer import (
    CANDIDATE_LIMIT,
    MIN_QUOTE_CHARS,
    PUA_HIGH_THRESHOLD,
    PUA_MEDIUM_THRESHOLD,
    MessageRow,
    classify_pua,
    clean_text,
    cosine,
    embed_batch_for,
    is_proactive,
    lag_seconds_between,
    local_embed_batch,
    match_quoted,
    normalize_quote_text,
    parse_quote_parts,
    score_followup,
)
from mind.feedback_stats import FeedbackReporter

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
PUSH = "今晚 NAVI 在决赛里完成逆转成功夺冠"


def _row(
    message_id: str,
    content: str,
    *,
    role: str = "assistant",
    position: int = 1,
    proactive: bool = False,
    created_at: datetime | None = None,
) -> MessageRow:
    return MessageRow(
        message_id=message_id,
        position=position,
        role=role,
        content=content,
        extra='{"proactive": true}' if proactive else None,
        created_at=(created_at or T0).isoformat(),
    )


class CleanTextTest(unittest.TestCase):
    def test_collapses_whitespace(self) -> None:
        self.assertEqual(clean_text("  a  b\nc\t"), "a b c")

    def test_truncates(self) -> None:
        self.assertEqual(len(clean_text("x" * 100, max_chars=10)), 10)

    def test_handles_empty(self) -> None:
        self.assertEqual(clean_text(""), "")
        self.assertEqual(clean_text(None), "")


class NormalizeTest(unittest.TestCase):
    def test_strips_markdown(self) -> None:
        text = "Hello **World** _test_ [link](http://e.com)"
        out = normalize_quote_text(text)
        for mark in ("**", "_", "[", "]", "(", ")"):
            self.assertNotIn(mark, out)

    def test_lowercase(self) -> None:
        self.assertEqual(normalize_quote_text("ABC"), "abc")


class ParseQuoteTest(unittest.TestCase):
    def test_with_marker(self) -> None:
        content = "被回复消息 m1：今天天气真好【你当前新消息】谢谢!"
        parts = parse_quote_parts(content)
        self.assertEqual(parts.quoted_text, "今天天气真好")
        self.assertEqual(parts.current_text, "谢谢!")

    def test_without_marker(self) -> None:
        parts = parse_quote_parts("只是一条普通消息")
        self.assertIsNone(parts.quoted_text)
        self.assertEqual(parts.current_text, "只是一条普通消息")

    def test_empty(self) -> None:
        parts = parse_quote_parts("")
        self.assertIsNone(parts.quoted_text)
        self.assertEqual(parts.current_text, "")


class IsProactiveTest(unittest.TestCase):
    def test_dict(self) -> None:
        self.assertTrue(is_proactive({"proactive": True}))
        self.assertFalse(is_proactive({"proactive": False}))
        self.assertFalse(is_proactive({"foo": "bar"}))

    def test_json_string(self) -> None:
        self.assertTrue(is_proactive('{"proactive": true}'))
        self.assertFalse(is_proactive('{"proactive": false}'))

    def test_non_json_string_heuristic(self) -> None:
        self.assertTrue(is_proactive("proactive=True"))
        self.assertFalse(is_proactive("something else"))

    def test_empty(self) -> None:
        self.assertFalse(is_proactive(None))
        self.assertFalse(is_proactive(""))


class CosineTest(unittest.TestCase):
    def test_identical_is_one(self) -> None:
        self.assertAlmostEqual(cosine([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), 1.0)

    def test_orthogonal_is_zero(self) -> None:
        self.assertAlmostEqual(cosine([1.0, 0.0], [0.0, 1.0]), 0.0)

    def test_zero_vector_is_zero(self) -> None:
        self.assertEqual(cosine([0.0, 0.0], [1.0, 1.0]), 0.0)

    def test_dimension_mismatch_uses_shorter_for_dot(self) -> None:
        """点积按较短维度对齐，模长按各自全长计算。"""
        self.assertAlmostEqual(
            cosine([1.0, 0.0, 9.0], [1.0, 0.0]), 1 / math.sqrt(82.0), places=6
        )


class ClassifyPuaTest(unittest.TestCase):
    def test_high(self) -> None:
        self.assertEqual(
            classify_pua(0.70), ("topic_follow", "high", "pua_high")
        )
        self.assertEqual(
            classify_pua(PUA_HIGH_THRESHOLD),
            ("topic_follow", "high", "pua_high"),
        )

    def test_medium(self) -> None:
        self.assertEqual(
            classify_pua(PUA_HIGH_THRESHOLD - 0.001),
            ("topic_follow", "medium", "pua_medium"),
        )
        self.assertEqual(
            classify_pua(PUA_MEDIUM_THRESHOLD),
            ("topic_follow", "medium", "pua_medium"),
        )

    def test_low(self) -> None:
        self.assertEqual(
            classify_pua(PUA_MEDIUM_THRESHOLD - 0.001),
            ("no_topic_follow", "low", "pua_low"),
        )
        self.assertEqual(classify_pua(0.0), ("no_topic_follow", "low", "pua_low"))


class LagTest(unittest.TestCase):
    def test_seconds_between(self) -> None:
        end = (T0 + timedelta(seconds=30)).isoformat()
        self.assertEqual(lag_seconds_between(T0.isoformat(), end), 30)

    def test_missing_or_bad(self) -> None:
        self.assertIsNone(lag_seconds_between(None, T0.isoformat()))
        self.assertIsNone(lag_seconds_between("not-a-time", T0.isoformat()))


class MatchQuotedTest(unittest.TestCase):
    def test_substring_match(self) -> None:
        candidates = [
            _row("p0", "无关的旧推送"),
            _row("p1", f"早报：{PUSH}，详情见链接"),
        ]
        self.assertEqual(match_quoted(candidates, PUSH).message_id, "p1")

    def test_too_short_never_matches(self) -> None:
        short = "NAVI 夺冠了"   # 不足 MIN_QUOTE_CHARS
        self.assertLess(len(normalize_quote_text(short)), MIN_QUOTE_CHARS)
        candidates = [_row("p1", f"早报：{short}，详情")]
        self.assertIsNone(match_quoted(candidates, short))

    def test_markdown_ignored(self) -> None:
        candidates = [_row("p1", f"**{PUSH}**")]
        self.assertEqual(match_quoted(candidates, PUSH).message_id, "p1")

    def test_none_quoted(self) -> None:
        self.assertIsNone(match_quoted([_row("p1", PUSH)], None))


def _vectors_for(pa: float, pua: float):
    """构造 P=[1,0]，使 cos(P,A)=pa、cos(P,UA)=pua 的向量组。"""
    def unit(x: float) -> list[float]:
        return [x, math.sqrt(max(0.0, 1.0 - x * x))]

    captured: list[list[str]] = []

    async def embed_batch(texts: list[str]) -> list[list[float]]:
        captured.append(list(texts))
        return [[1.0, 0.0], unit(pa), unit(pua)]

    return embed_batch, captured


class ScoreFollowupTest(unittest.IsolatedAsyncioTestCase):
    def _user(self, content: str) -> MessageRow:
        return _row(
            "u1", content, role="user", position=10,
            created_at=T0 + timedelta(minutes=5),
        )

    def _assistant(self, content: str = "这是助手的回复") -> MessageRow:
        return _row("a1", content, position=11, created_at=T0 + timedelta(minutes=6))

    async def test_no_candidates_returns_none(self) -> None:
        embed, _ = _vectors_for(0.9, 0.9)
        self.assertIsNone(await score_followup(
            embed_batch=embed, user=self._user("你好"),
            assistant=self._assistant(), candidates=[],
        ))

    async def test_explicit_quote_is_gold(self) -> None:
        candidates = [
            _row("p9", "更晚的一条推送", position=8, proactive=True),
            _row("p1", f"早报：{PUSH}", position=5, proactive=True),
        ]
        user = self._user(f"被回复消息 m1：{PUSH}【你当前新消息】太精彩了！")
        embed, calls = _vectors_for(0.9, 0.9)
        score = await score_followup(
            embed_batch=embed, user=user, assistant=self._assistant(),
            candidates=candidates,
        )
        self.assertEqual(score.feedback_type, "explicit_quote")
        self.assertEqual(score.confidence, "gold")
        self.assertEqual(score.matched_by, "explicit_quote")
        self.assertEqual(score.reason, "explicit_quote")
        self.assertEqual((score.pa_score, score.pua_score), (1.0, 1.0))
        self.assertEqual(score.proactive.message_id, "p1")   # 命中的那条，不是最近的
        self.assertEqual(score.candidate_count, 2)
        self.assertEqual(score.lag_seconds, 5 * 60)
        self.assertEqual(calls, [])   # 显式引用不需要向量

    async def test_short_quote_falls_back_to_vectors(self) -> None:
        candidates = [_row("p1", "NAVI 夺冠了", proactive=True)]
        user = self._user("被回复消息 x：NAVI 夺冠了【你当前新消息】帅")
        embed, calls = _vectors_for(0.5, 0.7)
        score = await score_followup(
            embed_batch=embed, user=user, assistant=self._assistant(),
            candidates=candidates,
        )
        self.assertEqual(score.matched_by, "recent_pua")
        self.assertEqual(len(calls), 1)

    async def test_allow_pua_false_without_quote(self) -> None:
        embed, _ = _vectors_for(0.5, 0.9)
        self.assertIsNone(await score_followup(
            embed_batch=embed, user=self._user("随便聊聊"),
            assistant=self._assistant(),
            candidates=[_row("p1", "推送", proactive=True)],
            allow_pua=False,
        ))

    async def test_pua_high(self) -> None:
        embed, _ = _vectors_for(0.5, 0.70)
        score = await score_followup(
            embed_batch=embed, user=self._user("接着聊"),
            assistant=self._assistant(),
            candidates=[_row("p1", "推送", proactive=True)],
        )
        self.assertEqual(score.feedback_type, "topic_follow")
        self.assertEqual(score.confidence, "high")
        self.assertEqual(score.reason, "pua_high")
        self.assertEqual(score.matched_by, "recent_pua")
        self.assertAlmostEqual(score.pa_score, 0.5, places=6)
        self.assertAlmostEqual(score.pua_score, 0.70, places=6)

    async def test_pua_medium(self) -> None:
        embed, _ = _vectors_for(0.5, 0.56)
        score = await score_followup(
            embed_batch=embed, user=self._user("嗯"),
            assistant=self._assistant(),
            candidates=[_row("p1", "推送", proactive=True)],
        )
        self.assertEqual(score.feedback_type, "topic_follow")
        self.assertEqual(score.confidence, "medium")
        self.assertEqual(score.reason, "pua_medium")

    async def test_pua_low(self) -> None:
        embed, _ = _vectors_for(0.1, 0.10)
        score = await score_followup(
            embed_batch=embed, user=self._user("换个话题"),
            assistant=self._assistant("好的，聊点别的"),
            candidates=[_row("p1", "推送", proactive=True)],
        )
        self.assertEqual(score.feedback_type, "no_topic_follow")
        self.assertEqual(score.confidence, "low")
        self.assertEqual(score.reason, "pua_low")

    async def test_only_latest_candidate_is_scored(self) -> None:
        candidates = [
            _row("p9", "最近的推送", position=9, proactive=True),
            _row("p1", "更早的推送", position=5, proactive=True),
        ]
        embed, _ = _vectors_for(0.5, 0.9)
        score = await score_followup(
            embed_batch=embed, user=self._user("回复"),
            assistant=self._assistant(), candidates=candidates,
        )
        self.assertEqual(score.proactive.message_id, "p9")
        self.assertEqual(score.candidate_count, 2)

    async def test_embeds_three_texts_in_order(self) -> None:
        embed, calls = _vectors_for(0.5, 0.9)
        await score_followup(
            embed_batch=embed,
            user=self._user("  用户\n当前内容 "),
            assistant=self._assistant(" 助手回复 "),
            candidates=[_row("p1", " 推送正文 ", proactive=True)],
        )
        # 第三段 = 用户当前内容 + 助手回复（空白被合并）
        self.assertEqual(
            calls[0], ["推送正文", "助手回复", "用户 当前内容 助手回复"]
        )

    def test_candidate_limit_constant(self) -> None:
        self.assertEqual(CANDIDATE_LIMIT, 8)


class LocalEmbedBatchTest(unittest.IsolatedAsyncioTestCase):
    async def test_identical_texts_cosine_one(self) -> None:
        vectors = await local_embed_batch(["NAVI 夺冠了", "NAVI 夺冠了"])
        self.assertAlmostEqual(cosine(vectors[0], vectors[1]), 1.0)

    async def test_disjoint_texts_cosine_zero(self) -> None:
        vectors = await local_embed_batch(["北京天气晴朗", "python typing"])
        self.assertAlmostEqual(cosine(vectors[0], vectors[1]), 0.0)

    async def test_topic_overlap_is_positive(self) -> None:
        vectors = await local_embed_batch(["NAVI 夺冠", "NAVI 夺得了冠军"])
        self.assertGreater(cosine(vectors[0], vectors[1]), 0.3)

    async def test_vectors_normalized(self) -> None:
        vectors = await local_embed_batch(["一二三", "三二一"])
        for vector in vectors:
            self.assertAlmostEqual(
                math.sqrt(sum(value * value for value in vector)), 1.0
            )

    async def test_empty_text_gives_zero_vector(self) -> None:
        vectors = await local_embed_batch(["有内容", ""])
        self.assertEqual(cosine(vectors[0], vectors[1]), 0.0)


class EmbedBatchForTest(unittest.IsolatedAsyncioTestCase):
    async def test_async_backend(self) -> None:
        class AsyncBackend:
            async def _embed_async(self, texts):
                return [[1.0] for _ in texts]

        self.assertEqual(
            await embed_batch_for(AsyncBackend())(["a", "b"]), [[1.0], [1.0]]
        )

    async def test_sync_backend_runs_in_executor(self) -> None:
        class SyncBackend:
            def embed_corpus(self, texts):
                return [[0.5] for _ in texts]

        self.assertEqual(await embed_batch_for(SyncBackend())(["a"]), [[0.5]])


class FeedbackDbTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.conn = open_db(Path(self._tmp.name) / "fb.db")

    def tearDown(self) -> None:
        self.conn.close()
        self._tmp.cleanup()

    def _event(
        self, *, session="s1", user_id="u1", proactive_id="p1",
        ft="explicit_quote", confidence="gold",
    ):
        return FeedbackEvent(
            session_key=session,
            user_message_id=user_id,
            assistant_message_id="a1",
            proactive_message_id=proactive_id,
            feedback_type=ft,
            confidence=confidence,
            pa_score=0.9,
            pua_score=0.9,
            lag_seconds=5,
            candidate_count=2,
            matched_by="explicit_quote",
            reason="test",
        )

    def test_insert_and_readback(self) -> None:
        insert_feedback(self.conn, self._event())
        rows = list_session_events(self.conn, "s1")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["feedback_type"], "explicit_quote")
        self.assertEqual(rows[0]["confidence"], "gold")
        self.assertEqual(rows[0]["session_key"], "s1")

    def test_insert_returns_rowid(self) -> None:
        first = insert_feedback(self.conn, self._event())
        second = insert_feedback(self.conn, self._event(user_id="u2"))
        self.assertGreater(second, first)

    def test_null_scores_allowed(self) -> None:
        event = FeedbackEvent(
            session_key="s1", user_message_id="u9", assistant_message_id="a9",
            proactive_message_id="p1", feedback_type="unscored",
            confidence="low", pa_score=None, pua_score=None,
            lag_seconds=None, candidate_count=1, matched_by="recent_pua",
            reason="scoring_failed",
        )
        insert_feedback(self.conn, event)
        row = list_session_events(self.conn, "s1")[0]
        self.assertIsNone(row["pa_score"])
        self.assertEqual(row["feedback_type"], "unscored")

    def test_same_user_message_replaces(self) -> None:
        insert_feedback(self.conn, self._event(ft="explicit_quote"))
        insert_feedback(
            self.conn, self._event(ft="topic_follow", confidence="medium")
        )
        rows = list_session_events(self.conn, "s1")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["feedback_type"], "topic_follow")

    def test_events_for_proactive(self) -> None:
        insert_feedback(self.conn, self._event(user_id="u1", proactive_id="px"))
        insert_feedback(self.conn, self._event(user_id="u2", proactive_id="px"))
        rows = events_for_proactive(self.conn, "px")
        self.assertEqual(len(rows), 2)

    def test_event_count_by_type(self) -> None:
        insert_feedback(self.conn, self._event(user_id="u1", ft="explicit_quote"))
        insert_feedback(self.conn, self._event(user_id="u2", ft="topic_follow"))
        insert_feedback(self.conn, self._event(user_id="u3", ft="no_topic_follow"))
        counts = event_count_by_type(self.conn)
        self.assertEqual(counts["explicit_quote"], 1)
        self.assertEqual(counts["topic_follow"], 1)
        self.assertEqual(counts["no_topic_follow"], 1)

    def test_delete_session(self) -> None:
        insert_feedback(self.conn, self._event(session="s1", user_id="u1"))
        insert_feedback(self.conn, self._event(session="s2", user_id="u2"))
        n = delete_session_events(self.conn, "s1")
        self.assertEqual(n, 1)
        self.assertEqual(len(list_session_events(self.conn, "s1")), 0)
        self.assertEqual(len(list_session_events(self.conn, "s2")), 1)

    def test_avg_metric_by_type(self) -> None:
        insert_feedback(self.conn, self._event(user_id="u1", ft="explicit_quote"))
        insert_feedback(self.conn, self._event(user_id="u2", ft="explicit_quote"))
        insert_feedback(self.conn, self._event(user_id="u3", ft="topic_follow"))
        avgs = avg_metric_by_type(self.conn, "pa_score")
        self.assertAlmostEqual(avgs["explicit_quote"], 0.9, places=4)

    def test_avg_metric_invalid_raises(self) -> None:
        with self.assertRaises(ValueError):
            avg_metric_by_type(self.conn, "invalid_metric")


class FeedbackReporterTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.reporter = FeedbackReporter.open(Path(self._tmp.name) / "fb.db")
        self.conn = self.reporter._conn

    def tearDown(self) -> None:
        self.reporter.close()
        self._tmp.cleanup()

    def _event(self, session, user_id, ft, confidence, pa, pua, lag):
        return FeedbackEvent(
            session_key=session,
            user_message_id=user_id,
            assistant_message_id=f"a-{user_id}",
            proactive_message_id="p1",
            feedback_type=ft,
            confidence=confidence,
            pa_score=pa,
            pua_score=pua,
            lag_seconds=lag,
            candidate_count=1,
            matched_by="recent_pua",
            reason="test",
        )

    def _seed(self) -> None:
        insert_feedback(self.conn, self._event("s1", "u1", "explicit_quote", "gold", 1.0, 1.0, 5))
        insert_feedback(self.conn, self._event("s1", "u2", "topic_follow", "high", 0.5, 0.7, 10))
        insert_feedback(self.conn, self._event("s2", "u3", "no_topic_follow", "low", 0.1, 0.1, 20))

    def test_summary_aggregates(self) -> None:
        self._seed()
        s = self.reporter.summary()
        self.assertEqual(s.total_events, 3)
        self.assertEqual(s.by_type["explicit_quote"], 1)
        self.assertEqual(s.by_type["topic_follow"], 1)
        self.assertEqual(s.by_type["no_topic_follow"], 1)
        self.assertEqual(s.sessions["s1"], 2)
        self.assertEqual(s.sessions["s2"], 1)

    def test_engagement_rate(self) -> None:
        self._seed()
        s = self.reporter.summary()
        self.assertAlmostEqual(s.engagement_rate(), 2 / 3, places=4)

    def test_deflection_rate(self) -> None:
        self._seed()
        s = self.reporter.summary()
        self.assertAlmostEqual(s.deflection_rate(), 1 / 3, places=4)

    def test_session_summary(self) -> None:
        self._seed()
        ss = self.reporter.session_summary("s1")
        self.assertEqual(ss["event_count"], 2)
        self.assertEqual(ss["by_type"]["explicit_quote"], 1)

    def test_empty_summary(self) -> None:
        s = self.reporter.summary()
        self.assertEqual(s.total_events, 0)
        self.assertEqual(s.engagement_rate(), 0.0)
        self.assertEqual(s.deflection_rate(), 0.0)


if __name__ == "__main__":
    unittest.main()
