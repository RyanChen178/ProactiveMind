"""数据源确认测试：按结局生成确认计划 + 投递模块执行。"""

from __future__ import annotations

import unittest
from unittest.mock import AsyncMock

from initiative.proactive_deliver import ProactiveDeliverModule, ProactiveDeliverer
from initiative.proactive_frame import new_frame
from initiative.proactive_resolve import (
    CITED_ACK_TTL_HOURS,
    DISCARDED_ACK_TTL_HOURS,
    OUTCOME_POST_GUARD,
    OUTCOME_SEND_FAILED,
    OUTCOME_SKIP,
    OUTCOME_SUCCESS,
    POST_GUARD_ACK_TTL_HOURS,
    UNCITED_ACK_TTL_HOURS,
    ack_outcome_for,
    alert_fallback_ttl_for,
    execute_ack_plan,
    plan_acks,
)
from initiative.proactive_tick_context import AgentTickContext


def _ctx(
    *,
    alerts=(),
    contents=(),
    cited=(),
    interesting=(),
    discarded=(),
) -> AgentTickContext:
    ctx = AgentTickContext(session_key="s1")
    ctx.mark_alerts_prefetched([
        {"ack_server": "alarm", "event_id": item} for item in alerts
    ])
    ctx.mark_contents_prefetched(
        [{"ack_server": "feed", "event_id": item} for item in contents],
        {f"feed:{item}": "" for item in contents},
    )
    ctx.cited_item_ids = list(cited)
    ctx.interesting_item_ids = set(interesting)
    ctx.discarded_item_ids = set(discarded)
    return ctx


FULL = dict(
    alerts=("a1", "a2"),
    contents=("c1", "c2", "c3", "c4"),
    cited=("feed:c1", "alarm:a1"),
    interesting=("feed:c2",),
    discarded=("feed:c3", "feed:c4"),
)


class AckOutcomeTest(unittest.TestCase):
    def test_send_delivered_is_success(self) -> None:
        self.assertEqual(
            ack_outcome_for(decision="send", delivered=True), OUTCOME_SUCCESS
        )

    def test_send_failed(self) -> None:
        self.assertEqual(
            ack_outcome_for(decision="send", delivered=False),
            OUTCOME_SEND_FAILED,
        )

    def test_skip_by_dedupe_is_post_guard(self) -> None:
        self.assertEqual(
            ack_outcome_for(decision="skip", delivered=False,
                            decision_reason="delivery_dedupe"),
            OUTCOME_POST_GUARD,
        )
        self.assertEqual(
            ack_outcome_for(decision="skip", delivered=False,
                            decision_reason="message_dedupe"),
            OUTCOME_POST_GUARD,
        )

    def test_plain_skip(self) -> None:
        self.assertEqual(
            ack_outcome_for(decision="skip", delivered=False,
                            decision_reason="no_content"),
            OUTCOME_SKIP,
        )


class PlanAcksTest(unittest.TestCase):
    def test_skip_only_discarded(self) -> None:
        plan = plan_acks(_ctx(**FULL), OUTCOME_SKIP)
        self.assertEqual(
            plan,
            [("feed:c3", DISCARDED_ACK_TTL_HOURS),
             ("feed:c4", DISCARDED_ACK_TTL_HOURS)],
        )

    def test_send_failed_same_as_skip(self) -> None:
        self.assertEqual(
            plan_acks(_ctx(**FULL), OUTCOME_SEND_FAILED),
            plan_acks(_ctx(**FULL), OUTCOME_SKIP),
        )

    def test_success(self) -> None:
        plan = plan_acks(_ctx(**FULL), OUTCOME_SUCCESS)
        self.assertEqual(plan, [
            ("feed:c1", CITED_ACK_TTL_HOURS),      # 被引用的内容
            ("alarm:a1", None),                    # 被引用的告警 → 告警通道
            ("feed:c2", UNCITED_ACK_TTL_HOURS),    # 感兴趣但未引用
            ("feed:c3", DISCARDED_ACK_TTL_HOURS),
            ("feed:c4", DISCARDED_ACK_TTL_HOURS),
        ])
        # 未被引用的告警 a2 不确认：留给后面的轮次
        self.assertNotIn("alarm:a2", [key for key, _ in plan])

    def test_post_guard(self) -> None:
        plan = plan_acks(_ctx(**FULL), OUTCOME_POST_GUARD)
        self.assertEqual(plan, [
            ("feed:c1", POST_GUARD_ACK_TTL_HOURS),  # 被引用的内容
            ("alarm:a1", None),                     # 被引用的告警
            ("alarm:a2", None),                     # 未被引用的告警也确认
            ("feed:c2", POST_GUARD_ACK_TTL_HOURS),
            ("feed:c3", DISCARDED_ACK_TTL_HOURS),
            ("feed:c4", DISCARDED_ACK_TTL_HOURS),
        ])

    def test_discarded_wins_over_interesting(self) -> None:
        plan = plan_acks(
            _ctx(contents=("c1",), cited=("feed:c1",),
                 interesting=("feed:c1",), discarded=("feed:c1",)),
            OUTCOME_SUCCESS,
        )
        self.assertEqual(plan, [("feed:c1", CITED_ACK_TTL_HOURS)])

    def test_empty_context_gives_empty_plan(self) -> None:
        for outcome in (OUTCOME_SKIP, OUTCOME_POST_GUARD,
                        OUTCOME_SUCCESS, OUTCOME_SEND_FAILED):
            self.assertEqual(plan_acks(_ctx(), outcome), [])

    def test_plan_is_deterministic(self) -> None:
        first = plan_acks(_ctx(**FULL), OUTCOME_SUCCESS)
        second = plan_acks(_ctx(**FULL), OUTCOME_SUCCESS)
        self.assertEqual(first, second)
        keys = [key for key, _ in first]
        self.assertEqual(len(keys), len(set(keys)))


class ExecuteAckPlanTest(unittest.IsolatedAsyncioTestCase):
    async def test_no_ack_fn_executes_nothing(self) -> None:
        ack = AsyncMock()
        executed = await execute_ack_plan(
            [("feed:c1", 168)], None, ack,
        )
        self.assertEqual(executed, [])
        ack.assert_not_called()

    async def test_routes_alerts_to_alert_channel(self) -> None:
        ack = AsyncMock()
        alert_ack = AsyncMock()
        executed = await execute_ack_plan(
            [("feed:c1", 168), ("alarm:a1", None)], ack, alert_ack,
        )
        ack.assert_called_once_with("feed:c1", 168)
        alert_ack.assert_called_once_with("alarm:a1")
        self.assertEqual(executed, [("feed:c1", 168), ("alarm:a1", None)])

    async def test_alert_without_channel_falls_back_to_ack(self) -> None:
        ack = AsyncMock()
        executed = await execute_ack_plan(
            [("alarm:a1", None)], ack, None, alert_fallback_ttl=168,
        )
        ack.assert_called_once_with("alarm:a1", 168)
        self.assertEqual(executed, [("alarm:a1", 168)])

    async def test_fallback_ttl_by_outcome(self) -> None:
        self.assertEqual(alert_fallback_ttl_for(OUTCOME_SUCCESS), 168)
        self.assertEqual(alert_fallback_ttl_for(OUTCOME_POST_GUARD), 24)
        self.assertEqual(alert_fallback_ttl_for(OUTCOME_SKIP), 24)

    async def test_single_failure_does_not_stop_rest(self) -> None:
        calls: list[tuple[str, int]] = []

        async def ack(key: str, ttl: int) -> None:
            calls.append((key, ttl))
            if key == "feed:c1":
                raise RuntimeError("远端超时")

        executed = await execute_ack_plan(
            [("feed:c1", 168), ("feed:c2", 24)], ack,
        )
        self.assertEqual(calls, [("feed:c1", 168), ("feed:c2", 24)])
        self.assertEqual(executed, [("feed:c2", 24)])

    async def test_empty_plan(self) -> None:
        ack = AsyncMock()
        self.assertEqual(await execute_ack_plan([], ack), [])
        ack.assert_not_called()


def _deliver_module(**kwargs) -> ProactiveDeliverModule:
    return ProactiveDeliverModule(
        ProactiveDeliverer(session_key="s1", send_fn=None, state_store=None),
        **kwargs,
    )


class DeliverModuleAckTest(unittest.IsolatedAsyncioTestCase):
    def _frame(self, ctx: AgentTickContext, **slots) -> object:
        frame = new_frame("s1", slots)
        frame.slots["tick_ctx"] = ctx
        return frame

    async def test_skip_path_acks_discarded(self) -> None:
        ack = AsyncMock()
        ctx = _ctx_contents()
        frame = self._frame(ctx, decision="skip", decision_reason="no_content")
        await _deliver_module(ack_fn=ack).run(frame)
        ack.assert_called_once_with("feed:c2", DISCARDED_ACK_TTL_HOURS)
        self.assertEqual(
            frame.slots["acks"],
            [{"key": "feed:c2", "ttl_hours": DISCARDED_ACK_TTL_HOURS}],
        )

    async def test_dedupe_path_acks_post_guard(self) -> None:
        ack = AsyncMock()
        alert_ack = AsyncMock()
        ctx = _ctx_contents()
        frame = self._frame(
            ctx, decision="skip", decision_reason="delivery_dedupe",
        )
        await _deliver_module(ack_fn=ack, alert_ack_fn=alert_ack).run(frame)
        # 被引用的告警与未被引用的告警都走告警通道；内容按结局分档
        alert_ack.assert_any_call("alarm:a1")
        alert_ack.assert_any_call("alarm:a2")
        ack.assert_any_call("feed:c1", POST_GUARD_ACK_TTL_HOURS)
        ack.assert_any_call("feed:c2", DISCARDED_ACK_TTL_HOURS)
        self.assertEqual(len(frame.slots["acks"]), 4)

    async def test_success_path(self) -> None:
        ack = AsyncMock()
        alert_ack = AsyncMock()

        async def send(message: str) -> bool:
            return True

        ctx = _ctx_contents()
        frame = self._frame(
            ctx, decision="send", draft_message="推送", delivery_key="k1",
        )
        module = ProactiveDeliverModule(
            ProactiveDeliverer(session_key="s1", send_fn=send, state_store=None),
            ack_fn=ack, alert_ack_fn=alert_ack,
        )
        await module.run(frame)
        ack.assert_any_call("feed:c1", CITED_ACK_TTL_HOURS)
        ack.assert_any_call("feed:c2", DISCARDED_ACK_TTL_HOURS)
        alert_ack.assert_called_once_with("alarm:a1")   # a2 不确认
        self.assertEqual(
            frame.slots["acks"],
            [
                {"key": "feed:c1", "ttl_hours": CITED_ACK_TTL_HOURS},
                {"key": "alarm:a1", "ttl_hours": None},
                {"key": "feed:c2", "ttl_hours": DISCARDED_ACK_TTL_HOURS},
            ],
        )

    async def test_send_failure_acks_discarded(self) -> None:
        ack = AsyncMock()

        async def failing_send(message: str) -> bool:
            return False

        ctx = _ctx_contents()
        ctx.discarded_item_ids = {"feed:c9"}
        frame = self._frame(
            ctx, decision="send", draft_message="推送", delivery_key="k1",
        )
        module = ProactiveDeliverModule(
            ProactiveDeliverer(
                session_key="s1", send_fn=failing_send, state_store=None,
            ),
            ack_fn=ack,
        )
        await module.run(frame)
        ack.assert_called_once_with("feed:c9", DISCARDED_ACK_TTL_HOURS)

    async def test_without_ack_fn_no_acks_recorded(self) -> None:
        ctx = _ctx_contents()
        frame = self._frame(ctx, decision="skip", decision_reason="no_content")
        await _deliver_module().run(frame)
        self.assertEqual(frame.slots["acks"], [])


def _ctx_contents() -> AgentTickContext:
    ctx = AgentTickContext(session_key="s1")
    ctx.mark_alerts_prefetched([
        {"ack_server": "alarm", "event_id": "a1"},
        {"ack_server": "alarm", "event_id": "a2"},
    ])
    ctx.mark_contents_prefetched(
        [{"ack_server": "feed", "event_id": "c1"},
         {"ack_server": "feed", "event_id": "c2"}],
        {"feed:c1": "正文", "feed:c2": ""},
    )
    ctx.cited_item_ids = ["feed:c1", "alarm:a1"]
    ctx.discarded_item_ids = {"feed:c2"}
    return ctx


if __name__ == "__main__":
    unittest.main()
