"""tick 上下文裁决阶段状态字段测试。"""

from __future__ import annotations

import unittest

from initiative.proactive_tick_context import AgentTickContext


class TickContextFieldTest(unittest.TestCase):
    def test_defaults(self) -> None:
        ctx = AgentTickContext()
        self.assertTrue(ctx.tick_id)
        self.assertEqual(ctx.fetched_alerts, [])
        self.assertEqual(ctx.fetched_contents, [])
        self.assertEqual(ctx.fetched_context, [])
        self.assertFalse(ctx.alerts_fetched)
        self.assertFalse(ctx.contents_fetched)
        self.assertFalse(ctx.context_fetched)
        self.assertEqual(ctx.content_store, {})
        self.assertEqual(ctx.interesting_item_ids, set())
        self.assertEqual(ctx.discarded_item_ids, set())
        self.assertIsNone(ctx.terminal_action)
        self.assertEqual(ctx.draft_message, "")
        self.assertEqual(ctx.final_message, "")
        self.assertEqual(ctx.cited_item_ids, [])
        self.assertEqual(ctx.steps_taken, 0)

    def test_mark_alerts_prefetched(self) -> None:
        ctx = AgentTickContext()
        alerts = [{"id": "a1", "ack_server": "alarm"}]
        ctx.mark_alerts_prefetched(alerts)
        self.assertTrue(ctx.alerts_fetched)
        self.assertEqual(ctx.fetched_alerts, alerts)

    def test_mark_contents_prefetched(self) -> None:
        ctx = AgentTickContext()
        metas = [{"id": "c1", "ack_server": "feed"}]
        store = {"feed:c1": "正文"}
        ctx.mark_contents_prefetched(metas, store)
        self.assertTrue(ctx.contents_fetched)
        self.assertEqual(ctx.fetched_contents, metas)
        self.assertEqual(ctx.content_store, store)

    def test_mark_context_prefetched(self) -> None:
        ctx = AgentTickContext()
        rows = [{"sleep_prob": 0.7}]
        ctx.mark_context_prefetched(rows)
        self.assertTrue(ctx.context_fetched)
        self.assertEqual(ctx.fetched_context, rows)

    def test_classification_sets_independent(self) -> None:
        """两个实例的分类集合互不串扰。"""
        a, b = AgentTickContext(), AgentTickContext()
        a.interesting_item_ids.add("feed:x")
        b.discarded_item_ids.add("feed:y")
        self.assertEqual(a.interesting_item_ids, {"feed:x"})
        self.assertEqual(b.interesting_item_ids, set())
        self.assertEqual(a.discarded_item_ids, set())

    def test_terminal_state_mutation(self) -> None:
        ctx = AgentTickContext()
        ctx.draft_message = "草稿"
        ctx.draft_evidence = ["feed:c1"]
        ctx.terminal_action = "reply"
        ctx.final_message = "草稿"
        ctx.cited_item_ids = ["feed:c1"]
        ctx.steps_taken = 5
        self.assertEqual(ctx.terminal_action, "reply")
        self.assertEqual(ctx.steps_taken, 5)


if __name__ == "__main__":
    unittest.main()
