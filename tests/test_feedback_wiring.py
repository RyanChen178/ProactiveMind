"""反馈回路接线测试：对话循环生命周期里的启动、评分与关闭。"""

from __future__ import annotations

import asyncio
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock

from events import EventHub
from mind.emotion_state import get_state, open_db as open_emotion_db
from mind.feedback_db import list_session_events, open_db
from mind.loop import MindLoop
from mind.session_store import SessionStore

PUSH = "今晚 NAVI 在决赛里完成逆转成功夺冠"


class FeedbackWiringTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.workspace = Path(self._tmp.name)
        self.bus = EventHub()
        self.loop = MindLoop.__new__(MindLoop)
        self.loop._config = SimpleNamespace(workspace=self.workspace)
        self.loop._session_store = SessionStore(self.workspace / "sessions.db")
        self.loop._bus = self.bus
        self.loop._feedback_loop = None
        self.loop._feedback_task = None

    async def asyncSetUp(self) -> None:
        self.bus.start()

    async def asyncTearDown(self) -> None:
        task = getattr(self.loop, "_feedback_task", None)
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        await self.bus.aclose()
        self.loop._session_store.close()
        self._tmp.cleanup()

    async def test_start_is_idempotent_and_binds_handlers(self) -> None:
        first = self.loop.start_feedback_loop()
        await asyncio.sleep(0)
        second = self.loop.start_feedback_loop()

        self.assertIs(first, second)
        self.assertFalse(first.done())
        self.assertIsNotNone(self.loop.feedback_loop)
        self.assertTrue(self.loop.feedback_loop._bound)
        self.assertIn("turn_committed", self.bus._handlers)
        self.assertIn("feedback_recorded", self.bus._handlers)

    async def test_turn_after_push_is_scored_and_updates_emotion(self) -> None:
        self.loop.start_feedback_loop()
        await asyncio.sleep(0)

        sid = self.loop._session_store.get_or_create_active_session()
        self.loop._session_id = sid
        self.loop._session_store.append_proactive_message(sid, f"早报：{PUSH}")
        user = f"被回复消息 m1：{PUSH}【你当前新消息】太精彩了"
        self.loop._session_store.append_message(sid, {"role": "user", "content": user})
        self.loop._session_store.append_message(
            sid, {"role": "assistant", "content": "是啊"}
        )

        await self.loop._emit_turn_committed(user, "是啊")
        await self.bus.drain()
        await self.loop.feedback_loop.flush()

        conn = open_db(self.workspace / "feedback" / "feedback.db")
        try:
            events = list_session_events(conn, sid)
        finally:
            conn.close()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["feedback_type"], "explicit_quote")

        conn = open_emotion_db(self.workspace / "emotion" / "emotion.db")
        try:
            state = get_state(conn)
        finally:
            conn.close()
        self.assertAlmostEqual(state.dominance, 0.08)

    async def test_aclose_stops_feedback_worker(self) -> None:
        self.loop._extension_manager = None
        self.loop._mcp_registry = None
        self.loop._optimizer_task = None
        self.loop._provider = SimpleNamespace(aclose=AsyncMock())

        self.loop.start_feedback_loop()
        await asyncio.sleep(0)
        task = self.loop._feedback_task

        await self.loop.aclose()

        self.assertTrue(task.done())
        self.assertTrue(
            task.cancelled()
            or isinstance(task.exception(), asyncio.CancelledError)
        )


if __name__ == "__main__":
    unittest.main()
