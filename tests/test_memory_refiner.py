"""长期记忆精炼器测试：两步 LLM 重写 + 事务回滚 + 定时循环。"""

from __future__ import annotations

import asyncio
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

from mind.memory_refiner import (
    BACKUP_DIR,
    HISTORY_FILE,
    MEMORY_FILE,
    PENDING_FILE,
    SELF_FILE,
    MemoryRefiner,
    MemoryRefinerBusy,
    MemoryRefinerLoop,
)


@dataclass
class _Resp:
    content: str = ""
    tool_calls: list = field(default_factory=list)


class _ScriptProvider:
    """按脚本顺序返回 content；记录每次请求。"""

    def __init__(self, replies: list[str]):
        self._replies = list(replies)
        self.requests: list[dict] = []

    async def chat(self, messages, max_tokens=None):
        self.requests.append(
            {"messages": list(messages), "max_tokens": max_tokens}
        )
        reply = self._replies.pop(0) if self._replies else ""
        return _Resp(content=reply)


class _Ws:
    """临时 workspace。"""

    def __init__(self):
        self._tmp = TemporaryDirectory()
        self.path = Path(self._tmp.name)

    def write(self, name: str, content: str) -> None:
        (self.path / name).write_text(content, encoding="utf-8")

    def read(self, name: str) -> str:
        return (self.path / name).read_text(encoding="utf-8")

    def exists(self, name: str) -> bool:
        return (self.path / name).exists()

    def cleanup(self) -> None:
        self._tmp.cleanup()


def _refiner(ws: _Ws, provider, **kw) -> MemoryRefiner:
    kw.setdefault("step_delay", 0.0)
    return MemoryRefiner(provider, ws.path, **kw)


class RefineMemoryTest(unittest.IsolatedAsyncioTestCase):
    async def test_both_empty_skips_llm(self) -> None:
        ws = _Ws()
        provider = _ScriptProvider(["不该被调用"])
        await _refiner(ws, provider).refine()
        self.assertEqual(provider.requests, [])
        ws.cleanup()

    async def test_merge_success_full_transaction(self) -> None:
        ws = _Ws()
        ws.write(MEMORY_FILE, "# 用户长期记忆\n- 旧事实")
        ws.write(PENDING_FILE, "- [identity] 在读硕士")
        provider = _ScriptProvider(["# 用户长期记忆\n- 新档案"])
        await _refiner(ws, provider).refine()

        # MEMORY 被重写
        self.assertIn("新档案", ws.read(MEMORY_FILE))
        # 原档案已备份
        backups = list((ws.path / BACKUP_DIR).glob("MEMORY-*.md"))
        self.assertEqual(len(backups), 1)
        self.assertIn("旧事实", backups[0].read_text(encoding="utf-8"))
        # pending 归档进历史、快照清空
        self.assertEqual(ws.read(PENDING_FILE).strip(), "")
        self.assertTrue(ws.exists(HISTORY_FILE))
        self.assertIn("在读硕士", ws.read(HISTORY_FILE))
        ws.cleanup()

    async def test_merge_empty_rolls_back(self) -> None:
        ws = _Ws()
        ws.write(MEMORY_FILE, "- 保持不动")
        ws.write(PENDING_FILE, "- [preference] 讨厌剧透")
        provider = _ScriptProvider([""])  # LLM 返回空
        await _refiner(ws, provider).refine()

        self.assertIn("保持不动", ws.read(MEMORY_FILE))
        # 快照回滚：pending 恢复
        self.assertIn("讨厌剧透", ws.read(PENDING_FILE))
        self.assertFalse(ws.exists(f"{BACKUP_DIR}"))
        ws.cleanup()

    async def test_provider_error_rolls_back(self) -> None:
        ws = _Ws()
        ws.write(PENDING_FILE, "- [key_info] token=abc")

        class Boom:
            async def chat(self, messages, max_tokens=None):
                raise RuntimeError("限流")

        await _refiner(ws, Boom()).refine()
        self.assertIn("token=abc", ws.read(PENDING_FILE))
        self.assertFalse(ws.exists(MEMORY_FILE))
        ws.cleanup()

    async def test_pending_only_no_backup_of_empty(self) -> None:
        """原 MEMORY 为空 → 不产生备份文件，直接写新档案。"""
        ws = _Ws()
        ws.write(PENDING_FILE, "- [identity] 新事实")
        provider = _ScriptProvider(["# 用户长期记忆\n- 合并结果"])
        await _refiner(ws, provider).refine()
        self.assertFalse((ws.path / BACKUP_DIR).exists())
        self.assertIn("合并结果", ws.read(MEMORY_FILE))
        ws.cleanup()

    async def test_merge_prompt_carries_content(self) -> None:
        ws = _Ws()
        ws.write(MEMORY_FILE, "- 用户在北京")
        ws.write(PENDING_FILE, "- [correction] 用户已搬去上海")
        provider = _ScriptProvider(["# 用户长期记忆\n- 用户在上海"])
        await _refiner(ws, provider).refine()
        user_msg = provider.requests[0]["messages"][1]["content"]
        self.assertIn("用户在北京", user_msg)
        self.assertIn("用户已搬去上海", user_msg)
        self.assertIn("六个月缺席成本", user_msg)
        ws.cleanup()

    async def test_new_pending_during_transaction_not_lost(self) -> None:
        """快照期间新增的候选在回滚时合并、在提交时保留。"""
        ws = _Ws()
        ws.write(PENDING_FILE, "- [identity] 快照前事实")

        provider = _ScriptProvider([""])

        refiner = _refiner(ws, provider)

        original_ask = refiner._ask_llm

        async def ask_and_inject(**kw):
            # 模拟事务期间新候选到达
            ws.write(PENDING_FILE, "- [preference] 事务期间新到")
            return await original_ask(**kw)

        refiner._ask_llm = ask_and_inject
        await refiner.refine()
        merged = ws.read(PENDING_FILE)
        self.assertIn("快照前事实", merged)
        self.assertIn("事务期间新到", merged)
        ws.cleanup()


class RefineSelfTest(unittest.IsolatedAsyncioTestCase):
    async def test_self_updated(self) -> None:
        ws = _Ws()
        ws.write(PENDING_FILE, "- [identity] 新事实")
        ws.write(SELF_FILE, "# 助手的自我认知\n## 人格与形象\n- 旧语气")
        provider = _ScriptProvider([
            "# 用户长期记忆\n- 档案",       # Step1
            "# 助手的自我认知\n## 人格与形象\n- 新语气",  # Step2
        ])
        await _refiner(ws, provider).refine()
        self.assertIn("新语气", ws.read(SELF_FILE))
        # 两次 LLM 请求
        self.assertEqual(len(provider.requests), 2)
        ws.cleanup()

    async def test_self_absent_skips_step2(self) -> None:
        ws = _Ws()
        ws.write(PENDING_FILE, "- [identity] 新事实")
        provider = _ScriptProvider(["# 用户长期记忆\n- 档案"])
        await _refiner(ws, provider).refine()
        self.assertEqual(len(provider.requests), 1)
        ws.cleanup()

    async def test_self_empty_reply_keeps_original(self) -> None:
        ws = _Ws()
        ws.write(PENDING_FILE, "- [identity] 新事实")
        ws.write(SELF_FILE, "# 助手的自我认知\n- 原版")
        provider = _ScriptProvider(["# 用户长期记忆\n- 档案", ""])
        await _refiner(ws, provider).refine()
        self.assertIn("原版", ws.read(SELF_FILE))
        ws.cleanup()

    async def test_step_delay_between_steps(self) -> None:
        ws = _Ws()
        ws.write(PENDING_FILE, "- [identity] 新事实")
        ws.write(SELF_FILE, "# 助手的自我认知\n- 原版")
        sleeps: list[float] = []

        async def fake_sleep(s: float) -> None:
            sleeps.append(s)

        provider = _ScriptProvider([
            "# 用户长期记忆\n- 档案",
            "# 助手的自我认知\n- 新版",
        ])
        refiner = MemoryRefiner(
            provider, ws.path, step_delay=3.5, sleep_fn=fake_sleep
        )
        await refiner.refine()
        self.assertEqual(sleeps, [3.5])
        ws.cleanup()


class BusyLockTest(unittest.IsolatedAsyncioTestCase):
    async def test_double_refine_raises(self) -> None:
        ws = _Ws()
        ws.write(MEMORY_FILE, "- 事实")

        gate = asyncio.Event()

        class SlowProvider:
            async def chat(self, messages, max_tokens=None):
                await gate.wait()
                return _Resp(content="结果")

        refiner = MemoryRefiner(SlowProvider(), ws.path, step_delay=0.0)
        task = asyncio.create_task(refiner.refine())
        await asyncio.sleep(0.05)
        self.assertTrue(refiner.is_running)
        with self.assertRaises(MemoryRefinerBusy):
            await refiner.refine()
        gate.set()
        await task
        self.assertFalse(refiner.is_running)
        ws.cleanup()


class RefinerLoopTest(unittest.IsolatedAsyncioTestCase):
    async def test_loop_aligns_interval_and_stops(self) -> None:
        sleeps: list[float] = []

        async def fake_sleep(s: float) -> None:
            sleeps.append(s)
            raise asyncio.CancelledError

        refiner = MemoryRefiner(_ScriptProvider([]), Path("."), step_delay=0)
        loop = MemoryRefinerLoop(refiner, 3600, sleep_fn=fake_sleep)
        with self.assertRaises(asyncio.CancelledError):
            await loop.run()
        # 对齐边界：睡眠值落在 (0, 3600]
        self.assertEqual(len(sleeps), 1)
        self.assertGreater(sleeps[0], 0)
        self.assertLessEqual(sleeps[0], 3600)

    def test_seconds_until_next_tick_positive(self) -> None:
        loop = MemoryRefinerLoop(None, 600)
        secs = loop._seconds_until_next_tick()
        self.assertGreater(secs, 0)
        self.assertLessEqual(secs, 600)

    async def test_busy_refiner_not_fatal(self) -> None:
        """循环内 busy / 异常都不致命。"""
        calls: list[int] = []

        class Flaky:
            def __init__(self):
                self.count = 0

            async def refine(self) -> None:
                calls.append(1)
                raise MemoryRefinerBusy("占线")

        state = {"n": 0}

        async def fake_sleep(s: float) -> None:
            state["n"] += 1
            if state["n"] >= 2:
                raise asyncio.CancelledError

        loop = MemoryRefinerLoop(Flaky(), 60, sleep_fn=fake_sleep)
        with self.assertRaises(asyncio.CancelledError):
            await loop.run()
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
