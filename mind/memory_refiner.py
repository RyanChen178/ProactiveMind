"""长期记忆精炼器 —— 两步 LLM 重写：MEMORY.md 归并 + SELF.md 修订。

机制：
  Step 1（MEMORY.md 全文重写）
    - 取 PENDING.md 快照（移动锁定，事务期间新增候选不丢失：
      新写入直接重建 PENDING.md）
    - LLM 按「六个月缺席成本」标准重写整个用户档案：
      保留 用户事实 / 用户偏好 / 用户明确要求记住的内容 / 助手操作上下文
      剔除 网络运维细节 / 时效性数字与瞬时情绪 / 临时状态 /
           伪装成偏好的执行规则
    - 空 MEMORY 先备份再覆盖；pending 原文追加进归档历史；
      快照提交（删除）。LLM 返回空 → 回滚快照，一切不动
  Step 2（SELF.md 三段修订，间隔 step_delay 秒防止连发限流）
    - 只允许改写既有三节（人格形象 / 对用户的理解 / 关系定位），
      禁止新增小节；待合并事实仅作辅助证据，无关即忽略
    - SELF.md 不存在或为空 → 跳过

文件布局（全部位于 workspace）：
  MEMORY.md / PENDING.md / SELF.md
  memory_backups/  时间戳备份
  memory_history.log  pending 归档流水

provider 协议：async chat(messages, max_tokens=...) → 含 content 属性。
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

MEMORY_FILE = "MEMORY.md"
PENDING_FILE = "PENDING.md"
SELF_FILE = "SELF.md"
SNAPSHOT_FILE = ".pending.snapshot"
BACKUP_DIR = "memory_backups"
HISTORY_FILE = "memory_history.log"

DEFAULT_STEP_DELAY = 15.0

_MERGE_SYSTEM = (
    "你是用户长期记忆的整理员。任务不是总结对话，"
    "而是剔除记忆里的噪音，只保留会影响未来每一次对话的底色信息。"
)

_MERGE_PROMPT = """\
今日日期：{today}

请把「现有用户档案」重写为一份精炼的长期记忆，并把「待合并事实」
中的新内容并进去。核心是做减法：不该留在档案里的内容必须删掉。

## 判断标准：六个月缺席成本

对每一条内容问：半年后的一次全新对话里，如果这条信息缺席，
回复会不会因此出现方向性偏差？会 → 保留；不会 → 删除。

## 应保留的四类内容

- 用户事实：用户是谁、拥有什么、长期稳定的背景；正在承担的
  社会角色（在读学校与专业、实习单位与岗位、在职公司与职位）
  也属于事实，机构 / 部门 / 岗位的具体名称必须原样保留，
  不得抽象化、不得改写为过去时
- 用户偏好：定义"他是什么样的人"的方向性审美取向、交互禁忌、
  价值判断（不是零散的爱好清单）
- 用户明确要求长期记住的内容：用户亲口交代"记住"的信息，
  保持原文的连贯与完整
- 助手操作上下文：助手操作用户环境所需的工具性配置（服务端口、
  环境变量名、常用站点、工具分工），具体参数必须完整保留

待合并事实为带 tag 的条目，tag 含义：
- identity：身份与稳定背景、长期设备、长期维护的项目
- preference：稳定偏好、禁忌、审美、价值取向
- key_info：允许长期保存的密钥 / 账号 / 标识
- health_long_term：长期健康状态的一阶事实
- requested_memory：用户明确要求记住的内容
- correction：对现有档案的显式修正，直接改写旧值不留痕迹
- agent_context：助手操作上下文（参数完整保留）

## 应剔除的四类内容

- 网络运维细节：内网 IP、路由模式、运营商、MAC 地址等瞬时配置
  （项目路径、配置文件名这类开发环境信息不算，保留）
- 时效性数字与瞬时情绪：Star 数、增长率、版本切换叙事、
  "焦虑""失落"等情绪（背后的稳定价值观可保留，数字与过程删除）
- 临时状态：带"最近 / 这周 / 目前"限定词的进行时状态
  （每周健身、每日手冲这类规律性习惯保留；在读 / 实习 / 在职
  三类社会角色不受此限，保留角色本身，删除角色内的活动流水）
- 伪装成偏好的执行规则：以"偏好"开头但实际描述助手应如何
  检索、标注、执行的内容，属于操作规程，删除

## 整理原则

- 偏好类可合并同类、把具体知识点上收为方向性陈述；
  身份事实不上收（机构 / 部门 / 岗位具体名称不丢失）
- 重复条目只留最终版本；correction 直接生效不留"旧 → 新"痕迹
- 不生成执行规程或工具调用规范；不保留短期状态与时效事件

## 输出格式

- 标题 `# 用户长期记忆`
- 四节：`## 用户事实`、`## 用户偏好`、
  `## 用户明确要求长期记住的内容`、`## 助手操作上下文`
- 每节内 bullet 列表，每条 1-2 行；末节无内容则整节省略
- 直接输出完整档案，不要 JSON、代码块或解释

---

现有用户档案：
{memory}

待合并事实（为空则忽略）：
{pending}
"""

_SELF_SYSTEM = (
    "你是记忆整理员，只允许更新 SELF.md 既有的三个小节，"
    "不得新增任何小节。"
)

_SELF_PROMPT = """\
依据当前 SELF.md 与本轮待合并事实，输出整理后的完整 SELF.md。

## 目标
- 只输出完整的 SELF.md 内容
- 只允许保留三个小节：
  - `## 人格与形象`
  - `## 我对当前用户的理解`
  - `## 我们关系的定位`
- 禁止新增其它小节（尤其禁止"关系演进记录"类内容）

## 更新原则
- 当前 SELF.md 是主文本：优先保持已有的自我认知、语气与关系
  定义，不要把待合并事实机械改写进来
- 待合并事实只是辅助证据：仅当确实有助于澄清助手定位、说话
  风格、对用户的稳定理解或关系的长期定位时少量吸收
- 大多数事实与 SELF.md 无关：无关就忽略，不要为了"有输入"
  而强行改写
- 以下内容禁止写入：用户资料清单、账号密钥、设备参数、健康
  指标、短期计划、工具规程、对话复盘、事件流水
- 高价值新信息不足时，宁可与当前版本基本一致

## 输出约束
- 以 `# 助手的自我认知` 开头
- 只有标题与 bullet 列表；不要代码块、解释或额外说明

---

当前 SELF.md：
{self_content}

待合并事实：
{pending}
"""


class MemoryRefinerBusy(RuntimeError):
    """精炼器已在运行。"""


class MemoryRefiner:
    """两步 LLM 记忆整理器（事务式）。"""

    def __init__(
        self,
        provider: Any,
        workspace: Path,
        *,
        max_tokens: int = 8192,
        step_delay: float = DEFAULT_STEP_DELAY,
        sleep_fn: Callable[[float], Any] = asyncio.sleep,
    ) -> None:
        self._provider = provider
        self._workspace = Path(workspace)
        self._max_tokens = max_tokens
        self._step_delay = step_delay
        self._sleep = sleep_fn
        self._lock = asyncio.Lock()

    @property
    def is_running(self) -> bool:
        return self._lock.locked()

    # ── 文件层 ─────────────────────────────────────────────────

    def _path(self, name: str) -> Path:
        return self._workspace / name

    def _read(self, name: str) -> str:
        path = self._path(name)
        try:
            return path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return ""

    def _write(self, name: str, content: str) -> None:
        self._workspace.mkdir(parents=True, exist_ok=True)
        self._path(name).write_text(content, encoding="utf-8")

    def _take_pending_snapshot(self) -> str:
        """锁定当前 PENDING（移动成快照）；新候选随后写入新文件。"""
        pending_path = self._path(PENDING_FILE)
        snapshot_path = self._path(SNAPSHOT_FILE)
        if snapshot_path.exists():
            return snapshot_path.read_text(encoding="utf-8").strip()
        try:
            content = pending_path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return ""
        snapshot_path.write_text(content, encoding="utf-8")
        pending_path.write_text("", encoding="utf-8")
        return content

    def _commit_snapshot(self) -> None:
        self._path(SNAPSHOT_FILE).unlink(missing_ok=True)

    def _rollback_snapshot(self) -> None:
        """快照放回 PENDING（与事务期间新增的条目合并）。"""
        snapshot_path = self._path(SNAPSHOT_FILE)
        if not snapshot_path.exists():
            return
        snap = snapshot_path.read_text(encoding="utf-8").strip()
        snapshot_path.unlink(missing_ok=True)
        current = self._read(PENDING_FILE)
        merged = "\n".join(part for part in (snap, current) if part)
        if merged:
            self._write(PENDING_FILE, merged + "\n")

    def _backup_memory(self, content: str) -> Path | None:
        if not content:
            return None
        backup_dir = self._workspace / BACKUP_DIR
        backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        target = backup_dir / f"MEMORY-{stamp}.md"
        target.write_text(content, encoding="utf-8")
        return target

    def _append_history(self, text: str) -> None:
        if not text:
            return
        stamp = datetime.now().isoformat(timespec="seconds")
        with self._path(HISTORY_FILE).open("a", encoding="utf-8") as fh:
            fh.write(f"\n[{stamp}] PENDING 归档:\n{text}\n")

    # ── 两步精炼 ───────────────────────────────────────────────

    async def refine(self) -> None:
        """两步：MEMORY.md 归并 → SELF.md 修订。"""
        if self._lock.locked():
            raise MemoryRefinerBusy("记忆精炼器正在运行")
        async with self._lock:
            await self._refine_memory()
            if self._step_delay > 0:
                await self._sleep(self._step_delay)
            await self._refine_self()

    async def _refine_memory(self) -> None:
        pending = self._take_pending_snapshot()
        current = self._read(MEMORY_FILE)
        if not current and not pending:
            self._commit_snapshot()
            logger.info("[refiner] 记忆与待并均为空，跳过")
            return

        merged = await self._ask_llm(
            system_content=_MERGE_SYSTEM,
            user_content=_MERGE_PROMPT.format(
                today=datetime.now().strftime("%Y-%m-%d"),
                memory=current or "（空）",
                pending=pending or "（无新内容）",
            ),
        )
        if not merged:
            self._rollback_snapshot()
            logger.warning("[refiner] 重写返回空，已回滚")
            return

        self._backup_memory(current)
        self._write(MEMORY_FILE, merged)
        self._append_history(pending)
        self._commit_snapshot()
        logger.info(
            "[refiner] 记忆已重写 before=%d after=%d 字符",
            len(current), len(merged),
        )

    async def _refine_self(self) -> None:
        self_content = self._read(SELF_FILE)
        if not self_content:
            logger.info("[refiner] SELF.md 缺席，跳过修订")
            return
        updated = await self._ask_llm(
            system_content=_SELF_SYSTEM,
            user_content=_SELF_PROMPT.format(
                self_content=self_content,
                pending=self._read(PENDING_FILE) or "（无新内容）",
            ),
            max_tokens=2048,
        )
        if not updated:
            logger.warning("[refiner] SELF 修订返回空，保持原样")
            return
        self._write(SELF_FILE, updated)
        logger.info("[refiner] SELF.md 已修订")

    async def _ask_llm(
        self, *, system_content: str, user_content: str,
        max_tokens: int | None = None,
    ) -> str:
        try:
            resp = await self._provider.chat(
                [
                    {"role": "system", "content": system_content},
                    {"role": "user", "content": user_content},
                ],
                max_tokens=max_tokens or self._max_tokens,
            )
            return str(resp.content or "").strip()
        except Exception as exc:
            logger.error("[refiner] LLM 调用失败: %s", exc)
            return ""


# ── 定时循环 ────────────────────────────────────────────────────

DEFAULT_INTERVAL_SECONDS = 64800  # 18 小时


class MemoryRefinerLoop:
    """周期驱动精炼器，对齐 interval 边界触发。"""

    def __init__(
        self,
        refiner: MemoryRefiner | None,
        interval_seconds: int = DEFAULT_INTERVAL_SECONDS,
        *,
        sleep_fn: Callable[[float], Any] = asyncio.sleep,
    ) -> None:
        self._refiner = refiner
        self._interval = max(60, interval_seconds)
        self._sleep = sleep_fn
        self._running = False

    async def run(self) -> None:
        self._running = True
        logger.info(
            "[refiner] 循环启动 interval=%ds（对齐边界）", self._interval
        )
        while self._running:
            await self._sleep(self._seconds_until_next_tick())
            if not self._running:
                break
            if self._refiner is None:
                continue
            try:
                await self._refiner.refine()
            except MemoryRefinerBusy:
                pass
            except Exception:
                logger.exception("[refiner] 精炼异常")

    def stop(self) -> None:
        self._running = False

    def _seconds_until_next_tick(self) -> float:
        """距下一个对齐 interval 边界的秒数。"""
        now = datetime.now().timestamp()
        return max(1.0, self._interval - (now % self._interval))
