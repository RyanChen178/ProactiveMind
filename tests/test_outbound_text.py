"""出站文本规范化测试 + tick 上下文裁决字段测试。"""

from __future__ import annotations

import unittest

from initiative.outbound_text import normalize_outbound_text


class NormalizeOutboundTextTest(unittest.TestCase):
    def test_empty_passthrough(self) -> None:
        self.assertEqual(normalize_outbound_text(""), "")

    def test_crlf_unified(self) -> None:
        self.assertEqual(normalize_outbound_text("a\r\nb\rc"), "a\nb\nc")

    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(normalize_outbound_text("hello world"), "hello world")

    def test_real_newlines_preserved(self) -> None:
        self.assertEqual(normalize_outbound_text("a\nb\nc"), "a\nb\nc")

    def test_double_escaped_break_decoded(self) -> None:
        # 字面 \n\n → 空行
        self.assertEqual(normalize_outbound_text("第一段\\n\\n第二段"), "第一段\n\n第二段")

    def test_escaped_crlf_pair_single_break(self) -> None:
        # 字面 \r\n 成对 → 单个换行
        self.assertEqual(normalize_outbound_text("a\\r\\nb"), "a\nb")

    def test_escaped_nrn_pair_single_break(self) -> None:
        self.assertEqual(normalize_outbound_text("a\\n\\rb"), "a\nb")

    def test_multiple_escapes_dominant_decoded(self) -> None:
        # 转义 3 次 > 真实换行 1 次 → 解码
        self.assertEqual(normalize_outbound_text("a\\nb\nc\\nd"), "a\nb\nc\nd")

    def test_single_isolated_escape_kept(self) -> None:
        # 单个孤立转义、无成对信号 → 保留原样（可能是正文）
        self.assertEqual(normalize_outbound_text("路径 C:\\new_folder"), "路径 C:\\new_folder")

    def test_few_escapes_with_many_real_breaks_kept(self) -> None:
        # 转义 2 次 <= 真实换行 3 次 → 不解码
        raw = "a\\nb\nc\nd\ne"
        self.assertEqual(normalize_outbound_text(raw), raw)

    def test_double_backslash_not_touched(self) -> None:
        # \\n（转义的反斜杠 + n）不处理
        raw = "正则 \\\\n 匹配换行"
        self.assertEqual(normalize_outbound_text(raw), raw)

    def test_mixed_real_and_dominant_escapes(self) -> None:
        # 成对信号存在即解码，即使真实换行也混在其中
        self.assertEqual(
            normalize_outbound_text("标题\\n\\n正文第一行\n正文第二行"),
            "标题\n\n正文第一行\n正文第二行",
        )

    def test_long_paragraph_case(self) -> None:
        raw = (
            "早报：\\n\\n1. 第一条\\n2. 第二条\\n3. 第三条"
        )
        self.assertEqual(
            normalize_outbound_text(raw),
            "早报：\n\n1. 第一条\n2. 第二条\n3. 第三条",
        )


if __name__ == "__main__":
    unittest.main()
