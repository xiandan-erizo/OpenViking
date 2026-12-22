"""Unit tests for Feishu import fixes:
1. Sheet cell formatting (@mention / rich-text) and trailing empty row/col trimming
2. Source URL YAML frontmatter preservation (config + per-call arg)
3. Whole Wiki space recursive import (/wiki/space/<id> and /wiki/settings/<id>)
4. Actionable 403 warning logging for embedded image download
5. Empty/whitespace embedding input fallback in TextEmbeddingHandler
"""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from openviking.parse.accessors.feishu_accessor import FeishuAccessor, _FeishuWikiTreeNode
from openviking.storage.collection_schemas import TextEmbeddingHandler
from openviking.storage.queuefs.embedding_msg import EmbeddingMsg
from openviking_cli.utils.config.parser_config import FeishuConfig


def _make_accessor(config: FeishuConfig | None = None) -> FeishuAccessor:
    accessor = FeishuAccessor()
    return accessor._new_operation(
        "https://example.feishu.cn/wiki/test",
        config=config or FeishuConfig(app_id="cli_test", app_secret="sec_test", download_images=False),
    )


def test_sheet_cell_formatting_and_trailing_empty_trimming():
    raw_rows = [
        ["业务域", "负责人", None, "", ""],
        [
            "费控",
            {
                "category": "at-user-block",
                "en_name": "吉祥",
                "name": "吉祥",
                "text": "@吉祥",
                "type": "mention",
            },
            None,
            None,
            None,
        ],
        [
            "数科",
            [
                {"type": "text", "text": "主责: "},
                {"type": "mention", "text": "@张伟", "name": "张伟"},
            ],
            "",
            "",
            "",
        ],
        ["", "", "", "", ""],
        [None, None, None, None, None],
    ]
    formatted = [[FeishuAccessor._format_sheet_cell(c) for c in r] for r in raw_rows]
    trimmed = FeishuAccessor._trim_sheet_rows(formatted)

    assert trimmed == [
        ["业务域", "负责人"],
        ["费控", "@吉祥"],
        ["数科", "主责: @张伟"],
    ]


def test_sheet_trimming_keeps_interior_empty_columns():
    rows = [
        ["name", "", "amount", "", ""],
        ["Rent", "", "100", "", ""],
        ["", "", "", "", ""],
    ]
    assert FeishuAccessor._trim_sheet_rows(rows) == [
        ["name", "", "amount"],
        ["Rent", "", "100"],
    ]


def test_parse_feishu_url_supports_wiki_space_and_settings():
    assert FeishuAccessor._parse_feishu_url(
        "https://xcn4e0le81w4.feishu.cn/wiki/space/7719783817887730690"
    ) == ("wiki_space", "7719783817887730690")
    assert FeishuAccessor._parse_feishu_url(
        "https://xcn4e0le81w4.feishu.cn/wiki/settings/7719783817887730690"
    ) == ("wiki_space", "7719783817887730690")
    assert FeishuAccessor._parse_feishu_url(
        "https://xcn4e0le81w4.feishu.cn/wiki/O5itwRG9ki1eOhkavQpcbYR3nbd"
    ) == ("wiki", "O5itwRG9ki1eOhkavQpcbYR3nbd")


def test_prepend_source_frontmatter_and_idempotency():
    md = FeishuAccessor._prepend_source_frontmatter(
        "# 合思费控基本信息\n\nbody",
        source_url="https://xcn4e0le81w4.feishu.cn/wiki/UNd6wzw7oiotNxkpnuzczB5untc",
        title="合思费控基本信息",
        doc_type="docx",
        token="doxcn123",
    )
    assert md.startswith("---\n")
    assert 'source_url: "https://xcn4e0le81w4.feishu.cn/wiki/UNd6wzw7oiotNxkpnuzczB5untc"' in md
    assert 'feishu_title: "合思费控基本信息"' in md
    # Idempotent if frontmatter already exists
    assert (
        FeishuAccessor._prepend_source_frontmatter(
            md,
            source_url="https://other.feishu.cn/wiki/xxx",
        )
        == md
    )


@pytest.mark.asyncio
async def test_wiki_space_recursive_import_with_source_url_frontmatter(monkeypatch):
    cfg = FeishuConfig(
        app_id="cli_test",
        app_secret="sec_test",
        download_images=False,
        include_source_url=True,
    )
    accessor = _make_accessor(cfg)
    monkeypatch.setattr(accessor, "_fetch_wiki_space_name", lambda sid, **k: "对客技术资料库")

    def fake_children(space_id, parent_token, **kwargs):
        if parent_token == "":
            return [
                _FeishuWikiTreeNode(
                    wiki_node_token="tok_ops",
                    space_id=space_id,
                    title="运维",
                    obj_type="docx",
                    obj_token="doc_ops",
                ),
                _FeishuWikiTreeNode(
                    wiki_node_token="tok_sec",
                    space_id=space_id,
                    title="安全",
                    obj_type="docx",
                    obj_token="doc_sec",
                ),
            ]
        return []

    monkeypatch.setattr(accessor, "_list_wiki_node_children", fake_children)

    async def fake_fetch(url, **kwargs):
        tok = url.rsplit("/", 1)[-1]
        return SimpleNamespace(
            markdown_content=f"# Body {tok}",
            title=f"Title {tok}",
            doc_type="docx",
            token=tok,
            meta={},
            media_download_extras={},
        )

    monkeypatch.setattr(accessor, "_fetch_document", fake_fetch)

    res = await accessor.access(
        "https://xcn4e0le81w4.feishu.cn/wiki/space/7719783817887730690",
        feishu_config=cfg,
    )
    try:
        assert res.meta["feishu_doc_type"] == "wiki_space"
        assert res.meta["feishu_wiki_space_id"] == "7719783817887730690"
        ops_md = (res.path / "运维.md").read_text(encoding="utf-8")
        sec_md = (res.path / "安全.md").read_text(encoding="utf-8")
        assert 'source_url: "https://xcn4e0le81w4.feishu.cn/wiki/tok_ops"' in ops_md
        assert "# Body doc_ops" in ops_md
        assert 'source_url: "https://xcn4e0le81w4.feishu.cn/wiki/tok_sec"' in sec_md
    finally:
        import shutil
        shutil.rmtree(res.meta["_cleanup_path"], ignore_errors=True)


def test_download_image_logs_warning_detail_on_403(monkeypatch, caplog):
    accessor = _make_accessor(FeishuConfig(app_id="cli_test", app_secret="sec_test", download_images=True))
    fake_client = SimpleNamespace(request=MagicMock())
    monkeypatch.setattr(accessor, "_get_client", lambda **k: fake_client)
    fake_resp = SimpleNamespace(
        success=lambda: False,
        code=99991672,
        msg="Forbidden",
        raw=SimpleNamespace(status_code=403, content=b""),
    )
    monkeypatch.setattr(accessor, "_call_api", lambda *a, **k: fake_resp)

    with caplog.at_level(logging.WARNING):
        result = accessor._download_image("img_tok_403")
    assert result is None
    assert "docs:document.media:download" in caplog.text


def test_resolve_non_empty_embedding_input_fallbacks():
    # Normal non-empty string passes through untouched
    msg_ok = EmbeddingMsg(
        message="hello world",
        context_data={"account_id": "default", "uri": "viking://resources/a.md", "name": "a.md"},
    )
    assert TextEmbeddingHandler._resolve_non_empty_embedding_input(msg_ok) == "hello world"

    # Empty string (e.g., scanned PDF under vectors_only) falls back to name
    msg_scanned = EmbeddingMsg(
        message="   \n\t ",
        context_data={
            "account_id": "default",
            "uri": "viking://resources/资质/【盖章版】渗透报告.pdf",
            "name": "【盖章版】渗透报告.pdf",
        },
    )
    assert (
        TextEmbeddingHandler._resolve_non_empty_embedding_input(msg_scanned)
        == "【盖章版】渗透报告.pdf"
    )

    # Empty string with no name falls back to URI basename
    msg_uri_only = EmbeddingMsg(
        message="",
        context_data={"account_id": "default", "uri": "viking://resources/安全/网络架构图.pdf"},
    )
    assert TextEmbeddingHandler._resolve_non_empty_embedding_input(msg_uri_only) == "网络架构图.pdf"

    # Empty string with empty context_data returns None (skip cleanly)
    msg_none = EmbeddingMsg(message="", context_data={"account_id": "default"})
    assert TextEmbeddingHandler._resolve_non_empty_embedding_input(msg_none) is None

    # List containing an image block stays intact
    img_payload = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}}]
    msg_img = EmbeddingMsg(message=img_payload, context_data={"account_id": "default"})
    assert TextEmbeddingHandler._resolve_non_empty_embedding_input(msg_img) == img_payload


def test_image_only_embedding_input_falls_back_for_text_only_embedder():
    msg = EmbeddingMsg(
        message=[{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}],
        context_data={
            "account_id": "AIRS-PROD",
            "name": "page1_img5.png",
            "uri": "viking://resources/对客技术资料库/安全/网络架构图/page1_img5.png",
        },
    )
    assert (
        TextEmbeddingHandler._resolve_non_empty_embedding_input(
            msg, supports_multimodal=False
        )
        == "page1_img5.png"
    )
    assert (
        TextEmbeddingHandler._resolve_non_empty_embedding_input(
            msg, supports_multimodal=True
        )
        == msg.message
    )


def test_write_source_url_manifest(tmp_path):
    from openviking.parse.feishu_import import FeishuImportPlan

    root = tmp_path / "对客技术资料库"
    pdf = root / "资质" / "渗透报告.pdf"
    pdf.parent.mkdir(parents=True, exist_ok=True)
    pdf.write_bytes(b"%PDF-1.4")
    plan = FeishuImportPlan(root=root)
    plan.add(pdf, "https://xcn4e0le81w4.feishu.cn/wiki/Abc123", "tok1", "file")
    manifest = FeishuAccessor._write_source_url_manifest(root, plan)
    assert manifest == root / "_feishu_sources.md"
    content = manifest.read_text(encoding="utf-8")
    assert "| 资质/渗透报告.pdf | file | https://xcn4e0le81w4.feishu.cn/wiki/Abc123 |" in content


def test_trim_sheet_rows_drops_interior_empty_rows():
    rows = [
        ["标签", "问题", ""],
        ["", "   ", ""],
        ["费控", "卡单", ""],
        ["", "", ""],
    ]
    assert FeishuAccessor._trim_sheet_rows(rows) == [
        ["标签", "问题"],
        ["费控", "卡单"],
    ]


def test_format_table_to_markdown_compact_for_wide_prose_columns():
    from openviking.parse.base import format_table_to_markdown

    long_answer = "解决方案" * 30  # 120 chars > 40
    md = format_table_to_markdown(
        [["标签", "解决方案"], ["费控", "短答"], ["费控", long_answer]],
        has_header=True,
    )
    lines = md.splitlines()
    assert lines[0] == "| 标签 | 解决方案 |"
    assert lines[1] == "| --- | --- |"
    assert lines[2] == "| 费控 | 短答 |"
    assert len(lines[2]) < 30
