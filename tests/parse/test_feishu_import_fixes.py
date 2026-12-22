"""Regression tests for Feishu import, table formatting, and empty embedding fixes."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from openviking.parse.accessors import feishu_accessor as feishu_accessor_mod
from openviking.parse.accessors.feishu_accessor import (
    FeishuAccessor,
    FeishuDocument,
    _FeishuWikiTreeNode,
)
from openviking.parse.base import format_table_to_markdown
from openviking.parse.feishu_import import FeishuImportPlan
from openviking.parse.parsers.directory import DirectoryParser
from openviking.parse.understanding_api import UnderstandingAPI
from openviking.storage.collection_schemas import TextEmbeddingHandler
from openviking.storage.queuefs.embedding_msg import EmbeddingMsg
from openviking_cli.exceptions import InvalidArgumentError
from openviking_cli.utils.config.parser_config import FeishuConfig


def _make_accessor(cfg: FeishuConfig | None = None) -> FeishuAccessor:
    accessor = FeishuAccessor()
    accessor._get_config = lambda: cfg or FeishuConfig(app_id="cli_test", app_secret="sec_test")
    return accessor


def test_format_sheet_cell_and_trim_empty_rows_and_cols():
    assert FeishuAccessor._format_sheet_cell(None) == ""
    assert FeishuAccessor._format_sheet_cell([{"type": "mention", "text": "@吉祥"}]) == "@吉祥"
    assert (
        FeishuAccessor._format_sheet_cell(
            [{"type": "text", "text": "负责人："}, {"type": "mention", "text": "@张群华"}]
        )
        == "负责人：@张群华"
    )
    assert (
        FeishuAccessor._format_sheet_cell(
            {"type": "url", "text": "安全文档", "link": "https://example.com"}
        )
        == "[安全文档](https://example.com)"
    )

    rows = [
        ["业务域", "负责人", "", ""],
        ["", "   ", "", ""],
        ["费控", "@吉祥", "", ""],
        ["安全", "@张群华", "", ""],
        ["", "", "", ""],
    ]
    assert FeishuAccessor._trim_sheet_rows(rows) == [
        ["业务域", "负责人"],
        ["费控", "@吉祥"],
        ["安全", "@张群华"],
    ]


def test_format_table_to_markdown_compact_and_empty_edge_cases():
    # Empty rows / empty columns do not raise ValueError
    assert format_table_to_markdown([]) == ""
    assert format_table_to_markdown([[]]) == ""
    assert format_table_to_markdown([[], []]) == ""

    # Small table preserves column alignment
    small = format_table_to_markdown(
        [["name", "", "amount"], ["Rent | Fees\nQ1", "", "1"]],
        has_header=True,
    )
    assert "| ------------------ | --- | ------ |" in small

    # Wide prose column uses compact layout without hundreds of trailing spaces
    long_answer = "解决方案" * 30
    md = format_table_to_markdown(
        [["标签", "解决方案"], ["费控", "短答"], ["费控", long_answer]],
        has_header=True,
    )
    lines = md.splitlines()
    assert lines[0] == "| 标签 | 解决方案 |"
    assert lines[1] == "| --- | --- |"
    assert lines[2] == "| 费控 | 短答 |"
    assert len(lines[2]) < 30


def test_parse_wiki_space_urls():
    assert FeishuAccessor._parse_feishu_url(
        "https://xcn4e0le81w4.feishu.cn/wiki/space/7719783817887730690"
    ) == ("wiki_space", "7719783817887730690")
    assert FeishuAccessor._parse_feishu_url(
        "https://xcn4e0le81w4.feishu.cn/wiki/settings/7719783817887730690?tab=members"
    ) == ("wiki_space", "7719783817887730690")


def test_should_include_source_url_strict_boolean():
    accessor = _make_accessor(FeishuConfig(app_id="cli_test", app_secret="sec_test"))
    assert accessor._should_include_source_url({"feishu_include_source_url": True}) is True
    assert accessor._should_include_source_url({"feishu_include_source_url": False}) is False
    assert accessor._should_include_source_url({"feishu_include_source_url": None}) is False
    for bad in ("false", "0", "true", 1, 0):
        with pytest.raises(InvalidArgumentError):
            accessor._should_include_source_url({"feishu_include_source_url": bad})


def test_understanding_api_rejects_direct_submit_for_wiki_space():
    for url in (
        "https://xcn4e0le81w4.feishu.cn/wiki/space/7719783817887730690",
        "https://xcn4e0le81w4.feishu.cn/wiki/settings/7719783817887730690",
    ):
        assert (
            UnderstandingAPI.can_submit_url_directly(
                url,
                lark_file={"user_access_token": "u-token"},
            )
            is False
        )


def test_wiki_space_partial_failure_reports_folder_skipped_items_and_is_temporary(monkeypatch):
    accessor = _make_accessor(
        FeishuConfig(app_id="cli_test", app_secret="sec_test", include_source_url=True)
    )
    monkeypatch.setattr(accessor, "_fetch_wiki_space_name", lambda sid, **k: "对客技术资料库")
    monkeypatch.setattr(
        accessor,
        "_list_wiki_node_children",
        lambda sid, parent, **k: (
            [
                _FeishuWikiTreeNode("tok_a", sid, "文档A", "docx", "doc_a"),
                _FeishuWikiTreeNode("tok_b", sid, "文档B", "docx", "doc_b"),
            ]
            if not parent
            else []
        ),
    )

    async def fake_fetch(url, **kwargs):
        if "doc_b" in url:
            raise PermissionError("403 forbidden")
        return FeishuDocument(
            doc_type="docx",
            token="doc_a",
            markdown_content="# 文档A\n\n正文",
            title="文档A",
            meta={},
        )

    monkeypatch.setattr(accessor, "_fetch_document", fake_fetch)

    res = asyncio.run(
        accessor.access("https://xcn4e0le81w4.feishu.cn/wiki/space/7719783817887730690")
    )
    try:
        assert res.is_temporary is True
        assert res.meta["feishu_include_source_url"] is True
        skipped = DirectoryParser._source_skipped_items(res.meta, res.path)
        assert len(skipped) == 1
        assert skipped[0]["token"] == "doc_b"
        assert skipped[0]["status"] == "failed"
        doc_a_md = (res.path / "文档A.md").read_text(encoding="utf-8")
        assert 'source_url: "https://xcn4e0le81w4.feishu.cn/wiki/tok_a"' in doc_a_md
        # Manifest must NOT be written prematurely before directory filtering
        assert not (res.path / "_feishu_sources.md").exists()
    finally:
        res.cleanup()


def test_drive_folder_propagates_include_source_url(monkeypatch):
    accessor = _make_accessor(
        FeishuConfig(app_id="cli_test", app_secret="sec_test", include_source_url=True)
    )
    monkeypatch.setattr(accessor, "_drive_folder_display_name", lambda tok, **k: "共享目录")
    monkeypatch.setattr(
        accessor,
        "_list_drive_folder_children",
        lambda tok, **k: [
            {
                "type": "docx",
                "token": "doc_folder_1",
                "name": "说明文档",
                "url": "https://xcn4e0le81w4.feishu.cn/docx/doc_folder_1",
            }
        ],
    )

    async def fake_fetch(url, **kwargs):
        return FeishuDocument(
            doc_type="docx",
            token="doc_folder_1",
            markdown_content="# 说明文档\n\n内容",
            title="说明文档",
            meta={},
        )

    monkeypatch.setattr(accessor, "_fetch_document", fake_fetch)

    res = asyncio.run(accessor.access("https://xcn4e0le81w4.feishu.cn/drive/folder/fld_123"))
    try:
        assert res.meta["feishu_include_source_url"] is True
        md = (res.path / "说明文档.md").read_text(encoding="utf-8")
        assert 'source_url: "https://xcn4e0le81w4.feishu.cn/docx/doc_folder_1"' in md
    finally:
        res.cleanup()


@pytest.mark.asyncio
async def test_directory_parser_generates_manifest_after_exclude_filter(monkeypatch, tmp_path):
    from unittest.mock import AsyncMock, patch

    from openviking.parse.parsers.base_parser import BaseParser
    from openviking_cli.utils.config.open_viking_config import (
        OpenVikingConfig,
        OpenVikingConfigSingleton,
    )

    cfg = OpenVikingConfig()
    monkeypatch.setattr(OpenVikingConfigSingleton, "_instance", cfg)
    monkeypatch.setattr("openviking_cli.utils.config.get_openviking_config", lambda: cfg)

    class _FakeFS:
        def create_temp_uri(self):
            return "viking://temp/dir_manifest_test"

        async def mkdir(self, path, exist_ok=True, ctx=None):
            return None

        async def write(self, uri, data, ctx=None):
            return uri

        async def write_file(self, uri, content, ctx=None):
            return None

        async def write_file_bytes(self, uri, content, ctx=None):
            return None

        async def delete_temp(self, uri, ctx=None):
            return None

    root = tmp_path / "space"
    root.mkdir()
    kept = root / "Public.md"
    excluded = root / "Excluded.md"
    kept.write_text("# Public\n\nhello", encoding="utf-8")
    excluded.write_text("# Secret\n\ntop secret", encoding="utf-8")

    plan = FeishuImportPlan(root=root)
    plan.add(kept, "https://xcn4e0le81w4.feishu.cn/wiki/tok_pub", "tok_pub", "markdown")
    plan.add(excluded, "https://xcn4e0le81w4.feishu.cn/wiki/tok_sec", "tok_sec", "markdown")

    fake_single = AsyncMock(return_value={"ok": True, "meta": {}, "error": None})

    with (
        patch.object(BaseParser, "_get_viking_fs", return_value=_FakeFS()),
        patch.object(DirectoryParser, "_process_single_file", new=fake_single),
    ):
        result = await DirectoryParser().parse(
            str(root),
            exclude="Excluded.md",
            _feishu_import_plan=plan,
            _source_meta={"feishu_include_source_url": True},
        )

    assert result.success
    manifest = root / "_feishu_sources.md"
    assert manifest.exists()
    content = manifest.read_text(encoding="utf-8")
    assert "Public.md" in content
    assert "https://xcn4e0le81w4.feishu.cn/wiki/tok_pub" in content
    assert "Excluded.md" not in content
    assert "tok_sec" not in content


@pytest.mark.asyncio
async def test_text_embedding_handler_uses_async_multimodal_on_account_bound_embedder():
    from openviking.config.embedding import AccountBoundEmbedder
    from openviking.models.embedder.base import EmbedResult
    from openviking.storage.queuefs.named_queue import ProcessOutcome

    captured = []

    class FakeMultimodalAccountBound(AccountBoundEmbedder):
        def __init__(self):
            pass

        async def supports_multimodal_async(self) -> bool:
            return True

        async def embed_compatible(self, content, is_query: bool = False):
            captured.append(content)
            return EmbedResult(dense_vector=[0.1, 0.2])

    class FakeProvider:
        def bind(self, account_id: str):
            return FakeMultimodalAccountBound()

    class FakeVikingDB:
        has_queue_manager = False
        is_closing = False
        uses_content_field = False

        async def account_uses_content_field(self, account_id: str) -> bool:
            return False

        async def get_strict(self, ids, *, ctx=None):
            return []

        async def upsert(self, data, *, ctx=None, options=None):
            return data.get("id") or "rec_1"

    handler = TextEmbeddingHandler(FakeVikingDB(), embedding_provider=FakeProvider())
    img_payload = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]
    msg = EmbeddingMsg(
        message=img_payload,
        context_data={
            "account_id": "AIRS-PROD",
            "uri": "viking://resources/docs/scan.png",
            "name": "scan.png",
            "context_type": "resource",
        },
    )
    res = await handler.on_dequeue({"data": msg.to_json()})
    assert res.outcome is ProcessOutcome.SUCCESS
    assert captured == [img_payload]


def test_download_image_logs_safe_info_on_403(monkeypatch):
    accessor = _make_accessor(
        FeishuConfig(app_id="cli_test", app_secret="sec_test", download_images=True)
    )
    fake_client = SimpleNamespace(request=MagicMock())
    monkeypatch.setattr(accessor, "_get_client", lambda **k: fake_client)
    fake_resp = SimpleNamespace(
        success=lambda: False,
        code=99991672,
        msg="Upstream raw secret detail",
        raw=SimpleNamespace(status_code=403, content=b""),
    )
    monkeypatch.setattr(accessor, "_call_api", lambda *a, **k: fake_resp)

    logged = []
    monkeypatch.setattr(
        feishu_accessor_mod.logger,
        "info",
        lambda msg, *args, **kwargs: logged.append((msg, args, kwargs)),
    )

    result = accessor._download_image("img_tok_403")
    assert result is None
    assert len(logged) == 1
    msg, _args, kwargs = logged[0]
    assert "docs:document.media:download" in msg
    assert "Upstream raw secret detail" not in msg
    assert kwargs["extra"]["http_status_code"] == 403
    assert kwargs["extra"]["degraded"] is True


def test_resolve_non_empty_embedding_input_fallbacks():
    msg_ok = EmbeddingMsg(
        message="hello world",
        context_data={"account_id": "default", "uri": "viking://resources/a.md", "name": "a.md"},
    )
    assert TextEmbeddingHandler._resolve_non_empty_embedding_input(msg_ok) == "hello world"

    # Prefer filename / URI basename over serialized JSON metadata in description
    msg_img_json_desc = EmbeddingMsg(
        message=[{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}}],
        context_data={
            "account_id": "default",
            "uri": "viking://resources/docs/invoice.jpg",
            "description": '{"file_info":{"size":631}}',
        },
    )
    assert (
        TextEmbeddingHandler._resolve_non_empty_embedding_input(
            msg_img_json_desc, supports_multimodal=False
        )
        == "invoice.jpg"
    )
    assert (
        TextEmbeddingHandler._resolve_non_empty_embedding_input(
            msg_img_json_desc, supports_multimodal=True
        )
        == msg_img_json_desc.message
    )

    # Empty string with empty context_data returns None (skip cleanly)
    msg_none = EmbeddingMsg(message="", context_data={"account_id": "default"})
    assert TextEmbeddingHandler._resolve_non_empty_embedding_input(msg_none) is None


def test_account_bound_embedder_multimodal_capability_used():
    from openviking.config.embedding import AccountBoundEmbedder
    from openviking.models.embedder.base import embedder_supports_multimodal

    class FakeAccountBound(AccountBoundEmbedder):
        def __init__(self):
            pass

        async def supports_multimodal_async(self) -> bool:
            return True

    proxy = FakeAccountBound()
    assert getattr(proxy, "supports_multimodal", False) is False
    assert asyncio.run(embedder_supports_multimodal(proxy)) is True
