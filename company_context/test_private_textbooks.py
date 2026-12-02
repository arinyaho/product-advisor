import asyncio
import base64
import io
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch
import httpx
import pytest

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from company_context import private_textbooks as private


def cli(root, command, payload=None):
    return subprocess.run([sys.executable, str(Path(private.__file__)), '--root', str(root), command], input=json.dumps(payload) if payload is not None else None, text=True, capture_output=True)


def synthetic_pdf(title=None):
    writer = PdfWriter()
    if title is not None:
        writer.add_metadata({"/Title": title})
    page = writer.add_blank_page(width=612, height=792)
    n = NameObject
    page[n("/Resources")] = DictionaryObject({
        n("/Font"): DictionaryObject({
            n("/F1"): DictionaryObject({n("/Type"): n("/Font"), n("/Subtype"): n("/Type1"),
                                         n("/BaseFont"): n("/Helvetica")}),
        }),
    })
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 72 740 Td (A pilot tests customer willingness to pay.) Tj ET")
    page[n("/Contents")] = stream
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


@pytest.mark.parametrize("embedded, filename, expected", [
    ("  Test   textbook  ", "different.pdf", "Test textbook"),
    (None, "파일 제목.pdf", "파일 제목"),
])
def test_pdf_upload_without_title_uses_metadata_or_filename(tmp_path, embedded, filename, expected):
    result = cli(tmp_path, "upload", {"filename": filename, "content": base64.b64encode(synthetic_pdf(embedded)).decode()})
    assert result.returncode == 0
    assert json.loads(result.stdout)["books"][0]["title"] == expected


def test_epub_upload_without_title_uses_package_metadata(tmp_path):
    import zipfile
    content = io.BytesIO()
    with zipfile.ZipFile(content, "w") as archive:
        archive.writestr("META-INF/container.xml", '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="OEBPS/book.opf"/></rootfiles></container>')
        archive.writestr("OEBPS/book.opf", '<package xmlns="http://www.idpf.org/2007/opf"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>EPUB title</dc:title></metadata></package>')
        archive.writestr("OEBPS/chapter.xhtml", "<p>Some synthetic text.</p>")
    result = cli(tmp_path, "upload", {"filename": "different.epub", "content": base64.b64encode(content.getvalue()).decode()})
    assert result.returncode == 0
    assert json.loads(result.stdout)["books"][0]["title"] == "EPUB title"


def test_edit_existing_book_title_and_optional_doi_preserves_source(tmp_path):
    uploaded = cli(tmp_path, "upload", {"filename": "book.pdf", "content": base64.b64encode(synthetic_pdf()).decode()})
    old = json.loads(uploaded.stdout)["books"][0]
    result = cli(tmp_path, "edit-book", {"id": old["id"], "title": "Revised title", "doi": "https://doi.org/10.1234/example"})
    assert result.returncode == 0
    book = json.loads(result.stdout)["books"][0]
    assert book == old | {"title": "Revised title", "doi": "10.1234/example"}
    assert private.records(tmp_path, [book])["records"][0]["doi"] == "10.1234/example"
    invalid = cli(tmp_path, "edit-book", {"id": old["id"], "title": "Invalid", "doi": "not-a-doi"})
    assert invalid.returncode != 0
    assert private.status(tmp_path)["books"] == [book]
    cleared = cli(tmp_path, "edit-book", {"id": old["id"], "doi": ""})
    assert json.loads(cleared.stdout)["books"][0] == old | {"title": "Revised title"}
    authors = ["Ada Lovelace", "Research Group, Inc."]
    result = cli(tmp_path, "edit-book", {"id": old["id"], "authors": authors})
    assert result.returncode == 0
    book = json.loads(result.stdout)["books"][0]
    assert book["authors"] == authors
    assert private.records(tmp_path, [book])["records"][0]["authors"] == authors
    revised = cli(tmp_path, "edit-book", {"id": old["id"], "title": "Retitled book"})
    assert json.loads(revised.stdout)["books"][0]["authors"] == authors
    result = cli(tmp_path, "edit-book", {"id": old["id"], "isbn": "ISBN: 0-8044-2957-x"})
    assert result.returncode == 0
    book = json.loads(result.stdout)["books"][0]
    assert book["isbn"] == "080442957X"
    assert private.records(tmp_path, [book])["records"][0]["isbn"] == "080442957X"
    invalid = cli(tmp_path, "edit-book", {"id": old["id"], "isbn": "9780262033849"})
    assert invalid.returncode != 0
    assert private.status(tmp_path)["books"] == [book]
    cleared = cli(tmp_path, "edit-book", {"id": old["id"], "isbn": "", "doi": "10.1234/example"})
    assert json.loads(cleared.stdout)["books"][0] == {k: v for k, v in book.items() if k != "isbn"} | {"doi": "10.1234/example"}


def test_settings_and_upload_never_return_credentials(tmp_path):
    settings = {'chat_url': 'http://127.0.0.1:11434/v1', 'embedding_url': 'http://127.0.0.1:11434/v1', 'chat_model': 'chat', 'embedding_model': 'embed', 'dimensions': 3, 'chat_key': 'synthetic-secret'}
    result = cli(tmp_path, 'settings', settings)
    assert result.returncode == 0 and 'synthetic-secret' not in result.stdout + result.stderr
    assert json.loads(result.stdout)['settings']['chat_key_set']
    settings.pop('chat_key')
    assert json.loads(cli(tmp_path, 'settings', settings).stdout)['settings']['chat_key_set']
    settings['chat_key'] = ''
    assert not json.loads(cli(tmp_path, 'settings', settings).stdout)['settings']['chat_key_set']
    bad = cli(tmp_path, 'upload', {'filename': '../x.pdf', 'title': 'x', 'content': base64.b64encode(b'%PDF-test').decode()})
    assert bad.returncode != 0
    broken = cli(tmp_path, 'upload', {'filename': 'bad.pdf', 'title': 'Bad', 'content': base64.b64encode(b'%PDF-test').decode()})
    assert json.loads(broken.stdout)['error'] == 'invalid_book'
    good = cli(tmp_path, 'upload', {'filename': 'x.pdf', 'title': 'x', 'content': base64.b64encode(synthetic_pdf()).decode()})
    assert len(json.loads(good.stdout)['books']) == 1
    assert tmp_path.stat().st_mode & 0o077 == 0


def test_no_index_and_failed_build_preserve_active(tmp_path):
    assert json.loads(cli(tmp_path, 'search', {'query': 'test'}).stdout)['retrieval']['status'] == 'not_configured'
    private.write(tmp_path / 'active.json', {'version': 'a' * 32})
    result = cli(tmp_path, 'build')
    assert result.returncode != 0
    assert json.loads((tmp_path / 'active.json').read_text())['version'] == 'a' * 32


def test_public_endpoint_rejected():
    with patch.dict('os.environ', {'PRODUCT_ADVISOR_MODEL_BASES': 'https://example.com/v1'}):
        try:
            private.allowed('https://example.com/v1')
        except ValueError:
            pass
        else:
            raise AssertionError('Public model address accepted')


def test_openrouter_is_an_explicit_default_with_zdr_for_both_roles(tmp_path):
    with patch.dict("os.environ", {"PRODUCT_ADVISOR_MODEL_BASES": f"{private.LOCAL_OLLAMA},{private.OPENROUTER}"}):
        state = private.status(tmp_path)
        assert state["openrouter_enabled"]
        assert state["settings"]["chat_model"] == "anthropic/claude-haiku-5.5"
        assert state["settings"]["embedding_model"] == "qwen/qwen3-embedding-4b"
        assert state["settings"]["dimensions"] == 2560
        keys = {"chat_key": "synthetic-chat", "embedding_key": "synthetic-embedding"}
        config = private.model_config(dict(private.defaults(), **keys), tmp_path)
        assert config["external_provider"] == "openrouter"
        models = private.TextbookModels(config)
        with patch.object(private.context.Models, "request", new_callable=AsyncMock) as request:
            for kind in ("chat", "embedding"):
                asyncio.run(models.request(kind, "/test", {"model": config[kind + "_model"]}))
                assert request.await_args.args[2]["provider"] == {"zdr": True, "data_collection": "deny"}
    with patch.dict("os.environ", {"PRODUCT_ADVISOR_MODEL_BASES": private.LOCAL_OLLAMA}):
        assert not private.status(tmp_path)["openrouter_enabled"]
        assert private.defaults()["chat_url"] == private.LOCAL_OLLAMA


def test_endpoint_change_does_not_reuse_existing_credential(tmp_path):
    with patch.dict("os.environ", {"PRODUCT_ADVISOR_MODEL_BASES": f"{private.LOCAL_OLLAMA},{private.OPENROUTER}"}):
        local = dict(private.OPENROUTER_DEFAULT, chat_url=private.LOCAL_OLLAMA, chat_key="synthetic-local")
        assert json.loads(cli(tmp_path, "settings", local).stdout)["settings"]["chat_key_set"]
        result = cli(tmp_path, "settings", private.OPENROUTER_DEFAULT)
        assert result.returncode == 0
        assert not json.loads(result.stdout)["settings"]["chat_key_set"]


def test_connection_probe_targets_requested_role_without_saving(tmp_path):
    approved = f"{private.LOCAL_OLLAMA},{private.OPENROUTER}"
    with patch.dict("os.environ", {"PRODUCT_ADVISOR_MODEL_BASES": approved}):
        saved = dict(private.OPENROUTER_DEFAULT, embedding_backup_url=private.LOCAL_OLLAMA,
                     embedding_backup_key="synthetic-backup")
        private.write(tmp_path / "settings.json", saved)
        def respond(request):
            assert str(request.url) == private.LOCAL_OLLAMA + "/embeddings"
            assert request.headers["Authorization"] == "Bearer synthetic-backup"
            payload = json.loads(request.content)
            assert payload["model"] == saved["embedding_model"]
            assert payload["input"] == ["Product Advisor connection test."]
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1, 0, 0]}]})
        with patch.object(private.context, "httpx", wraps=httpx) as client:
            client.AsyncClient.side_effect = lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(respond), **kw)
            result = asyncio.run(private.test_connection(tmp_path, {
                "role": "embedding_backup", "url": private.LOCAL_OLLAMA,
                "model": saved["embedding_model"], "dimensions": 3,
            }))
        assert result == {"ok": True, "role": "embedding_backup", "dimensions": 3}
        assert private.read(tmp_path / "settings.json", {}) == saved
        assert list(tmp_path.iterdir()) == [tmp_path / "settings.json"]


@pytest.mark.parametrize("primary_status, expect_backup", [(None, True), (429, True), (503, True), (401, False), (200, False)])
def test_embedding_fallback_only_retries_transient_errors(tmp_path, primary_status, expect_backup):
    with patch.dict("os.environ", {"PRODUCT_ADVISOR_MODEL_BASES": f"{private.LOCAL_OLLAMA},{private.OPENROUTER}"}):
        settings = dict(private.OPENROUTER_DEFAULT, dimensions=3, chat_key="synthetic-chat",
                        embedding_key="synthetic-primary", embedding_backup_url=private.LOCAL_OLLAMA,
                        embedding_backup_key="synthetic-secondary")
        config = private.model_config(settings, tmp_path)
        models = private.TextbookModels(config)
        calls = []

        def respond(request):
            payload = json.loads(request.content)
            calls.append((str(request.url), request.headers.get("Authorization"), payload["model"]))
            if request.url.host == "openrouter.ai":
                if primary_status is None:
                    raise httpx.ReadTimeout("synthetic timeout", request=request)
                if primary_status == 200:
                    return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1, 0]}]})
                return httpx.Response(primary_status, json={})
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1, 0, 0]}]})

        async_client = lambda **kwargs: httpx.AsyncClient(transport=httpx.MockTransport(respond), **kwargs)
        with patch.object(private.context, "httpx", wraps=httpx) as client:
            client.AsyncClient.side_effect = async_client
            if expect_backup:
                assert asyncio.run(models.embed(["synthetic"])).tolist() == [[1, 0, 0]]
                assert not models.failed
            else:
                with pytest.raises(RuntimeError):
                    asyncio.run(models.embed(["synthetic"]))
        assert [call[1] for call in calls] == (["Bearer synthetic-primary", "Bearer synthetic-secondary"]
                                              if expect_backup else ["Bearer synthetic-primary"])
        assert {call[2] for call in calls} == {settings["embedding_model"]}


def test_epub_local_text_and_duplicate(tmp_path):
    import zipfile
    data = io.BytesIO()
    with zipfile.ZipFile(data, 'w') as archive:
        archive.writestr('chapter.xhtml', '<html><body><h1>Example</h1><p>Local text</p><script>hidden</script></body></html>')
    request = {'filename': 'Book.epub', 'content': base64.b64encode(data.getvalue()).decode()}
    first = cli(tmp_path, 'upload', request)
    books = json.loads(first.stdout)['books']
    assert books[0]["title"] == "Book"
    snapshot = private.records(tmp_path, books)
    assert 'Local text' in snapshot['records'][0]['text']
    assert 'hidden' not in snapshot['records'][0]['text']
    assert snapshot['records'][0]['section'] == 'chapter.xhtml'
    assert json.loads(cli(tmp_path, 'upload', request).stdout)['error'] == 'duplicate_book'


def test_staged_large_epub_and_records(tmp_path):
    import uuid
    import zipfile
    incoming = tmp_path / '.bizmap-incoming'
    incoming.mkdir()
    transfer = str(uuid.uuid4())
    source = incoming / transfer
    with zipfile.ZipFile(source, 'w', compression=zipfile.ZIP_STORED) as archive:
        archive.writestr('chapter.xhtml', '<p>Extractable textbook text.</p>')
        with archive.open('image.bin', 'w') as image:
            for _ in range(21):
                image.write(b'x' * (1024 * 1024))
    result = cli(tmp_path, 'upload', {'filename': 'large.epub', 'transfer': transfer})
    assert result.returncode == 0, result.stdout
    book = json.loads(result.stdout)['books'][0]
    assert not source.exists()
    assert 'Extractable textbook text' in private.records(tmp_path, [book])['records'][0]['text']


def test_staged_upload_rejects_paths_and_symlinks(tmp_path):
    import uuid
    incoming = tmp_path / '.bizmap-incoming'
    incoming.mkdir()
    target = tmp_path / 'outside.pdf'
    target.write_bytes(synthetic_pdf())
    transfer = str(uuid.uuid4())
    (incoming / transfer).symlink_to(target)
    for value in (transfer, '../outside.pdf', str(target), transfer.upper()):
        result = cli(tmp_path, 'upload', {'filename': 'book.pdf', 'transfer': value})
        assert json.loads(result.stdout)['error'] == 'invalid_book'


def test_staged_upload_rejects_fifo_and_oversized_chapter(tmp_path):
    import os
    import uuid
    import zipfile
    incoming = tmp_path / '.bizmap-incoming'
    incoming.mkdir()
    transfer = str(uuid.uuid4())
    os.mkfifo(incoming / transfer)
    result = cli(tmp_path, 'upload', {'filename': 'book.pdf', 'transfer': transfer})
    assert json.loads(result.stdout)['error'] == 'invalid_book'
    assert (incoming / transfer).exists()
    (incoming / transfer).unlink()
    with zipfile.ZipFile(incoming / transfer, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        with archive.open('chapter.xhtml', 'w') as chapter:
            for _ in range(81):
                chapter.write(b'x' * (1024 * 1024))
    result = cli(tmp_path, 'upload', {'filename': 'book.epub', 'transfer': transfer})
    assert json.loads(result.stdout)['error'] == 'invalid_book'
    assert (incoming / transfer).exists()


def test_active_membership_legacy_cache_and_unknown_evidence(tmp_path):
    old_id, new_id, version = 'a' * 32, 'b' * 32, 'c' * 32
    private.write(tmp_path / 'books.json', [{'id': old_id}, {'id': new_id}])
    assert [b['indexed'] for b in private.status(tmp_path)['books']] == [False, False]
    index = tmp_path / 'generations' / version / 'index'
    index.mkdir(parents=True)
    snapshot = {'principal': 'private-textbook-owner', 'records': [
        {'source_id': f'{old_id}:1:0', 'text': 'private body'}]}
    private.write(index / 'snapshot.json', snapshot)
    private.write(index / 'ready.json', {'snapshot': private.context.digest(snapshot),
                  'principal': snapshot['principal'], 'source_count': 1})
    private.write(tmp_path / 'active.json', {'version': version})
    state = private.status(tmp_path)
    assert [b['indexed'] for b in state['books']] == [True, False]
    assert 'private body' not in json.dumps(state)
    metadata = index.parent / 'membership.json'
    assert metadata.stat().st_mode & 0o077 == 0
    (index / 'snapshot.json').unlink()
    assert [b['indexed'] for b in private.status(tmp_path)['books']] == [True, False]
    metadata.unlink()
    assert [b['indexed'] for b in private.status(tmp_path)['books']] == [None, None]
    private.write(index / 'snapshot.json', {'records': [{'source_id': f'{old_id}:invalid:0'}]})
    assert [b['indexed'] for b in private.status(tmp_path)['books']] == [None, None]
