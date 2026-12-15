import asyncio
import base64
import io
import json
import subprocess
import sys
import threading
import zipfile
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import AsyncMock, patch
import httpx
import pytest

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from company_context import private_textbooks as private
from company_context.test_native import SyntheticModels

LOCAL = "http://ollama:11434/v1"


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
        archive.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        archive.writestr("META-INF/container.xml", '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="OEBPS/book.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
        archive.writestr("OEBPS/book.opf", '<package xmlns="http://www.idpf.org/2007/opf"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>EPUB title</dc:title></metadata><manifest><item id="chapter" href="chapter.xhtml" media-type="application/xhtml+xml"/></manifest><spine><itemref idref="chapter"/></spine></package>')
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


@pytest.mark.parametrize("url", ["http://ollama:11434/v1", "https://api.example.com/v1"])
def test_any_http_endpoint_is_accepted(url):
    assert private.allowed(url) == url


@pytest.mark.parametrize("url", ["ftp://h/v1", "https://u:p@h/v1", "https://h/v1?x=1", "https://h/v1#f", ""])
def test_malformed_endpoints_are_rejected(url):
    with pytest.raises(ValueError, match="http or https URL without credentials, query or fragment"):
        private.allowed(url)


def test_openrouter_requests_carry_zdr_for_both_roles(tmp_path):
    keys = {"chat_key": "synthetic-chat", "embedding_key": "synthetic-embedding"}
    config = private.model_config(dict(private.OPENROUTER_DEFAULT, **keys))
    assert config["external_provider"] == "openrouter"
    models = private.TextbookModels(config)
    with patch.object(private.context.Models, "request", new_callable=AsyncMock) as request:
        for kind in ("chat", "embedding"):
            asyncio.run(models.request(kind, "/test", {"model": config[kind + "_model"]}))
            assert request.await_args.args[2]["provider"] == {"zdr": True, "data_collection": "deny"}


def test_defaults_are_empty_until_the_administrator_connects_a_model(tmp_path):
    assert private.defaults() == {"chat_url": "", "embedding_url": "", "chat_model": "", "embedding_model": "", "dimensions": 0}
    assert private.status(tmp_path)["settings"]["chat_url"] == ""


def test_the_answer_model_is_a_separate_optional_setting(tmp_path):
    assert private.status(tmp_path)["settings"]["answer_model"] == ""
    settings = dict(private.OPENROUTER_DEFAULT, answer_model="vendor/answerer", chat_key="synthetic-chat", embedding_key="synthetic-embedding")
    assert json.loads(cli(tmp_path, "settings", settings).stdout)["settings"]["answer_model"] == "vendor/answerer"
    settings.pop("answer_model")
    assert json.loads(cli(tmp_path, "settings", settings).stdout)["settings"]["answer_model"] == "vendor/answerer"
    assert json.loads(cli(tmp_path, "settings", dict(settings, answer_model="  ")).stdout)["settings"]["answer_model"] == ""
    for invalid in (5, "x" * 513):
        assert cli(tmp_path, "settings", dict(settings, answer_model=invalid)).returncode != 0


def test_endpoint_change_does_not_reuse_existing_credential(tmp_path):
    local = dict(private.OPENROUTER_DEFAULT, chat_url=LOCAL, chat_key="synthetic-local")
    assert json.loads(cli(tmp_path, "settings", local).stdout)["settings"]["chat_key_set"]
    result = cli(tmp_path, "settings", private.OPENROUTER_DEFAULT)
    assert result.returncode == 0
    assert not json.loads(result.stdout)["settings"]["chat_key_set"]


def test_connection_probe_targets_requested_role_without_saving(tmp_path):
    saved = dict(private.OPENROUTER_DEFAULT, embedding_backup_url=LOCAL,
                 embedding_backup_key="synthetic-backup")
    private.write(tmp_path / "settings.json", saved)
    def respond(request):
        assert str(request.url) == LOCAL + "/embeddings"
        assert request.headers["Authorization"] == "Bearer synthetic-backup"
        payload = json.loads(request.content)
        assert payload["model"] == saved["embedding_model"]
        assert payload["input"] == ["Product Advisor connection test."]
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1, 0, 0]}]})
    with patch.object(private.context, "httpx", wraps=httpx) as client:
        client.AsyncClient.side_effect = lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(respond), **kw)
        result = asyncio.run(private.test_connection(tmp_path, {
            "role": "embedding_backup", "url": LOCAL,
            "model": saved["embedding_model"], "dimensions": 3,
        }))
    assert result == {"ok": True, "role": "embedding_backup", "dimensions": 3}
    assert private.read(tmp_path / "settings.json", {}) == saved
    assert list(tmp_path.iterdir()) == [tmp_path / "settings.json"]


@pytest.mark.parametrize("primary_status, expect_backup", [(None, True), (429, True), (503, True), (401, False), (200, False)])
def test_embedding_fallback_only_retries_transient_errors(tmp_path, primary_status, expect_backup):
    settings = dict(private.OPENROUTER_DEFAULT, dimensions=3, chat_key="synthetic-chat",
                    embedding_key="synthetic-primary", embedding_backup_url=LOCAL,
                    embedding_backup_key="synthetic-secondary")
    config = private.model_config(settings)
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


def test_private_build_suppresses_native_diagnostics(tmp_path):
    settings = private.DEFAULT | {'chat_url': LOCAL, 'embedding_url': LOCAL, 'chat_model': 'chat', 'embedding_model': 'embed', 'dimensions': 4}
    assert cli(tmp_path, 'settings', settings).returncode == 0
    assert cli(tmp_path, 'upload', {
        'filename': 'book.pdf', 'title': 'Textbook', 'content': base64.b64encode(synthetic_pdf()).decode(),
    }).returncode == 0
    result = subprocess.run(
        [sys.executable, '-c', """
import logging
import runpy
from company_context import context

async def fail(*args):
    logging.getLogger('lightrag').error('Private diagnostic')
    raise RuntimeError

context.build = fail
runpy.run_module('company_context.private_textbooks', run_name='__main__')
""", '--root', str(tmp_path), 'build'],
        text=True, capture_output=True,
    )
    assert json.loads(result.stdout) == {'error': 'model_or_index_failed'}
    # The native logger captures stderr on import, before the CLI redirects it.
    assert 'Private diagnostic' not in result.stderr


def test_build_with_short_first_page_publishes_and_preserves_citations(tmp_path, monkeypatch):
    settings = private.DEFAULT | {'chat_url': LOCAL, 'embedding_url': LOCAL, 'chat_model': 'chat', 'embedding_model': 'embed', 'dimensions': 4}
    assert cli(tmp_path, 'settings', settings).returncode == 0
    data = synthetic_pdf()
    assert cli(tmp_path, 'upload', {
        'filename': 'book.pdf', 'title': 'Textbook', 'content': base64.b64encode(data).decode(),
    }).returncode == 0
    epub = epub_archive('<p>A pilot measures the result.</p>')
    assert cli(tmp_path, 'upload', {
        'filename': 'book.epub', 'title': 'EPUB', 'content': base64.b64encode(epub).decode(),
    }).returncode == 0
    extract = private.textbook_pages

    def pages(filename, content, **kwargs):
        if filename.endswith('.pdf'):
            yield '1', None
        yield from extract(filename, content, **kwargs)

    monkeypatch.setattr(private, 'textbook_pages', pages)
    monkeypatch.setattr(private.context.Models, 'extract', SyntheticModels.extract)
    monkeypatch.setattr(private.context.Models, 'embed', SyntheticModels.embed)

    async def exercise():
        built = await private.build(tmp_path)
        found = await private.search(tmp_path, {'query': 'pilot', 'mode': 'naive'})
        assert found['retrieval']['index_version'] == built['active_version']
        assert {(row['location']['pdf_page'], row['section']) for row in found['results']} == {
            (1, None), (2, None), (None, 'chapter.xhtml'),
        }

    asyncio.run(exercise())


def epub_archive(markup, *, include_mimetype=True):
    data = io.BytesIO()
    with zipfile.ZipFile(data, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        if include_mimetype:
            archive.writestr('mimetype', 'application/epub+zip', compress_type=zipfile.ZIP_STORED)
        archive.writestr('META-INF/container.xml', '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="book.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
        archive.writestr('book.opf', '<package xmlns="http://www.idpf.org/2007/opf"><manifest><item id="chapter" href="chapter.xhtml" media-type="application/xhtml+xml"/></manifest><spine><itemref idref="chapter"/></spine></package>')
        archive.writestr('chapter.xhtml', markup)
    return data.getvalue()


def test_epub_local_text_and_duplicate(tmp_path):
    content = epub_archive(
        '<html><head><title>Example</title></head><body>Intro<h3>Chapter</h3>'
        '<p>Local text<br/>Second line</p><script>hidden</script></body></html>'
    )
    request = {'filename': 'book.epub', 'title': 'Book', 'content': base64.b64encode(content).decode()}
    first = cli(tmp_path, 'upload', request)
    books = json.loads(first.stdout)['books']
    assert books[0]["title"] == "Book"
    snapshot = private.records(tmp_path, books)
    assert snapshot['records'][0]['text'].splitlines() == ['Example', 'Intro', 'Chapter', 'Local text', 'Second line']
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
        archive.writestr('mimetype', 'application/epub+zip')
        archive.writestr('META-INF/container.xml', '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="book.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
        archive.writestr('book.opf', '<package xmlns="http://www.idpf.org/2007/opf"><manifest><item id="chapter" href="chapter.xhtml" media-type="application/xhtml+xml"/></manifest><spine><itemref idref="chapter"/></spine></package>')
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


def test_upload_rejects_a_zip_without_an_epub_signature(tmp_path):
    content = epub_archive('<p>Some content</p>', include_mimetype=False)
    response = cli(tmp_path, 'upload', {
        'filename': 'archive.epub', 'title': 'Archive', 'content': base64.b64encode(content).decode(),
    })
    assert response.returncode == 1
    assert json.loads(response.stdout) == {'error': 'invalid_book'}


def test_epub_records_skip_whitespace_only_slices(tmp_path):
    content = epub_archive('<p>Visible text' + ' ' * 1_900_000 + '</p>')
    response = cli(tmp_path, 'upload', {
        'filename': 'book.epub', 'title': 'Book', 'content': base64.b64encode(content).decode(),
    })
    assert response.returncode == 0
    books = json.loads(response.stdout)['books']
    snapshot = private.records(tmp_path, books)
    assert len(snapshot['records']) == 1
    assert snapshot['records'][0]['text'].strip() == 'Visible text'


def test_epub_preserves_utf16_xhtml():
    markup = '<?xml version="1.0" encoding="UTF-16"?><p>교과서 본문</p>'
    content = epub_archive(markup.encode('utf-16'))
    assert list(private.textbook_pages('book.epub', content)) == [('교과서 본문\n', 'chapter.xhtml')]


def test_epub_preserves_blocks_and_omits_scripts_in_prefixed_xhtml():
    markup = (
        '<h:html xmlns:h="http://www.w3.org/1999/xhtml">'
        '<h:head><h:title>Example</h:title></h:head>'
        '<h:body><h:h3>Chapter</h:h3><h:p>Visible</h:p>'
        '<h:script>Hidden</h:script></h:body></h:html>'
    )
    content = epub_archive(markup)
    assert list(private.textbook_pages('book.epub', content)) == [
        ('Example\nChapter\nVisible\n', 'chapter.xhtml'),
    ]


@pytest.mark.parametrize('module,limit,threshold', [(private, 'MAX_CATALOG_CHARACTERS', 15),
                                                     (private.context, 'MAX_SNAPSHOT_RECORDS', 1)])
@pytest.mark.parametrize('legacy', [False, True])
def test_upload_rejects_catalog_growth_past_corpus_limits(tmp_path, monkeypatch, module, limit, threshold, legacy):
    monkeypatch.setattr(module, limit, threshold)
    monkeypatch.setattr(private.os, 'umask', lambda _: None)
    monkeypatch.setattr(sys, 'argv', ['private_textbooks.py', '--root', str(tmp_path), 'upload'])

    def upload(text):
        data = base64.b64encode(epub_archive(f'<p>{text}</p>')).decode()
        request = {'filename': 'book.epub', 'title': 'Book', 'content': data}
        monkeypatch.setattr(sys, 'stdin', io.StringIO(json.dumps(request)))
        return private.main()

    first = upload('First text')
    if legacy:
        private.write(tmp_path / 'books.json', first['books'])
    with pytest.raises(ValueError, match='Textbook catalog exceeds'):
        upload('Second text')
    assert private.status(tmp_path) == first
    assert len(list((tmp_path / 'uploads').iterdir())) == 1


def packaged_epub(items, spine, package_padding=''):
    data = io.BytesIO()
    with zipfile.ZipFile(data, 'w') as archive:
        archive.writestr('mimetype', 'application/epub+zip', compress_type=zipfile.ZIP_STORED)
        archive.writestr('META-INF/container.xml', '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="OPS/book.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
        manifest = ''.join(f'<item id="{i}" href="{href}" media-type="{media}" {props}/>' for i, href, media, props, _ in items)
        refs = ''.join(f'<itemref idref="{i}"/>' for i in spine)
        archive.writestr('OPS/book.opf', f'<package xmlns="http://www.idpf.org/2007/opf">{package_padding}<manifest>{manifest}</manifest><spine>{refs}</spine></package>')
        from urllib.parse import unquote
        for _, href, _, _, content in items:
            if not href.startswith(('http:', 'https:', '../')):
                archive.writestr('OPS/' + unquote(href), content)
    return data.getvalue()


def test_epub_spine_svg_cdata_and_navigation():
    content = packaged_epub([
        ('nav', 'nav.xhtml', 'application/xhtml+xml', 'properties="nav"', '<p>Navigation only</p>'),
        ('svg', 'image.svg', 'image/svg+xml', '', '<svg xmlns="http://www.w3.org/2000/svg"><text>SVG passage</text></svg>'),
        ('chapter', 'chapter%20one.xhtml', 'application/xhtml+xml', '', '<p><![CDATA[Visible CDATA]]><script>hidden</script></p>'),
    ], ['nav', 'svg', 'chapter'])
    pages = list(private.textbook_pages('book.epub', content))
    assert [section for _, section in pages] == ['OPS/image.svg', 'OPS/chapter one.xhtml']
    assert 'SVG passage' in pages[0][0]
    assert 'Visible CDATA' in pages[1][0]
    assert 'hidden' not in pages[1][0]


def test_upload_rejects_marker_only_and_navigation_only(tmp_path):
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, 'w') as archive:
        archive.writestr('mimetype', 'application/epub+zip', compress_type=zipfile.ZIP_STORED)
        archive.writestr('chapter.xhtml', '<p>Text</p>')
    nav = packaged_epub([('n', 'nav.xhtml', 'application/xhtml+xml', 'properties="nav"', '<p>Navigation</p>')], ['n'])
    for content in (raw.getvalue(), nav):
        response = cli(tmp_path, 'upload', {'filename': 'book.epub', 'title': 'Book', 'content': base64.b64encode(content).decode()})
        assert response.returncode == 1
        assert json.loads(response.stdout)['error'] == 'invalid_book'


def test_epub_rejects_nonlocal_spine_reference(tmp_path):
    content = packaged_epub([('a', 'https://example.com/book.xhtml', 'application/xhtml+xml', '', '<p>text</p>')], ['a'])
    response = cli(tmp_path, 'upload', {'filename': 'book.epub', 'title': 'Book', 'content': base64.b64encode(content).decode()})
    assert response.returncode == 1


@pytest.mark.parametrize('has_broken_container', [False, True])
def test_legacy_epub_rebuild_extracts_without_package(tmp_path, has_broken_container):
    data = io.BytesIO()
    with zipfile.ZipFile(data, 'w') as archive:
        if has_broken_container:
            archive.writestr(
                'META-INF/container.xml',
                '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                '<rootfiles><rootfile full-path="missing.opf" media-type="application/oebps-package+xml"/>'
                '</rootfiles></container>',
            )
        archive.writestr('chapter.xhtml', '<p>Legacy text</p>')
    content = data.getvalue()
    import hashlib
    book = {'id': 'legacy', 'filename': 'old.epub', 'title': 'Old', 'sha256': hashlib.sha256(content).hexdigest()}
    (tmp_path / 'uploads').mkdir()
    (tmp_path / 'uploads' / 'legacy.epub').write_bytes(content)
    assert 'Legacy text' in private.records(tmp_path, [book])['records'][0]['text']


def test_epub_svg_text_runs_ignore_metadata_and_remote_nonspine():
    content = packaged_epub([
        ('remote', 'https://example.com/image.png', 'image/png', '', ''),
        ('svg', 'image.svg', 'image/svg+xml', '', '<svg xmlns="http://www.w3.org/2000/svg"><title>Metadata</title><defs><text>Hidden</text></defs><text>First <tspan>inline</tspan></text><text>Second</text></svg>'),
    ], ['svg'])
    assert list(private.textbook_pages('book.epub', content)) == [('First inline\nSecond', 'OPS/image.svg')]


@pytest.mark.parametrize('svg', [None, '<svg>', '<svg xmlns="http://www.w3.org/2000/svg"><image/></svg>'])
def test_legacy_epub_rebuild_recovers_html_when_spine_has_no_text(tmp_path, svg):
    import hashlib

    items = [('chapter', 'old.xhtml', 'application/xhtml+xml', '', '<p>Previously indexed body</p>')]
    if svg is not None:
        items.append(('svg', 'chapter.svg', 'image/svg+xml', '', svg))
    content = packaged_epub(items, ['svg'] if svg is not None else [])
    book = {'id': 'legacy', 'filename': 'old.epub', 'title': 'Old', 'sha256': hashlib.sha256(content).hexdigest()}
    (tmp_path / 'uploads').mkdir()
    (tmp_path / 'uploads' / 'legacy.epub').write_bytes(content)
    assert 'Previously indexed body' in private.records(tmp_path, [book])['records'][0]['text']


def test_new_epub_upload_rejects_head_metadata_without_body_text(tmp_path):
    markup = '<html><head><title>Image book</title></head><body><img src="page.png"/></body></html>'
    response = cli(tmp_path, 'upload', {
        'filename': 'images.epub', 'title': 'Book', 'content': base64.b64encode(epub_archive(markup)).decode(),
    })
    assert response.returncode == 1
    assert json.loads(response.stdout) == {'error': 'invalid_book'}


def test_staged_epub_requires_valid_package(tmp_path):
    import uuid
    incoming = tmp_path / '.bizmap-incoming'
    incoming.mkdir()
    transfer = str(uuid.uuid4())
    staged = incoming / transfer
    staged.write_bytes(epub_archive('<p>Text</p>', include_mimetype=False))
    result = cli(tmp_path, 'upload', {'filename': 'book.epub', 'transfer': transfer})
    assert result.returncode == 1
    assert json.loads(result.stdout)['error'] == 'invalid_book'
    assert staged.exists()
    assert not list((tmp_path / 'uploads').iterdir())


def test_epub_spine_accepts_metadata_larger_than_the_optional_title_limit():
    content = packaged_epub(
        [('chapter', 'chapter.xhtml', 'application/xhtml+xml', '', '<p>Chapter body</p>')],
        ['chapter'],
        package_padding='\n' * (256 * 1024),
    )
    assert list(private.textbook_pages('book.epub', content)) == [('Chapter body\n', 'OPS/chapter.xhtml')]


def test_legacy_epub_duplicate_members_keep_their_separate_text():
    data = io.BytesIO()
    with zipfile.ZipFile(data, 'w') as archive:
        archive.writestr('chapter.xhtml', '<p>First chapter body</p>')
        with pytest.warns(UserWarning, match='Duplicate name'):
            archive.writestr('chapter.xhtml', '<p>Second chapter body</p>')
    contents = data.getvalue()
    assert list(private.textbook_pages('book.epub', contents, legacy=True)) == [
        ('First chapter body\n', 'chapter.xhtml'), ('Second chapter body\n', 'chapter.xhtml'),
    ]
    with pytest.raises(ValueError, match='Duplicate EPUB member'):
        list(private.textbook_pages('book.epub', contents))


SPELLINGS = ("https://OpenRouter.ai/api/v1", "HTTPS://openrouter.ai/api/v1", "https://openrouter.ai:443/api/v1", "https://openrouter.ai//api/v1", "https://openrouter.ai./api/v1")


@pytest.mark.parametrize("url", SPELLINGS)
def test_every_openrouter_spelling_gets_the_protections(tmp_path, url):
    settings = dict(private.OPENROUTER_DEFAULT, chat_url=url, embedding_url=url, chat_key="k1", embedding_key="k2")
    with pytest.raises(ValueError, match="OpenRouter key"):
        private.model_config({**settings, "chat_key": ""})
    config = private.model_config(settings)
    assert config["external_provider"] == "openrouter"
    assert private.build_budget(config) == 5.0
    with patch.object(private.context.Models, "request", new_callable=AsyncMock) as request:
        asyncio.run(private.TextbookModels(config).request("chat", "/test", {"model": "m"}))
        assert request.await_args.args[2]["provider"] == {"zdr": True, "data_collection": "deny"}


def test_lookalike_host_is_not_openrouter(tmp_path):
    url = "https://openrouter.ai.example.com/v1"
    assert not private.context.is_openrouter(url)
    config = private.model_config(dict(private.OPENROUTER_DEFAULT, chat_url=url, embedding_url=url))
    assert "external_provider" not in config
    assert private.build_budget(config) == 100000


@pytest.mark.parametrize("url", ["https://openrouter。ai/api/v1", "https://openrouter．ai/api/v1", "https://openrouter｡ai/api/v1", "https://ｏｐｅｎｒｏｕｔｅｒ.ai/api/v1"])
def test_non_ascii_hosts_are_rejected(url):
    with pytest.raises(ValueError, match="ASCII"):
        private.allowed(url)


@pytest.mark.parametrize("url", ["https://models.example/v1?", "https://models.example/v1#"])
def test_empty_query_or_fragment_is_rejected(url):
    with pytest.raises(ValueError, match="query or fragment"):
        private.allowed(url)


def test_blank_openrouter_key_is_absent(tmp_path):
    settings = dict(private.OPENROUTER_DEFAULT, chat_key="k1", embedding_key="   ")
    with pytest.raises(ValueError, match="OpenRouter key"):
        private.model_config(settings)


def test_search_needs_only_the_openrouter_keys_it_sends():
    settings = dict(private.OPENROUTER_DEFAULT, embedding_key="synthetic-embedding")
    with pytest.raises(ValueError, match="OpenRouter key"):
        private.model_config(settings)
    assert private.model_config(settings, private.SEARCH_ROLES)["embedding_key"] == "synthetic-embedding"


def test_embedding_backup_can_pass_200_attempts_under_the_batch_attempt_limit():
    models = private.TextbookModels(dict(private.OPENROUTER_DEFAULT, embedding_backup_url=LOCAL), max_calls=100_000)
    for _ in range(201):
        models.embedding_backup.reserve("e", "/embeddings", 0)
    assert models.calls == 201


@pytest.mark.parametrize("ledger", [False, True])
def test_embedding_backup_shares_the_primary_attempt_limit(tmp_path, ledger):
    config = dict(private.OPENROUTER_DEFAULT, embedding_backup_url=LOCAL)
    receipts = tmp_path / "receipts.jsonl" if ledger else None
    models = private.TextbookModels(config, max_calls=2, receipts=receipts)
    first = models.reserve("e", "/embeddings", 0)
    second = models.embedding_backup.reserve("e", "/embeddings", 0)
    models.embedding_backup.record_receipt(dict(second, status="completed"))
    models.record_receipt(dict(first, status="completed"))
    with pytest.raises(private.context.CallRefused):
        models.reserve("e", "/embeddings", 0)
    with pytest.raises(private.context.CallRefused):
        models.embedding_backup.reserve("e", "/embeddings", 0)
    assert second["call"] == models.calls == 2
    if ledger:
        restored = private.TextbookModels(config, max_calls=2, receipts=receipts)
        assert restored.calls == 2 and not restored.failed
        with pytest.raises(private.context.CallRefused):
            restored.embedding_backup.reserve("e", "/embeddings", 0)


def test_embedding_backup_spends_from_the_primary_budget(tmp_path):
    config = {"chat_url": "https://openrouter.ai/api/v1", "embedding_url": LOCAL, "chat_model": "m", "embedding_model": "e",
              "dimensions": 4, "embedding_backup_url": "https://openrouter.ai/api/v1", "external_provider": "openrouter"}
    models = private.TextbookModels(config, budget=5.0)
    models.spend.cost = 3.0
    assert models.embedding_backup.spend.cost == 3.0
    models.embedding_backup.reserve("e", "/embeddings", 1.0)
    assert models.spend.cost == 4.0
    with pytest.raises(RuntimeError):
        models.embedding_backup.reserve("e", "/embeddings", 2.0)


def built_generation(root, version):
    fields = {'chat_url': LOCAL, 'embedding_url': LOCAL, 'chat_model': 'chat', 'embedding_model': 'embed',
              'dimensions': 4, 'embedding_backup_url': ''}
    private.write(root / 'settings.json', fields)
    index = root / 'generations' / version / 'index'
    index.mkdir(parents=True)
    private.write(root / 'generations' / version / 'config.json', fields)
    private.write(index / 'ready.json', {'config': private.context.index_config(private.TextbookModels(fields))})


def search_cli(root, request):
    script = """
import runpy, sys
from unittest.mock import AsyncMock, MagicMock
from company_context import context, private_textbooks as private
context.open_index = AsyncMock(return_value=(MagicMock(), MagicMock()))
context.close_engine = AsyncMock()
context.Models.__init__ = lambda self, config, **kwargs: setattr(self, 'config', config)
runpy.run_module('company_context.private_textbooks', run_name='__main__')
"""
    return subprocess.run([sys.executable, '-c', script, '--root', str(root), 'search'], input=json.dumps(request), text=True, capture_output=True)


@pytest.mark.parametrize('request_body', [{'query': 'x' * 8001}, {'query': 'ab'}, {'query': ''}, {'query': 5}, {'query': None}, {'query': ['abc']}, {'query': 'abc\ud800'}, {'query': ' ' * 8000 + 'ab'}])
def test_search_refuses_a_query_the_engine_rejects_as_invalid_query(tmp_path, request_body):
    version = 'a' * 32
    private.write(tmp_path / 'active.json', {'version': version})
    built_generation(tmp_path, version)
    result = search_cli(tmp_path, request_body)
    assert json.loads(result.stdout) == {'error': 'invalid_query'}


@pytest.mark.parametrize('request_body', [{'mode': 'bogus'}, {'mode': None}, {'k': 0}, {'k': 101}, {'k': '5'}, {'k': True}])
def test_search_refuses_a_bad_mode_or_k_as_invalid_query(tmp_path, request_body):
    version = 'a' * 32
    private.write(tmp_path / 'active.json', {'version': version})
    built_generation(tmp_path, version)
    assert json.loads(search_cli(tmp_path, {'query': 'valid query', **request_body}).stdout) == {'error': 'invalid_query'}


def test_search_counts_length_and_weight_after_trimming(tmp_path):
    version = 'a' * 32
    private.write(tmp_path / 'active.json', {'version': version})
    built_generation(tmp_path, version)
    assert 'error' not in json.loads(search_cli(tmp_path, {'query': ' ' * 9000 + 'abc'}).stdout)


def test_search_results_carry_the_current_catalog_title_and_book_id(tmp_path, monkeypatch):
    settings = private.DEFAULT | {'chat_url': LOCAL, 'embedding_url': LOCAL, 'chat_model': 'chat', 'embedding_model': 'embed', 'dimensions': 4}
    assert cli(tmp_path, 'settings', settings).returncode == 0
    uploaded = cli(tmp_path, 'upload', {'filename': 'book.pdf', 'title': 'Built title', 'content': base64.b64encode(synthetic_pdf()).decode()})
    book_id = json.loads(uploaded.stdout)['books'][0]['id']
    monkeypatch.setattr(private.context.Models, 'extract', SyntheticModels.extract)
    monkeypatch.setattr(private.context.Models, 'embed', SyntheticModels.embed)

    async def exercise():
        await private.build(tmp_path)
        assert cli(tmp_path, 'edit-book', {'id': book_id, 'title': 'Renamed title'}).returncode == 0
        found = await private.search(tmp_path, {'query': 'pilot', 'mode': 'naive'})
        assert found['results']
        assert {(row['title'], row['book_id']) for row in found['results']} == {('Renamed title', book_id)}

    asyncio.run(exercise())


@pytest.mark.parametrize('request_body', [{'k': 0}, {'k': 101}, {'mode': 'bogus'}, {'query': 'a'}])
def test_search_checks_the_request_before_it_looks_for_an_active_index(tmp_path, request_body):
    assert json.loads(search_cli(tmp_path, {'query': 'valid query', **request_body}).stdout) == {'error': 'invalid_query'}


@contextmanager
def embedding_server(accepted, failing=(), down=503):
    sent = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            authorization = self.headers.get("Authorization")
            sent.append((self.path, authorization))
            failed = self.path.startswith(tuple(failing))
            accepted_key = authorization in accepted
            body = json.dumps({"data": [{"index": i, "embedding": [1, .1, .1, .1]} for i in range(len(payload["input"]))]}
                              if accepted_key and not failed else {"error": "unavailable" if failed else "invalid key"}).encode()
            self.send_response(down if failed else 200 if accepted_key else 401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", sent
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("sent, failing, status, source", [
    ({"key": "synthetic-wrong"}, (), 401, "entered"), ({}, (), 401, "saved"), ({"key": " "}, (), 401, "none"),
    ({"key": "synthetic-right"}, ("/v1",), 503, "entered")])
def test_a_connection_test_answers_the_http_status_of_the_call_the_endpoint_refused_and_which_key_it_sent(
        tmp_path, sent, failing, status, source):
    with embedding_server({"Bearer synthetic-right"}, failing) as (url, _):
        private.write(tmp_path / "settings.json", {"embedding_url": url, "embedding_key": "synthetic-saved"})
        result = cli(tmp_path, "test-connection", {"role": "embedding", "url": url, "model": "synthetic-embed",
                                                   "dimensions": 4, **sent})
    assert result.returncode == 1
    assert json.loads(result.stdout) == {"error": "connection_failed", "http_status": status, "key_source": source}


def test_a_connection_test_refused_with_a_status_above_599_answers_no_status(tmp_path):
    with embedding_server({"Bearer synthetic-right"}, ("/v1",), down=600) as (url, _):
        result = cli(tmp_path, "test-connection", {"role": "embedding", "url": url, "model": "synthetic-embed",
                                                   "dimensions": 4, "key": "synthetic-right"})
    assert (result.returncode, json.loads(result.stdout)) == (1, {"error": "connection_failed"})


def build_textbook(root, monkeypatch, settings):
    assert cli(root, 'settings', settings).returncode == 0
    assert cli(root, 'upload', {'filename': 'book.pdf', 'title': 'Textbook', 'content': base64.b64encode(synthetic_pdf()).decode()}).returncode == 0
    monkeypatch.setattr(private.context.Models, 'extract', SyntheticModels.extract)
    asyncio.run(private.build(root))


def keys_sent(sent):
    return {authorization for _, authorization in sent}


def publish_generation(root, fields):
    version = 'b' * 32
    root.chmod(0o700)
    (root / 'generations' / version).mkdir(parents=True)
    private.write(root / 'generations' / version / 'config.json', fields)
    private.write(root / 'generations' / version / 'membership.json', {'version': version, 'book_ids': ['c' * 32]})
    private.write(root / 'books.json', [{'id': 'c' * 32, 'title': 'Textbook', 'filename': 'book.pdf'}])
    private.write(root / 'active.json', {'version': version})


def test_a_rotated_embedding_key_reaches_a_built_textbook_and_no_key_is_copied_into_it(tmp_path, monkeypatch):
    accepted = {"Bearer fake-embed-1"}
    with embedding_server(accepted) as (url, sent):
        settings = {'chat_url': url, 'embedding_url': url, 'chat_model': 'chat', 'embedding_model': 'embed',
                    'dimensions': 4, 'chat_key': 'fake-chat-1', 'embedding_key': 'fake-embed-1'}
        build_textbook(tmp_path, monkeypatch, settings)
        for path in tmp_path.rglob('*'):
            if path.is_file() and path.name != 'settings.json':
                assert b'fake-embed-1' not in path.read_bytes() and b'fake-chat-1' not in path.read_bytes(), path

        accepted.clear()
        accepted.add("Bearer fake-embed-2")
        assert cli(tmp_path, 'settings', {**settings, 'embedding_key': 'fake-embed-2'}).returncode == 0
        sent.clear()
        found = json.loads(cli(tmp_path, 'search', {'query': 'pilot', 'mode': 'naive'}).stdout)
        assert found['retrieval']['status'] == 'ready' and found['results']
        assert keys_sent(sent) == {"Bearer fake-embed-2"}

        accepted.clear()
        accepted.add(None)
        assert cli(tmp_path, 'settings', {**settings, 'embedding_key': ''}).returncode == 0
        sent.clear()
        found = json.loads(cli(tmp_path, 'search', {'query': 'pilot', 'mode': 'naive'}).stdout)
        assert found['retrieval']['status'] == 'ready' and found['results']
        assert keys_sent(sent) == {None}


TEXTBOOK_SETTINGS = {'chat_model': 'chat', 'embedding_model': 'embed', 'dimensions': 4}


def resolve(change, url):
    return {field: url.replace('/v1', '/v2') if value == 'other' else value for field, value in change.items()}


@pytest.mark.parametrize('change', [{'embedding_model': 'other-embed'}, {'dimensions': 5}])
def test_a_changed_embedding_model_leaves_the_published_textbooks_searchable(tmp_path, monkeypatch, change):
    with embedding_server({None}) as (url, sent):
        settings = {'chat_url': url, 'embedding_url': url, **TEXTBOOK_SETTINGS}
        build_textbook(tmp_path, monkeypatch, settings)
        assert cli(tmp_path, 'settings', {**settings, **change}).returncode == 0
        found = json.loads(cli(tmp_path, 'search', {'query': 'pilot', 'mode': 'naive'}).stdout)
        assert found['retrieval']['status'] == 'ready' and found['results']
        assert [book['rebuild_required'] for book in json.loads(cli(tmp_path, 'status').stdout)['books']] == [True]


def test_a_changed_embedding_endpoint_refuses_search_until_the_textbooks_are_built_again(tmp_path, monkeypatch):
    with embedding_server({None}) as (url, sent):
        settings = {'chat_url': url, 'embedding_url': url, **TEXTBOOK_SETTINGS}
        build_textbook(tmp_path, monkeypatch, settings)
        assert cli(tmp_path, 'settings', {**settings, 'embedding_url': url.replace('/v1', '/v2')}).returncode == 0
        sent.clear()
        assert json.loads(cli(tmp_path, 'search', {'query': 'pilot', 'mode': 'naive'}).stdout) == {'error': 'rebuild_required'}
        assert sent == []
        assert [book['rebuild_required'] for book in json.loads(cli(tmp_path, 'status').stdout)['books']] == [True]


@pytest.mark.parametrize('change', [{'embedding_backup_url': ''}, {'embedding_backup_url': 'http://127.0.0.1:1/v3'},
                                    {'embedding_backup_key': ''}])
def test_a_backup_the_settings_no_longer_name_leaves_search_working(tmp_path, monkeypatch, change):
    with embedding_server({'Bearer primary'}) as (url, sent):
        settings = {'chat_url': url, 'embedding_url': url, 'embedding_backup_url': private.OPENROUTER,
                    **TEXTBOOK_SETTINGS, 'embedding_key': 'primary', 'embedding_backup_key': 'backup'}
        build_textbook(tmp_path, monkeypatch, settings)
        assert cli(tmp_path, 'settings', {**settings, **change}).returncode == 0
        found = json.loads(cli(tmp_path, 'search', {'query': 'pilot', 'mode': 'naive'}).stdout)
        assert found['retrieval']['status'] == 'ready' and found['results']
        assert [book['rebuild_required'] for book in json.loads(cli(tmp_path, 'status').stdout)['books']] == [False]


def test_a_rotated_backup_key_never_reaches_the_endpoint_the_generation_names(tmp_path, monkeypatch):
    down = []
    with embedding_server({'Bearer primary', 'Bearer backup'}, down) as (url, sent):
        settings = {'chat_url': url, 'embedding_url': url, 'embedding_backup_url': url.replace('/v1', '/v2'),
                    **TEXTBOOK_SETTINGS, 'embedding_key': 'primary', 'embedding_backup_key': 'backup'}
        build_textbook(tmp_path, monkeypatch, settings)
        down.append('/v1')
        sent.clear()
        found = json.loads(cli(tmp_path, 'search', {'query': 'pilot', 'mode': 'naive'}).stdout)
        assert found['retrieval']['status'] == 'ready' and ('/v2/embeddings', 'Bearer backup') in sent

        assert cli(tmp_path, 'settings', {**settings, 'embedding_backup_url': url.replace('/v1', '/v3'),
                                          'embedding_backup_key': 'rotated'}).returncode == 0
        sent.clear()
        unanswered = json.loads(cli(tmp_path, 'search', {'query': 'pilot', 'mode': 'naive'}).stdout)
        assert unanswered['retrieval']['status'] == 'unavailable' and not unanswered['results']
        assert {path for path, _ in sent} == {'/v1/embeddings'}


def test_search_names_a_missing_openrouter_key_apart_from_a_rebuild(tmp_path):
    fields = {'chat_url': private.OPENROUTER, 'embedding_url': private.OPENROUTER,
              'chat_model': 'anthropic/claude-haiku-5.5', 'embedding_model': 'qwen/qwen3-embedding-4b',
              'dimensions': 2560, 'embedding_backup_url': ''}
    publish_generation(tmp_path, fields)
    private.write(tmp_path / 'settings.json', {**fields, 'chat_key': 'k', 'embedding_key': ''})
    assert json.loads(cli(tmp_path, 'search', {'query': 'pricing question', 'mode': 'naive'}).stdout) == {'error': 'key_missing'}


def test_an_index_this_engine_can_no_longer_open_asks_for_a_rebuild(tmp_path, monkeypatch):
    with embedding_server({None}) as (url, sent):
        settings = {'chat_url': url, 'embedding_url': url, **TEXTBOOK_SETTINGS}
        build_textbook(tmp_path, monkeypatch, settings)
        version = json.loads((tmp_path / 'active.json').read_text())['version']
        ready = tmp_path / 'generations' / version / 'index' / 'ready.json'
        published = json.loads(ready.read_text())
        published['config']['engine'] = 'an-older-engine'
        ready.write_text(json.dumps(published))
        sent.clear()
        assert json.loads(cli(tmp_path, 'search', {'query': 'pilot', 'mode': 'naive'}).stdout) == {'error': 'rebuild_required'}
        assert sent == []
        assert [book['rebuild_required'] for book in json.loads(cli(tmp_path, 'status').stdout)['books']] == [True]


@pytest.mark.parametrize('damage', ['[]', '{not json', '"text"'])
def test_status_survives_a_damaged_generation_config(tmp_path, monkeypatch, damage):
    with embedding_server({None}) as (url, _):
        settings = {'chat_url': url, 'embedding_url': url, **TEXTBOOK_SETTINGS}
        build_textbook(tmp_path, monkeypatch, settings)
        version = json.loads((tmp_path / 'active.json').read_text())['version']
        (tmp_path / 'generations' / version / 'config.json').write_text(damage)
        report = cli(tmp_path, 'status')
        assert report.returncode == 0
        assert [(book['indexed'], book['rebuild_required']) for book in json.loads(report.stdout)['books']] == [(True, True)]
        assert json.loads(cli(tmp_path, 'search', {'query': 'pilot', 'mode': 'naive'}).stdout) == {'error': 'rebuild_required'}


def test_search_ignores_a_key_copy_an_older_generation_holds(tmp_path, monkeypatch):
    with embedding_server({'Bearer current-embed'}) as (url, sent):
        settings = {'chat_url': url, 'embedding_url': url, 'embedding_backup_url': url.replace('/v1', '/v2'),
                    **TEXTBOOK_SETTINGS, 'embedding_key': 'current-embed', 'embedding_backup_key': 'current-backup'}
        build_textbook(tmp_path, monkeypatch, settings)
        generation = tmp_path / 'generations' / json.loads((tmp_path / 'active.json').read_text())['version']
        files = {}
        for kind in ('embedding', 'embedding_backup'):
            revoked = generation / (kind + '.key')
            revoked.write_text('revoked-copy')
            files[kind + '_key_file'] = str(revoked)
        config = generation / 'config.json'
        private.write(config, {**json.loads(config.read_text()), **files})
        sent.clear()
        found = json.loads(cli(tmp_path, 'search', {'query': 'pilot', 'mode': 'naive'}).stdout)
        assert found['retrieval']['status'] == 'ready' and found['results']
        assert keys_sent(sent) == {'Bearer current-embed'}


@pytest.mark.parametrize('change', [{'chat_model': 'other-chat'}, {'chat_url': 'other'}])
def test_a_chat_setting_change_leaves_textbook_search_working(tmp_path, monkeypatch, change):
    with embedding_server({None}) as (url, _):
        settings = {'chat_url': 'http://127.0.0.1:1/v1', 'embedding_url': url, **TEXTBOOK_SETTINGS}
        build_textbook(tmp_path, monkeypatch, settings)
        assert cli(tmp_path, 'settings', {**settings, **resolve(change, url)}).returncode == 0
        found = json.loads(cli(tmp_path, 'search', {'query': 'pilot', 'mode': 'mix'}).stdout)
        assert found['retrieval']['status'] == 'ready' and found['results']


def test_status_reports_which_textbooks_need_a_rebuild(tmp_path, monkeypatch):
    with embedding_server({None}) as (url, _):
        settings = {'chat_url': url, 'embedding_url': url, **TEXTBOOK_SETTINGS}
        build_textbook(tmp_path, monkeypatch, settings)

        def books():
            return [(book['indexed'], book['rebuild_required']) for book in json.loads(cli(tmp_path, 'status').stdout)['books']]

        assert books() == [(True, False)]
        assert cli(tmp_path, 'settings', {**settings, 'chat_model': 'other-chat'}).returncode == 0
        assert books() == [(True, False)]
        assert cli(tmp_path, 'settings', {**settings, 'embedding_model': 'other-embed'}).returncode == 0
        assert books() == [(True, True)]
        assert cli(tmp_path, 'upload', {'filename': 'second.pdf', 'title': 'Unbuilt',
                                        'content': base64.b64encode(synthetic_pdf('Unbuilt')).decode()}).returncode == 0
        assert books() == [(True, True), (False, False)]


def test_backup_receipt_keeps_only_numeric_billing_fields(tmp_path, monkeypatch):
    config = dict(private.OPENROUTER_DEFAULT, dimensions=2, embedding_backup_url=LOCAL)
    ledger = tmp_path / "receipts.jsonl"
    models = private.TextbookModels(config, receipts=ledger)
    billing = {"cost": .003, "prompt_tokens": 4, "total_tokens": 4}

    async def post(self, url, *, json, headers):
        request = httpx.Request("POST", url)
        if not url.startswith(LOCAL):
            return httpx.Response(429, request=request, json={})
        usage = dict(billing, metadata={"input": json["input"]}, completion_tokens=json["input"][0], extra=7)
        return httpx.Response(200, request=request, json={"data": [{"index": 0, "embedding": [1, 2]}], "usage": usage})

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    marker = "SYNTHETIC_PRIVATE_PASSAGE"
    assert asyncio.run(models.embed([marker])).tolist() == [[1, 2]]
    rows = list(map(json.loads, ledger.read_text().splitlines()))
    assert not [row["call"] for row in rows if marker in str(row)]
    assert next(row["usage"] for row in rows if row["status"] == "completed") == billing
    assert private.TextbookModels(config, receipts=ledger).spend.cost == pytest.approx(.023)
