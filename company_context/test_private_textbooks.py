import asyncio
import base64
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from company_context import private_textbooks as private
from company_context.test_native import SyntheticModels


def cli(root, command, payload=None):
    return subprocess.run([sys.executable, str(Path(private.__file__)), '--root', str(root), command], input=json.dumps(payload) if payload is not None else None, text=True, capture_output=True)


def synthetic_pdf():
    writer = PdfWriter()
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


def test_private_build_suppresses_native_diagnostics(tmp_path):
    settings = private.DEFAULT | {'chat_model': 'chat', 'embedding_model': 'embed', 'dimensions': 4}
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
    settings = private.DEFAULT | {'chat_model': 'chat', 'embedding_model': 'embed', 'dimensions': 4}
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
    snapshot = private.records(tmp_path, books)
    assert snapshot['records'][0]['text'].splitlines() == ['Example', 'Intro', 'Chapter', 'Local text', 'Second line']
    assert 'hidden' not in snapshot['records'][0]['text']
    assert snapshot['records'][0]['section'] == 'chapter.xhtml'
    assert json.loads(cli(tmp_path, 'upload', request).stdout)['error'] == 'duplicate_book'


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


@pytest.mark.parametrize('limit,threshold', [('MAX_SNAPSHOT_CHARACTERS', 15), ('MAX_SNAPSHOT_RECORDS', 1)])
@pytest.mark.parametrize('legacy', [False, True])
def test_upload_rejects_catalog_growth_past_corpus_limits(tmp_path, monkeypatch, limit, threshold, legacy):
    monkeypatch.setattr(private.context, limit, threshold, raising=False)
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


def packaged_epub(items, spine):
    data = io.BytesIO()
    with zipfile.ZipFile(data, 'w') as archive:
        archive.writestr('mimetype', 'application/epub+zip', compress_type=zipfile.ZIP_STORED)
        archive.writestr('META-INF/container.xml', '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="OPS/book.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
        manifest = ''.join(f'<item id="{i}" href="{href}" media-type="{media}" {props}/>' for i, href, media, props, _ in items)
        refs = ''.join(f'<itemref idref="{i}"/>' for i in spine)
        archive.writestr('OPS/book.opf', f'<package xmlns="http://www.idpf.org/2007/opf"><manifest>{manifest}</manifest><spine>{refs}</spine></package>')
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
