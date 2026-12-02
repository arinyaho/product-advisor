import asyncio
import base64
import io
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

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
    monkeypatch.setattr(private, 'textbook_pages', lambda *_: iter([
        ('1', None), ('A pilot tests customer willingness to pay.', None),
    ]))
    monkeypatch.setattr(private.context.Models, 'extract', SyntheticModels.extract)
    monkeypatch.setattr(private.context.Models, 'embed', SyntheticModels.embed)

    async def exercise():
        built = await private.build(tmp_path)
        found = await private.search(tmp_path, {'query': 'pilot', 'mode': 'naive'})
        assert found['retrieval']['index_version'] == built['active_version']
        assert {row['location']['pdf_page'] for row in found['results']} == {1, 2}

    asyncio.run(exercise())


def test_epub_local_text_and_duplicate(tmp_path):
    import zipfile
    data = io.BytesIO()
    with zipfile.ZipFile(data, 'w') as archive:
        archive.writestr('chapter.xhtml', '<html><body><h1>Example</h1><p>Local text</p><script>hidden</script></body></html>')
    request = {'filename': 'book.epub', 'title': 'Book', 'content': base64.b64encode(data.getvalue()).decode()}
    first = cli(tmp_path, 'upload', request)
    books = json.loads(first.stdout)['books']
    snapshot = private.records(tmp_path, books)
    assert 'Local text' in snapshot['records'][0]['text']
    assert 'hidden' not in snapshot['records'][0]['text']
    assert snapshot['records'][0]['section'] == 'chapter.xhtml'
    assert json.loads(cli(tmp_path, 'upload', request).stdout)['error'] == 'duplicate_book'
