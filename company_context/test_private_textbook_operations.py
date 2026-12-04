import asyncio
import base64
import io
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from company_context import private_textbooks as private
from company_context.test_native import SyntheticModels

LOCAL = "http://ollama:11434/v1"
from company_context.test_private_textbooks import cli, synthetic_pdf


def book_payload(title='Pilot'):
    return {
        'filename': 'book.pdf',
        'title': title,
        'content': base64.b64encode(synthetic_pdf()).decode(),
    }


def configure_catalog(root):
    settings = private.DEFAULT | {'chat_url': LOCAL, 'embedding_url': LOCAL,
        'chat_model': 'chat', 'embedding_model': 'embed', 'dimensions': 4,
        'chat_key': 'synthetic-extract', 'embedding_key': 'synthetic-embed',
    }
    assert cli(root, 'settings', settings).returncode == 0
    assert cli(root, 'upload', book_payload()).returncode == 0


def test_rejected_textbook_metadata_leaves_no_unregistered_files(tmp_path):
    result = cli(tmp_path, 'upload', book_payload(title='Book\ud800'))
    assert result.returncode == 1
    assert json.loads(result.stdout) == {'error': 'invalid_book'}
    assert list((tmp_path / 'uploads').iterdir()) == []
    assert list(tmp_path.glob('.books.json-*')) == []
    assert private.status(tmp_path)['books'] == []


def test_oversized_upload_stops_reading_after_the_text_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(private, 'MAX_BOOK_CHARACTERS', 10)
    monkeypatch.setattr(private.os, 'umask', lambda _: None)
    monkeypatch.setattr(sys, 'argv', ['private_textbooks.py', '--root', str(tmp_path), 'upload'])
    monkeypatch.setattr(sys, 'stdin', io.StringIO(json.dumps(book_payload())))

    def sections(*args, **kwargs):
        yield 1, None, 0, 'Eleven chars'
        pytest.fail('Upload continued extracting after the text limit')

    monkeypatch.setattr(private, 'textbook_parts', sections)
    with pytest.raises(ValueError, match='extractable text within the size limit'):
        private.main()
    assert not list((tmp_path / 'uploads').iterdir())


def test_failed_atomic_write_removes_its_temporary_file(tmp_path, monkeypatch):
    path = tmp_path / 'catalog.json'
    private.write(path, {'name': 'old'})

    def fail(*args):
        raise OSError('simulated replace failure')

    monkeypatch.setattr(private.os, 'replace', fail)
    with pytest.raises(OSError, match='replace failure'):
        private.write(path, {'name': 'new'})
    assert private.read(path, None) == {'name': 'old'}
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize('published', [False, True])
def test_interrupted_upload_keeps_original_only_if_registered(tmp_path, monkeypatch, published):
    monkeypatch.setattr(private.os, 'umask', lambda _: None)
    monkeypatch.setattr(sys, 'argv', ['private_textbooks.py', '--root', str(tmp_path), 'upload'])
    monkeypatch.setattr(sys, 'stdin', io.StringIO(json.dumps(book_payload())))
    if published:
        write = private.write

        def interrupt(path, value):
            write(path, value)
            raise KeyboardInterrupt

        monkeypatch.setattr(private, 'write', interrupt)
    else:
        def interrupt(path, value):
            raise KeyboardInterrupt

        monkeypatch.setattr(private, 'write', interrupt)

    with pytest.raises(KeyboardInterrupt):
        private.main()
    assert len(private.status(tmp_path)['books']) == int(published)
    assert len(list((tmp_path / 'uploads').iterdir())) == int(published)


@pytest.mark.parametrize('first_passage', ['...', 'Unrelated opener'])
def test_publication_tries_a_representative_passage(tmp_path, monkeypatch, first_passage):
    configure_catalog(tmp_path)
    original_pages = private.textbook_pages

    def pages(filename, content, **options):
        yield first_passage, None
        yield from original_pages(filename, content, **options)

    async def embed(self, texts):
        return np.asarray([
            [0., 0., 0., 1.] if text == first_passage else [1., .1, .1, .1]
            for text in texts
        ], dtype=np.float32)

    monkeypatch.setattr(private, 'textbook_pages', pages)
    monkeypatch.setattr(private.context.Models, 'extract', SyntheticModels.extract)
    monkeypatch.setattr(private.context.Models, 'embed', embed)

    async def run():
        built = await private.build(tmp_path)
        found = await private.search(tmp_path, {'query': 'pilot'})
        assert found['retrieval']['index_version'] == built['active_version']
        assert any(row['location']['pdf_page'] == 2 for row in found['results'])

    asyncio.run(run())


def test_interrupted_build_removes_candidate_credentials(tmp_path):
    configure_catalog(tmp_path)
    private.write(tmp_path / 'active.json', {'version': 'a' * 32})
    ready = tmp_path / 'build-started'
    code = """
import asyncio
from pathlib import Path
import runpy
import sys
from company_context import context

ready = Path(sys.argv.pop(1))

async def hold(*args):
    ready.touch()
    await asyncio.Event().wait()

context.build = hold
runpy.run_module('company_context.private_textbooks', run_name='__main__')
"""
    with subprocess.Popen(
        [sys.executable, '-c', code, str(ready), '--root', str(tmp_path), 'build'],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    ) as process:
        try:
            deadline = time.monotonic() + 10
            while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(.01)
            assert ready.exists()
            process.send_signal(signal.SIGINT)
            stdout, stderr = process.communicate(timeout=10)
        finally:
            if process.poll() is None:
                process.kill()
    assert process.returncode == 130
    assert json.loads(stdout) == {'error': 'cancelled'}
    assert stderr == ''
    assert list((tmp_path / 'generations').iterdir()) == []
    assert private.status(tmp_path)['active_version'] == 'a' * 32


def test_staged_rename_interrupt_cleans_unregistered_upload(tmp_path, monkeypatch):
    import uuid
    incoming = tmp_path / '.bizmap-incoming'
    incoming.mkdir()
    transfer = str(uuid.uuid4())
    (incoming / transfer).write_bytes(synthetic_pdf())
    rename = private.os.rename

    def interrupt(*args, **kwargs):
        rename(*args, **kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(private.os, 'rename', interrupt)
    monkeypatch.setattr(sys, 'argv', ['private_textbooks.py', '--root', str(tmp_path), 'upload'])
    monkeypatch.setattr(sys, 'stdin', io.StringIO(json.dumps({'filename': 'book.pdf', 'transfer': transfer})))
    with pytest.raises(KeyboardInterrupt):
        private.main()
    assert not list((tmp_path / 'uploads').iterdir())
    assert not private.status(tmp_path)['books']


def test_status_hides_index_accounting_fields(tmp_path):
    configure_catalog(tmp_path)
    book = private.status(tmp_path)['books'][0]
    assert book['title']
    assert 'indexed' in book
    assert not {'index_records', 'index_characters', 'epub_index_version', 'epub_package_validated'} & book.keys()
