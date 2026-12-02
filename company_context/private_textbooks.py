"""Owner-managed private textbook index. All state remains under --root."""
import argparse
import asyncio
import base64
from codecs import BOM_UTF16_BE, BOM_UTF16_LE
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import fcntl
import io
import ipaddress
import hashlib
import logging
import shutil
import zipfile
from html.parser import HTMLParser
from urllib.parse import urlsplit
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

# Allow invocation by absolute script path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from company_context import context

LIMIT = 20 * 1024 * 1024
MAX_BOOK_CHARACTERS = 50_000_000
RECORD_CHARACTERS = 1_900_000
EPUB_MIMETYPE = b"application/epub+zip"
LOCAL_OLLAMA = "http://127.0.0.1:11434/v1"
DEFAULT = {
    "chat_url": LOCAL_OLLAMA, "embedding_url": LOCAL_OLLAMA,
    "chat_model": "", "embedding_model": "", "dimensions": 0,
}


def write(path, value):
    temp = path.with_name('.' + path.name + '-' + uuid4().hex)
    try:
        with open(temp, 'w', encoding='utf-8') as stream:
            os.chmod(temp, 0o600)
            json.dump(value, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def read(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def allowed(url):
    bases = os.environ.get("PRODUCT_ADVISOR_MODEL_BASES", LOCAL_OLLAMA).split(",")
    url = url.strip().rstrip("/") if isinstance(url, str) else None
    if not url or url not in {value.strip().rstrip("/") for value in bases}:
        raise ValueError('Model endpoint is not approved')
    try:
        ipaddress.ip_address(urlsplit(url).hostname)
    except ValueError:
        raise ValueError('Model endpoint must use a literal IP address')
    return context.validate_model_url(url)


def status(root):
    settings = read(root / 'settings.json', DEFAULT.copy())
    public = {k: settings.get(k, DEFAULT[k]) for k in DEFAULT}
    public.update({k + '_key_set': bool(settings.get(k + '_key')) for k in ('chat', 'embedding')})
    books = [
        {key: book[key] for key in ('id', 'title', 'filename', 'sha256')}
        for book in read(root / 'books.json', [])
    ]
    return {'books': books, 'settings': public, 'active_version': read(root / 'active.json', {}).get('version')}


def model_config(settings, directory):
    config = {k: settings[k] for k in DEFAULT}
    for kind in ('chat', 'embedding'):
        allowed(config[kind + '_url'])
        key = settings.get(kind + '_key')
        if key:
            path = directory / (kind + '.key')
            path.write_text(key)
            os.chmod(path, 0o600)
            config[kind + '_key_file'] = str(path)
    return config


class TextExtractor(HTMLParser):
    block_tags = {
        'title', 'p', 'div', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'li',
        'article', 'section', 'blockquote', 'pre', 'td', 'th',
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        tag = tag.rsplit(':', 1)[-1]
        if tag in ('script', 'style'):
            self.hidden += 1
        elif self.hidden:
            return
        elif tag == 'br':
            self.parts.append('\n')
        elif tag in self.block_tags:
            self.end_line()

    def handle_endtag(self, tag):
        tag = tag.rsplit(':', 1)[-1]
        if tag in ('script', 'style') and self.hidden:
            self.hidden -= 1
        elif not self.hidden and tag in self.block_tags:
            self.end_line()

    def end_line(self):
        if self.parts and not self.parts[-1].endswith('\n'):
            self.parts.append('\n')

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


class TextbookModels(context.Models):
    async def request(self, kind, endpoint, payload):
        if kind == "chat" and self.config["chat_url"] == LOCAL_OLLAMA:
            payload = {**payload, "reasoning_effort": "none"}
        return await super().request(kind, endpoint, payload)


def validate_epub_signature(data):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        mime = archive.getinfo("mimetype")
        if (mime.header_offset != 0 or mime.compress_type != zipfile.ZIP_STORED
                or mime.file_size != len(EPUB_MIMETYPE) or archive.read(mime) != EPUB_MIMETYPE):
            raise ValueError("Invalid EPUB media type")


def textbook_pages(filename, data):
    if filename.endswith(".epub"):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
            if len(entries) > 10_000 or sum(row.file_size for row in entries) > 80 * 1024 * 1024:
                raise ValueError("EPUB exceeds extraction limits")
            for entry in entries:
                if entry.filename.lower().endswith((".xhtml", ".html", ".htm")):
                    parser = TextExtractor()
                    content = archive.read(entry)
                    encoding = "utf-16" if content.startswith((BOM_UTF16_BE, BOM_UTF16_LE)) else "utf-8-sig"
                    parser.feed(content.decode(encoding, errors="replace"))
                    parser.close()
                    yield "".join(parser.parts), entry.filename
    else:
        from pypdf import PdfReader

        pdf = PdfReader(io.BytesIO(data))
        if pdf.is_encrypted:
            raise ValueError("Encrypted PDF")
        for page in pdf.pages:
            yield page.extract_text() or "", None


def textbook_parts(filename, data):
    for number, (text, section) in enumerate(textbook_pages(filename.lower(), data), 1):
        for part, start in enumerate(range(0, len(text), RECORD_CHARACTERS)):
            passage = text[start:start + RECORD_CHARACTERS]
            if passage.strip():
                yield number, section, part, passage


def book_path(root, book):
    return root / 'uploads' / (book['id'] + Path(book['filename']).suffix.lower())


def read_original(root, book):
    data = book_path(root, book).read_bytes()
    if hashlib.sha256(data).hexdigest() != book["sha256"]:
        raise ValueError("Textbook differs from its registered original")
    return data


def index_size(filename, data):
    count = characters = 0
    for _, _, _, passage in textbook_parts(filename, data):
        count += 1
        characters += len(passage)
    return {"index_records": count, "index_characters": characters}


def records(root, books):
    rows = []
    now = datetime.now(timezone.utc).isoformat()
    for book in books:
        for number, section, part, passage in textbook_parts(book['filename'], read_original(root, book)):
            rows.append({
                "source_id": f"{book['id']}:{number}:{part}",
                "source_type": "docs",
                "url": f"https://private.invalid/textbooks/{book['id']}/page/{number}",
                "title": book["title"],
                "text": passage,
                "author": None,
                "record_kind": "source",
                "collected_at": now,
                "updated_at": None,
                "occurred_at": None,
                "pdf_page": number if section is None else None,
                "section": section,
            })
    if not rows:
        raise ValueError('No extractable textbook text')
    return {'principal': 'private-textbook-owner', 'records': rows}


async def verify_textbook_retrieval(corpus, rag, rows):
    probes = []
    for row in rows:
        candidate = " ".join(row["text"].split())[:160].strip()
        if len(candidate) >= 3 and any(char.isalnum() for char in candidate) and candidate not in probes:
            probes.append(candidate)
            if len(probes) == 3:
                break
    for probe in probes or ["Textbook " + rows[0]["title"]]:
        result = await context.search(corpus, rag, probe, "mix", 3)
        if result["retrieval"]["status"] != "ready":
            break
        if result["results"]:
            return
    raise RuntimeError("Completed index did not return textbook evidence")


async def build(root):
    books = read(root / 'books.json', [])
    settings = read(root / 'settings.json', DEFAULT.copy())
    if not books or not all(settings.get(key) for key in ("chat_model", "embedding_model", "dimensions")):
        raise ValueError("Register textbooks and configure models first")
    snapshot = records(root, books)
    version = uuid4().hex
    generation = root / 'generations' / version
    generation.mkdir(mode=0o700)
    publishing = False
    try:
        config = model_config(settings, generation)
        models = TextbookModels(config, max_calls=100000, budget=100000, ingestion=True)
        await context.build(snapshot, generation / 'index', models)
        corpus, rag = await context.open_index(generation / 'index', context.Models(config))
        try:
            await verify_textbook_retrieval(corpus, rag, snapshot["records"])
        finally:
            await context.close_engine(rag)
        if key_file := config.pop("chat_key_file", None):
            Path(key_file).unlink()
        write(generation / 'config.json', config)
        publishing = True
        write(root / 'active.json', {'version': version})
    except (Exception, asyncio.CancelledError, KeyboardInterrupt):
        if not publishing or read(root / 'active.json', {}).get('version') != version:
            shutil.rmtree(generation)
        raise
    return status(root)


async def search(root, request):
    version = read(root / 'active.json', {}).get('version')
    if not isinstance(version, str) or len(version) != 32 or any(c not in '0123456789abcdef' for c in version):
        return {'retrieval': {'status': 'not_configured'}, 'results': []}
    generation = root / 'generations' / version
    config = read(generation / 'config.json', {})
    for field in ('chat_url', 'embedding_url'):
        allowed(config[field])
    corpus, rag = await context.open_index(generation / 'index', context.Models(config, max_calls=100000, budget=100000))
    try:
        result = await context.search(corpus, rag, request.get('query', ''), request.get('mode', 'mix'), request.get('k', 5))
        return {
            "retrieval": result["retrieval"] | {"index_version": version},
            "results": [
                {key: row[key] for key in ("text", "title", "section", "source_id", "chunk_id")}
                | {"location": {"pdf_page": row["pdf_page"]}}
                for row in result["results"]
            ],
        }
    finally:
        await context.close_engine(rag)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('command', choices=('status', 'settings', 'upload', 'build', 'search'))
    args = parser.parse_args()
    root = Path(args.root)
    if not root.is_absolute():
        raise ValueError('Root must be absolute')
    os.umask(0o077)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.is_symlink() or root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        raise PermissionError("Textbook storage must be private to the operator")
    for name in ('uploads', 'generations'):
        (root / name).mkdir(mode=0o700, exist_ok=True)
    lock = None
    if args.command in ('settings', 'upload', 'build'):
        lock = open(root / 'operation.lock', 'a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    request = json.load(sys.stdin) if args.command in ('settings', 'upload', 'search') else {}
    if not isinstance(request, dict):
        raise ValueError('Expected an object')
    if args.command == 'status':
        return status(root)
    if args.command == 'settings':
        settings = read(root / 'settings.json', DEFAULT.copy())
        for field in DEFAULT:
            if field not in request:
                raise ValueError('Missing setting')
            value = request[field]
            if field.endswith('_url'):
                value = allowed(value)
            elif field == 'dimensions':
                if type(value) is not int or not 1 <= value <= 16384:
                    raise ValueError('Invalid dimensions')
            elif not isinstance(value, str) or not value.strip() or len(value) > 512:
                raise ValueError('Invalid model')
            settings[field] = value
        for field in ('chat_key', 'embedding_key'):
            if field in request:
                if not isinstance(request[field], str) or len(request[field]) > 8192:
                    raise ValueError('Invalid credential')
                settings[field] = request[field]
        write(root / 'settings.json', settings)
        return status(root)
    if args.command == 'upload':
        filename, title = request.get('filename'), request.get('title')
        if (not isinstance(filename, str) or not filename.lower().endswith((".pdf", ".epub"))
                or Path(filename).name != filename or len(filename) > 255
                or not isinstance(title, str) or not title.strip() or len(title) > 512):
            raise ValueError("Invalid textbook metadata")
        filename.encode("utf-8")
        title.encode("utf-8")
        encoded = request.get('content')
        if not isinstance(encoded, str) or len(encoded) > (LIMIT + 2) // 3 * 4:
            raise ValueError("Invalid textbook size")
        data = base64.b64decode(encoded, validate=True)
        if len(data) > LIMIT:
            raise ValueError("Invalid textbook format")
        if filename.lower().endswith(".epub"):
            validate_epub_signature(data)
        elif not data.startswith(b"%PDF-"):
            raise ValueError("Invalid textbook format")
        size = index_size(filename, data)
        if not 0 < size["index_characters"] <= MAX_BOOK_CHARACTERS:
            raise ValueError("Textbook must contain extractable text within the size limit")
        books = read(root / 'books.json', [])
        digest = hashlib.sha256(data).hexdigest()
        if any(book.get("sha256") == digest for book in books):
            raise FileExistsError("Duplicate textbook")
        for book in books:
            if "index_records" not in book or "index_characters" not in book:
                book.update(index_size(book["filename"], read_original(root, book)))
        if (size["index_records"] + sum(book["index_records"] for book in books) > context.MAX_SNAPSHOT_RECORDS
                or size["index_characters"] + sum(book["index_characters"] for book in books) > context.MAX_SNAPSHOT_CHARACTERS):
            raise ValueError("Textbook catalog exceeds the index size limits")
        book = {"id": uuid4().hex, "title": title.strip(), "filename": filename, "sha256": digest, **size}
        path = book_path(root, book)
        try:
            path.write_bytes(data)
            books.append(book)
            write(root / 'books.json', books)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return status(root)
    if args.command == 'build':
        return asyncio.run(build(root))
    return asyncio.run(search(root, request))


if __name__ == '__main__':
    try:
        # Existing logging handlers may hold the original output streams.
        logging.disable(logging.CRITICAL)
        with open(os.devnull, 'w') as sink, redirect_stdout(sink), redirect_stderr(sink):
            result = main()
        print(json.dumps(result, ensure_ascii=False))
    except KeyboardInterrupt:
        print(json.dumps({'error': 'cancelled'}))
        sys.exit(130)
    except Exception as error:
        command = next((v for v in sys.argv[1:] if v in ('status', 'settings', 'upload', 'build', 'search')), '')
        if isinstance(error, BlockingIOError):
            code = 'busy'
        elif isinstance(error, FileExistsError):
            code = 'duplicate_book'
        elif command == 'upload':
            code = 'invalid_book'
        elif command == 'settings':
            code = 'invalid_settings'
        elif command in ('build', 'search') and isinstance(error, ValueError):
            code = 'not_ready'
        elif command == 'build':
            code = 'model_or_index_failed'
        else:
            code = 'operation_failed'
        print(json.dumps({'error': code}))
        sys.exit(1)
