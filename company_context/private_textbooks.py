"""Owner-managed private textbook index. All state remains under --root."""
import argparse
import asyncio
import base64
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import fcntl
import io
import ipaddress
import hashlib
import shutil
import stat
import zipfile
from html.parser import HTMLParser
from urllib.parse import unquote, urlsplit
import json
import os
from pathlib import Path
import re
import sys
from uuid import UUID, uuid4
from xml.etree import ElementTree

import httpx

# Allow invocation by absolute script path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from company_context import context

LIMIT = 20 * 1024 * 1024
LOCAL_OLLAMA = "http://127.0.0.1:11434/v1"
OPENROUTER = "https://openrouter.ai/api/v1"
MODEL_ROLES = ("chat", "embedding", "embedding_backup")
COMMANDS = ("status", "settings", "upload", "edit-book", "build", "search", "test-connection")
DEFAULT = {
    "chat_url": LOCAL_OLLAMA, "embedding_url": LOCAL_OLLAMA,
    "chat_model": "", "embedding_model": "", "dimensions": 0,
}
OPENROUTER_DEFAULT = {
    "chat_url": OPENROUTER, "embedding_url": OPENROUTER,
    "chat_model": "anthropic/claude-haiku-5.5",
    "embedding_model": "qwen/qwen3-embedding-4b", "dimensions": 2560,
}


def write(path, value):
    temp = path.with_name('.' + path.name + '-' + uuid4().hex)
    with open(temp, 'w', encoding='utf-8') as stream:
        os.chmod(temp, 0o600)
        json.dump(value, stream, ensure_ascii=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def read(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def model_bases():
    bases = os.environ.get("PRODUCT_ADVISOR_MODEL_BASES", LOCAL_OLLAMA).split(",")
    return {value.strip().rstrip("/") for value in bases if value.strip()}


def defaults():
    return OPENROUTER_DEFAULT if OPENROUTER in model_bases() else DEFAULT


def allowed(url):
    url = url.strip().rstrip("/") if isinstance(url, str) else None
    if not url or url not in model_bases():
        raise ValueError('Model endpoint is not approved')
    if url == OPENROUTER:
        return context.validate_model_url(url, "openrouter")
    try:
        ipaddress.ip_address(urlsplit(url).hostname)
    except ValueError:
        raise ValueError('Model endpoint must use a literal IP address')
    return context.validate_model_url(url)


def membership_from_snapshot(snapshot):
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("records"), list) or not snapshot["records"]:
        raise ValueError("Invalid textbook snapshot")
    ids = set()
    for row in snapshot["records"]:
        source = row.get("source_id") if isinstance(row, dict) else None
        match = re.fullmatch(r"([0-9a-f]{32}):([1-9][0-9]*):(0|[1-9][0-9]*)", source) if isinstance(source, str) else None
        if not match:
            raise ValueError("Invalid textbook source")
        ids.add(match.group(1))
    return sorted(ids)


def active_membership(root, version):
    if not isinstance(version, str) or not re.fullmatch(r"[0-9a-f]{32}", version):
        return None
    generation = root / "generations" / version
    metadata = generation / "membership.json"
    try:
        cached = read(metadata, None)
        if isinstance(cached, dict) and cached.get("version") == version:
            ids = cached.get("book_ids")
            if isinstance(ids, list) and ids and all(isinstance(i, str) and re.fullmatch(r"[0-9a-f]{32}", i) for i in ids):
                return set(ids)
        ready = read(generation / "index" / "ready.json", None)
        snapshot = read(generation / "index" / "snapshot.json", None)
        ids = membership_from_snapshot(snapshot)
        if (not isinstance(ready, dict) or ready.get("snapshot") != context.digest(snapshot)
                or ready.get("principal") != snapshot.get("principal")
                or ready.get("source_count") != len(snapshot["records"])):
            return None
        write(metadata, {"version": version, "book_ids": ids})
        return set(ids)
    except (OSError, ValueError, TypeError):
        return None


def status(root):
    settings = read(root / 'settings.json', defaults())
    public = {k: settings.get(k, DEFAULT[k]) for k in DEFAULT}
    public["embedding_backup_url"] = settings.get("embedding_backup_url", "")
    public.update({kind + "_key_set": bool(settings.get(kind + "_key")) for kind in MODEL_ROLES})
    version = read(root / "active.json", {}).get("version")
    membership = active_membership(root, version) if version is not None else set()
    books = [{**book, "indexed": book.get("id") in membership if membership is not None else None}
             for book in read(root / "books.json", [])]
    return {
        "books": books, "settings": public,
        "active_version": version,
        "openrouter_enabled": OPENROUTER in model_bases(),
    }


def model_config(settings, directory):
    config = {k: settings[k] for k in DEFAULT}
    config["embedding_backup_url"] = settings.get("embedding_backup_url", "")
    if config["embedding_backup_url"] == config["embedding_url"]:
        raise ValueError("Embedding endpoints must be different")
    for kind in MODEL_ROLES:
        base = config[kind + "_url"]
        if not base:
            continue
        allowed(base)
        key = settings.get(kind + "_key")
        if base == OPENROUTER:
            if not key:
                raise ValueError("Set the OpenRouter key for each selected OpenRouter endpoint")
            config["external_provider"] = "openrouter"
        if key:
            path = directory / (kind + '.key')
            path.write_text(key)
            os.chmod(path, 0o600)
            config[kind + '_key_file'] = str(path)
    return config


class TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag.lower() in ('script', 'style'):
            self.hidden += 1

    def handle_endtag(self, tag):
        if tag.lower() in ('script', 'style') and self.hidden:
            self.hidden -= 1
        if tag.lower() in ('p', 'div', 'h1', 'h2', 'li', 'br'):
            self.parts.append('\n')

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


class TextbookModels(context.Models):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self.embedding_backup = None
        if backup := config.get("embedding_backup_url"):
            backup_config = {**config, "embedding_url": allowed(backup)}
            backup_config.pop("embedding_backup_url")
            backup_config.pop("embedding_key_file", None)
            if key_file := config.get("embedding_backup_key_file"):
                backup_config["embedding_key_file"] = key_file
            self.embedding_backup = TextbookModels(backup_config)

    async def request(self, kind, endpoint, payload):
        base = allowed(self.config[kind + "_url"])
        if base == OPENROUTER:
            payload = {**payload, "provider": {"zdr": True, "data_collection": "deny"}}
            if kind == "chat" and payload["model"] == OPENROUTER_DEFAULT["chat_model"]:
                payload["reasoning"] = {"enabled": False}
        elif kind == "chat" and base == LOCAL_OLLAMA:
            payload = {**payload, "reasoning_effort": "none"}
        return await super().request(kind, endpoint, payload)

    async def recover_embedding(self, error, endpoint, payload):
        retryable_status = (isinstance(error, httpx.HTTPStatusError)
                            and (error.response.status_code in (408, 429) or error.response.status_code >= 500))
        retryable_transport = isinstance(error, (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError))
        if self.embedding_backup and (retryable_status or retryable_transport):
            try:
                # Routing metadata belongs to the selected endpoint.
                request = {key: value for key, value in payload.items() if key != "provider"}
                return await self.embedding_backup.request("embedding", endpoint, request)
            except (RuntimeError, ValueError, OSError):
                return None
        return None


class ConnectionKeyRequired(ValueError):
    pass


class ConnectionTestModels(TextbookModels):
    def __init__(self, config, key):
        super().__init__(config, max_calls=1)
        self.key = key.strip()

    def model_headers(self, kind):
        return {"Authorization": "Bearer " + self.key} if self.key else {}


async def test_connection(root, request):
    role = request.get("role")
    if role not in MODEL_ROLES:
        raise ValueError("Unsupported connection role")
    base = allowed(request.get("url"))
    model = request.get("model")
    if not isinstance(model, str) or not model.strip() or len(model) > 512:
        raise ValueError("A model is required")
    dimensions = 1 if role == "chat" else request.get("dimensions")
    if type(dimensions) is not int or not 1 <= dimensions <= 16_384:
        raise ValueError("Invalid embedding dimension")
    saved = read(root / "settings.json", {})
    saved_key = saved.get(role + "_key", "") if saved.get(role + "_url") == base else ""
    key = request.get("key", saved_key)
    if not isinstance(key, str) or len(key) > 8192:
        raise ValueError("Invalid API key")
    if base == OPENROUTER and not key.strip():
        raise ConnectionKeyRequired("OpenRouter requires an API key")

    kind = "chat" if role == "chat" else "embedding"
    config = {
        "chat_url": base, "embedding_url": base, "chat_model": model,
        "embedding_model": model, "dimensions": dimensions,
    }
    if base == OPENROUTER:
        config["external_provider"] = "openrouter"

    models = ConnectionTestModels(config, key)
    if kind == "chat":
        await asyncio.wait_for(models.request("chat", "/chat/completions", {
            "model": model,
            "messages": [{"role": "user", "content": "Reply with exactly the word ready."}],
            "max_tokens": 256,
        }), timeout=45)
        return {"ok": True, "role": role}
    result = await asyncio.wait_for(models.embed(["Product Advisor connection test."]), timeout=45)
    return {"ok": True, "role": role, "dimensions": int(result.shape[1])}


def textbook_pages(filename, data):
    data.seek(0)
    from pypdf import PdfReader
    if filename.endswith(".epub"):
        with zipfile.ZipFile(data) as archive:
            entries = archive.infolist()
            chapters = [entry for entry in entries if entry.filename.lower().endswith((".xhtml", ".html", ".htm"))]
            if len(entries) > 10_000 or sum(entry.file_size for entry in chapters) > 80 * 1024 * 1024:
                raise ValueError("EPUB exceeds extraction limits")
            for entry in chapters:
                parser = TextExtractor()
                parser.feed(archive.read(entry).decode("utf-8", errors="replace"))
                parser.close()
                yield "".join(parser.parts), entry.filename
    else:
        pdf = PdfReader(data)
        if pdf.is_encrypted:
            raise ValueError("Encrypted PDF")
        for page in pdf.pages:
            yield page.extract_text() or "", None


def epub_title(data):
    data.seek(0)
    with zipfile.ZipFile(data) as archive:
        def metadata_xml(name):
            info = archive.getinfo(name)
            if info.file_size > 256 * 1024:
                raise ValueError("EPUB metadata exceeds the size limit")
            return ElementTree.fromstring(archive.read(info))

        container = metadata_xml("META-INF/container.xml")
        package_path = container.find(".//{*}rootfile")
        if package_path is None or not package_path.get("full-path"):
            return ""
        package = metadata_xml(package_path.get("full-path"))
        title = package.find("./{*}metadata/{http://purl.org/dc/elements/1.1/}title")
        return "".join(title.itertext()) if title is not None else ""


def textbook_title(filename, data):
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        data.seek(0)
        if filename.lower().endswith(".epub"):
            title = epub_title(data)
        else:
            metadata = PdfReader(data).metadata
            title = metadata.title if metadata else ""
    except (KeyError, ValueError, ElementTree.ParseError, PdfReadError, zipfile.BadZipFile):
        title = ""
    normalized = " ".join(title.split()) if isinstance(title, str) else ""
    return normalized[:512] or Path(filename).stem.strip() or filename


def normalize_isbn(raw):
    if not isinstance(raw, str) or len(raw) > 64:
        raise ValueError("Invalid ISBN")
    isbn = re.sub(r"^ISBN(?:-1[03])?\s*:?\s*", "", raw.strip().upper())
    isbn = re.sub(r"[\s\-\u2010-\u2015]", "", isbn)
    if re.fullmatch(r"[0-9]{9}[0-9X]", isbn):
        digits = [10 if char == "X" else int(char) for char in isbn]
        if sum((10 - index) * digit for index, digit in enumerate(digits)) % 11 == 0:
            return isbn
    if re.fullmatch(r"97[89][0-9]{10}", isbn):
        if sum((1, 3)[index % 2] * int(digit) for index, digit in enumerate(isbn)) % 10 == 0:
            return isbn
    raise ValueError("Invalid ISBN")


def edit_book(root, request):
    title, doi = request.get("title"), request.get("doi", "")
    isbn = request.get("isbn", "")
    if not ({"title", "doi", "isbn", "authors"} & request.keys()) or not isinstance(doi, str) or not isinstance(isbn, str):
        raise ValueError("Invalid textbook metadata")
    isbn = normalize_isbn(isbn) if isbn.strip() else ""
    if "title" in request and (not isinstance(title, str) or not title.strip() or len(title) > 512):
        raise ValueError("Invalid textbook metadata")
    doi = doi.strip()
    if prefix := re.match(r"https?://(?:dx\.)?doi\.org/", doi, re.IGNORECASE):
        doi = unquote(doi[prefix.end():])
    else:
        doi = re.sub(r"^doi:\s*", "", doi, flags=re.IGNORECASE)
    if doi and (len(doi) > 512 or not re.fullmatch(r"10\.\d{4,9}/[^\s\x00-\x1f\x7f]+", doi)):
        raise ValueError("Invalid DOI")
    authors = request.get("authors", [])
    if not isinstance(authors, list) or len(authors) > 100 or any(
        not isinstance(author, str) or len(author) > 512 for author in authors
    ):
        raise ValueError("Invalid authors")

    books = read(root / "books.json", [])
    for book in books:
        if book["id"] == request.get("id"):
            if title is not None:
                book["title"] = title.strip()
            if "doi" in request:
                if doi:
                    book["doi"] = doi
                else:
                    book.pop("doi", None)
            if "isbn" in request:
                if isbn:
                    book["isbn"] = isbn
                else:
                    book.pop("isbn", None)
            if "authors" in request:
                book["authors"] = [author.strip() for author in authors if author.strip()]
            write(root / "books.json", books)
            return status(root)
    raise ValueError("Unknown textbook")


def records(root, books):
    rows = []
    now = datetime.now(timezone.utc).isoformat()
    for book in books:
        path = root / 'uploads' / (book['id'] + Path(book['filename']).suffix.lower())
        with path.open("rb") as data:
            if hashlib.file_digest(data, "sha256").hexdigest() != book["sha256"]:
                raise ValueError("Textbook differs from its registered original")
            for number, (text, section) in enumerate(textbook_pages(path.name, data), 1):
                if not text.strip():
                    continue
                for part, start in enumerate(range(0, len(text), 1_900_000)):
                    rows.append({
                        "source_id": f"{book['id']}:{number}:{part}",
                        "source_type": "docs",
                        "url": f"https://private.invalid/textbooks/{book['id']}/page/{number}",
                        "title": book["title"],
                        "text": text[start:start + 1_900_000],
                        "author": None,
                        "record_kind": "source",
                        "collected_at": now,
                        "updated_at": None,
                        "occurred_at": None,
                        "pdf_page": number if section is None else None,
                        "section": section,
                        **({"doi": book["doi"]} if book.get("doi") else {}),
                        **({"isbn": book["isbn"]} if book.get("isbn") else {}),
                        **({"authors": book["authors"]} if book.get("authors") else {}),
                    })
    if not rows:
        raise ValueError('No extractable textbook text')
    return {'principal': 'private-textbook-owner', 'records': rows}


async def build(root):
    books = read(root / 'books.json', [])
    settings = read(root / 'settings.json', defaults())
    if not books or not all(settings.get(key) for key in ("chat_model", "embedding_model", "dimensions")):
        raise ValueError("Register textbooks and configure models first")
    snapshot = records(root, books)
    version = uuid4().hex
    generation = root / 'generations' / version
    generation.mkdir(mode=0o700)
    try:
        config = model_config(settings, generation)
        budget = 5.0 if OPENROUTER in (config["chat_url"], config["embedding_url"]) else 100000
        models = TextbookModels(config, max_calls=100000, budget=budget, ingestion=True)
        await context.build(snapshot, generation / 'index', models)
        corpus, rag = await context.open_index(generation / 'index', TextbookModels(config))
        try:
            first = snapshot["records"][0]
            probe = " ".join(first["text"].split())[:160] or first["title"]
            result = await context.search(corpus, rag, probe, "mix", 3)
            if result["retrieval"]["status"] != "ready" or not result["results"]:
                raise RuntimeError("Completed index did not return textbook evidence")
        finally:
            await context.close_engine(rag)
        if key_file := config.pop("chat_key_file", None):
            Path(key_file).unlink()
        write(generation / 'config.json', config)
        write(generation / 'membership.json', {'version': version, 'book_ids': membership_from_snapshot(snapshot)})
        write(root / 'active.json', {'version': version})
    except Exception:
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
    corpus, rag = await context.open_index(generation / 'index', TextbookModels(config))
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
    parser.add_argument("command", choices=COMMANDS)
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
    if args.command in ("settings", "upload", "edit-book", "build"):
        lock = open(root / 'operation.lock', 'a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    request = json.load(sys.stdin) if args.command in ("settings", "upload", "edit-book", "search", "test-connection") else {}
    if not isinstance(request, dict):
        raise ValueError('Expected an object')
    if args.command == 'status':
        return status(root)
    if args.command == "test-connection":
        return asyncio.run(test_connection(root, request))
    if args.command == "edit-book":
        return edit_book(root, request)
    if args.command == 'settings':
        settings = read(root / 'settings.json', defaults()).copy()
        previous_urls = {kind: settings.get(kind + "_url", "") for kind in MODEL_ROLES}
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
        backup = request.get("embedding_backup_url", settings.get("embedding_backup_url", ""))
        if not isinstance(backup, str):
            raise ValueError("Invalid backup endpoint")
        settings["embedding_backup_url"] = allowed(backup) if backup.strip() else ""
        if settings["embedding_backup_url"] == settings["embedding_url"]:
            raise ValueError("Embedding endpoints must be different")
        for kind in MODEL_ROLES:
            field = kind + "_key"
            if not settings[kind + "_url"]:
                settings.pop(field, None)
            elif field in request:
                if not isinstance(request[field], str) or len(request[field]) > 8192:
                    raise ValueError('Invalid credential')
                settings[field] = request[field]
            elif settings[kind + "_url"] != previous_urls[kind]:
                settings.pop(field, None)
        write(root / 'settings.json', settings)
        return status(root)
    if args.command == 'upload':
        filename, title = request.get("filename"), request.get("title", "")
        if (not isinstance(filename, str) or Path(filename).suffix.lower() not in (".pdf", ".epub")
                or Path(filename).name != filename or len(filename) > 255
                or not isinstance(title, str) or len(title) > 512):
            raise ValueError("Invalid textbook metadata")
        identity = uuid4().hex
        path = root / 'uploads' / (identity + Path(filename).suffix.lower())
        directory = None
        moved = False
        try:
            if "transfer" in request:
                transfer = request["transfer"]
                if not isinstance(transfer, str) or str(UUID(transfer)) != transfer:
                    raise ValueError("Invalid transfer")
                directory = os.open(root / '.bizmap-incoming', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                fd = os.open(transfer, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
                data = os.fdopen(fd, 'rb')
                if not stat.S_ISREG(os.fstat(data.fileno()).st_mode):
                    data.close()
                    raise ValueError("Invalid transfer")
            else:
                encoded = request.get('content')
                if not isinstance(encoded, str) or len(encoded) > (LIMIT + 2) // 3 * 4:
                    raise ValueError("Invalid textbook size")
                content = base64.b64decode(encoded, validate=True)
                if len(content) > LIMIT:
                    raise ValueError("Invalid textbook size")
                data = io.BytesIO(content)
            with data:
                digest = hashlib.file_digest(data, 'sha256').hexdigest()
                data.seek(0)
                format_matches = (data.read(5) == b"%PDF-" if filename.lower().endswith(".pdf")
                                  else zipfile.is_zipfile(data))
                if not format_matches:
                    raise ValueError("Invalid textbook format")
                text_size = 0
                for text, _ in textbook_pages(filename.lower(), data):
                    if text.strip():
                        text_size += len(text)
                    if text_size > 50_000_000:
                        raise ValueError("Textbook must contain extractable text within the size limit")
                if not text_size:
                    raise ValueError("Textbook must contain extractable text within the size limit")
                books = read(root / 'books.json', [])
                if any(book.get("sha256") == digest for book in books):
                    raise FileExistsError("Duplicate textbook")
                title = title.strip() or textbook_title(filename, data)
                if directory is not None:
                    original = os.fstat(data.fileno())
                    os.rename(transfer, path, src_dir_fd=directory)
                    moved = True
                    final = path.stat(follow_symlinks=False)
                    if (original.st_dev, original.st_ino) != (final.st_dev, final.st_ino):
                        raise ValueError("Transfer changed during upload")
                else:
                    with path.open('xb') as output:
                        moved = True
                        output.write(content)
            books.append({"id": identity, "title": title, "filename": filename, "sha256": digest})
            write(root / 'books.json', books)
        except Exception:
            if moved:
                path.unlink(missing_ok=True)
            raise
        finally:
            if directory is not None:
                os.close(directory)
        return status(root)
    if args.command == 'build':
        return asyncio.run(build(root))
    return asyncio.run(search(root, request))


if __name__ == '__main__':
    try:
        # Libraries can print model content or diagnostics; do not expose either.
        with open(os.devnull, 'w') as sink, redirect_stdout(sink), redirect_stderr(sink):
            result = main()
        print(json.dumps(result, ensure_ascii=False))
    except Exception as error:
        command = next((value for value in sys.argv[1:] if value in COMMANDS), "")
        if isinstance(error, BlockingIOError):
            code = 'busy'
        elif isinstance(error, FileExistsError):
            code = 'duplicate_book'
        elif command == 'upload':
            code = 'invalid_book'
        elif command == "edit-book":
            code = "invalid_book_metadata"
        elif command == 'settings':
            code = 'invalid_settings'
        elif command == "test-connection":
            if isinstance(error, ConnectionKeyRequired):
                code = "connection_key_required"
            elif isinstance(error, ValueError):
                code = "invalid_settings"
            elif isinstance(error, TimeoutError):
                code = "connection_timeout"
            else:
                code = "connection_failed"
        elif command in ('build', 'search') and isinstance(error, ValueError):
            code = 'not_ready'
        elif command == 'build':
            code = 'model_or_index_failed'
        else:
            code = 'operation_failed'
        print(json.dumps({'error': code}))
        sys.exit(1)
