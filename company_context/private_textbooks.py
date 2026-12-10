"""Owner-managed private textbook index. All state remains under --root."""
import argparse
import asyncio
import base64
from codecs import BOM_UTF16_BE, BOM_UTF16_LE
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import fcntl
import io
import hashlib
import logging
import shutil
import stat
import zipfile
from html.parser import HTMLParser
from urllib.parse import unquote, urlsplit
import posixpath
import xml.etree.ElementTree as ET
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

# A textbook build stops at 100,000 extraction calls, about 160 million characters of 1,600-character chunks.
MAX_CATALOG_CHARACTERS = 100_000_000

LIMIT = 20 * 1024 * 1024
MAX_BOOK_CHARACTERS = 50_000_000
RECORD_CHARACTERS = 1_900_000
EPUB_MIMETYPE = b"application/epub+zip"
EPUB_EXTRACT_LIMIT = 80 * 1024 * 1024
OPENROUTER = "https://openrouter.ai/api/v1"
MODEL_ROLES = ("chat", "embedding", "embedding_backup")
SEARCH_ROLES = ("embedding", "embedding_backup")
REBUILD_FIELDS = ("embedding_url", "embedding_model", "dimensions")
COMMANDS = ("status", "settings", "upload", "edit-book", "build", "search", "test-connection")
DEFAULT = {"chat_url": "", "embedding_url": "", "chat_model": "", "embedding_model": "", "dimensions": 0}
MODEL_FIELDS = (*DEFAULT, "embedding_backup_url")
OPENROUTER_DEFAULT = {
    "chat_url": OPENROUTER, "embedding_url": OPENROUTER,
    "chat_model": "anthropic/claude-haiku-5.5",
    "embedding_model": "qwen/qwen3-embedding-4b", "dimensions": 2560,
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


def defaults():
    return dict(DEFAULT)


def allowed(url):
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


class RebuildRequired(ValueError):
    pass


class SearchKeyMissing(ValueError):
    pass


def generation_fields(generation):
    try:
        built = read(generation / "config.json", None)
    except (OSError, ValueError):
        return None
    return built if isinstance(built, dict) else None


def openable(generation, models):
    try:
        ready = read(generation / "index" / "ready.json", None)
    except (OSError, ValueError):
        return False
    return isinstance(ready, dict) and ready.get("config") == context.index_config(models)


def rebuild_required(settings, generation):
    built = generation_fields(generation)
    if built is None or any(settings.get(field, "") != built.get(field) for field in REBUILD_FIELDS):
        return True
    try:
        models = TextbookModels({field: built.get(field) for field in MODEL_FIELDS})
    except ValueError:
        return True
    return not openable(generation, models)


def search_config(settings, built):
    if built is None or not built.get("embedding_url"):
        raise RebuildRequired("The textbook generation records no embedding endpoint")
    if settings.get("embedding_url", "") != built["embedding_url"]:
        raise RebuildRequired("The embedding endpoint differs from the one the textbooks were built with")
    config = {field: built.get(field) for field in MODEL_FIELDS}
    config["embedding_key"] = (settings.get("embedding_key") or "").strip()
    if context.is_openrouter(built["embedding_url"]) and not config["embedding_key"]:
        raise SearchKeyMissing("The embedding endpoint needs an OpenRouter key the settings no longer hold")
    backup, backup_key = config.get("embedding_backup_url") or "", (settings.get("embedding_backup_key") or "").strip()
    if backup != (settings.get("embedding_backup_url") or "") or (context.is_openrouter(backup) and not backup_key):
        config["embedding_backup_url"] = ""
    else:
        config["embedding_backup_key"] = backup_key
    return model_config(config, ())


def status(root):
    settings = read(root / 'settings.json', defaults())
    public = {k: settings.get(k, DEFAULT[k]) for k in DEFAULT}
    public["embedding_backup_url"] = settings.get("embedding_backup_url", "")
    public["answer_model"] = settings.get("answer_model", "")
    public.update({kind + "_key_set": bool(settings.get(kind + "_key")) for kind in MODEL_ROLES})
    version = read(root / "active.json", {}).get("version")
    membership = active_membership(root, version) if version is not None else set()
    stale = bool(membership) and rebuild_required(settings, root / "generations" / version)
    internal = {"index_records", "index_characters", "epub_index_version", "epub_package_validated"}
    books = [{**{key: value for key, value in book.items() if key not in internal},
              "indexed": book.get("id") in membership if membership is not None else None,
              "rebuild_required": stale and book.get("id") in membership}
             for book in read(root / "books.json", [])]
    return {
        "books": books, "settings": public,
        "active_version": version,
    }


def model_config(settings, used=MODEL_ROLES):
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
        key = key.strip() if isinstance(key, str) else key
        if context.is_openrouter(base):
            if kind in used and not key:
                raise ValueError("Set the OpenRouter key for each selected OpenRouter endpoint")
            config["external_provider"] = "openrouter"
        if key:
            config[kind + "_key"] = key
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
        self.in_head = False
        self.has_body_text = False

    def handle_starttag(self, tag, attrs):
        tag = tag.rsplit(':', 1)[-1]
        if tag in ('script', 'style'):
            self.hidden += 1
        elif self.hidden:
            return
        elif tag == 'head':
            self.in_head = True
        elif tag == 'br':
            self.parts.append('\n')
        elif tag in self.block_tags:
            self.end_line()

    def handle_endtag(self, tag):
        tag = tag.rsplit(':', 1)[-1]
        if tag in ('script', 'style') and self.hidden:
            self.hidden -= 1
        elif tag == 'head' and not self.hidden:
            self.in_head = False
        elif not self.hidden and tag in self.block_tags:
            self.end_line()

    def end_line(self):
        if self.parts and not self.parts[-1].endswith('\n'):
            self.parts.append('\n')

    def unknown_decl(self, data):
        if data.startswith('CDATA['):
            self.handle_data(data[6:])

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)
            if not self.in_head and data.strip():
                self.has_body_text = True


class TextbookModels(context.Models):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self.embedding_backup = None
        if backup := config.get("embedding_backup_url"):
            backup_config = {**config, "embedding_url": allowed(backup)}
            backup_config.pop("embedding_backup_url")
            backup_config["embedding_key"] = config.get("embedding_backup_key")
            self.embedding_backup = TextbookModels(backup_config, spend=self.spend)

    def model_headers(self, kind):
        key = self.config.get(kind + "_key")
        return {"Authorization": "Bearer " + key} if key else {}

    async def request(self, kind, endpoint, payload, **options):
        base = allowed(self.config[kind + "_url"])
        if context.is_openrouter(base):
            payload = {**payload, "provider": {"zdr": True, "data_collection": "deny"}}
            if kind == "chat" and payload["model"] == OPENROUTER_DEFAULT["chat_model"]:
                payload["reasoning"] = {"enabled": False}
        return await super().request(kind, endpoint, payload, **options)

    async def recover_embedding(self, error, endpoint, payload, receipt):
        retryable_status = (isinstance(error, httpx.HTTPStatusError)
                            and (error.response.status_code in (408, 429) or error.response.status_code >= 500))
        retryable_transport = isinstance(error, (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError))
        if self.embedding_backup and (retryable_status or retryable_transport):
            try:
                # Routing metadata belongs to the selected endpoint.
                request = {key: value for key, value in payload.items() if key != "provider"}
                return await self.embedding_backup.request("embedding", endpoint, request)
            except (RuntimeError, ValueError, OSError):
                # The backup's failure is what ends the call. Its receipt is the last one it recorded: nothing awaits
                # between that record and this handler, and a backup that refuses calls after a failure recorded none.
                failed = getattr(self.embedding_backup, "last_receipt", {})
                if failed.get("status", "completed") != "completed":
                    receipt["embedding_backup_failure"] = failed
                return None
        return None


class ConnectionKeyRequired(ValueError):
    pass


class ConnectionRefused(RuntimeError):
    """A model endpoint answered the connection test with an HTTP error status. `key_source` says which key the test sent:
    `entered` for the request's own, `saved` for the saved one, `none` for none."""

    def __init__(self, status, key_source):
        super().__init__("The model endpoint refused the connection test")
        self.http_status, self.key_source = status, key_source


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
    if context.is_openrouter(base) and not key.strip():
        raise ConnectionKeyRequired("OpenRouter requires an API key")

    kind = "chat" if role == "chat" else "embedding"
    config = {
        "chat_url": base, "embedding_url": base, "chat_model": model,
        "embedding_model": model, "dimensions": dimensions,
    }
    if context.is_openrouter(base):
        config["external_provider"] = "openrouter"

    models = TextbookModels({**config, kind + "_key": key.strip()}, max_calls=1)
    try:
        if kind == "chat":
            await asyncio.wait_for(models.request("chat", "/chat/completions", {
                "model": model,
                "messages": [{"role": "user", "content": "Reply with exactly the word ready."}],
                "max_tokens": 256,
            }), timeout=45)
            return {"ok": True, "role": role}
        result = await asyncio.wait_for(models.embed(["Product Advisor connection test."]), timeout=45)
    except RuntimeError:
        status = getattr(models, "last_receipt", {}).get("http_status")
        if type(status) is int and 400 <= status <= 599:
            raise ConnectionRefused(status, "none" if not key.strip() else "entered" if "key" in request else "saved") from None
        raise
    return {"ok": True, "role": role, "dimensions": int(result.shape[1])}


def epub_path(base, reference):
    uri = urlsplit(reference)
    path = unquote(uri.path, errors="strict")
    if uri.scheme or uri.netloc or uri.query or uri.fragment or not path or path.startswith('/') or "\\" in path or "\x00" in path:
        raise ValueError("Invalid EPUB reference")
    resolved = posixpath.normpath(posixpath.join(posixpath.dirname(base), path))
    if resolved == '..' or resolved.startswith('../'):
        raise ValueError("Invalid EPUB reference")
    return resolved


def epub_spine(archive, members):
    ns = {
        'c': 'urn:oasis:names:tc:opendocument:xmlns:container',
        'o': 'http://www.idpf.org/2007/opf',
    }
    container_entry = members['META-INF/container.xml']
    metadata_size = container_entry.file_size
    if metadata_size > EPUB_EXTRACT_LIMIT:
        raise ValueError('EPUB exceeds extraction limits')
    container = ET.fromstring(archive.read(container_entry))
    rootfile = container.find('./c:rootfiles/c:rootfile[@media-type="application/oebps-package+xml"]', ns)
    if container.tag != f"{{{ns['c']}}}container" or rootfile is None:
        raise ValueError("Missing EPUB package")
    package_path = epub_path('', rootfile.attrib['full-path'])
    package_entry = members[package_path]
    metadata_size += package_entry.file_size
    if metadata_size > EPUB_EXTRACT_LIMIT:
        raise ValueError('EPUB exceeds extraction limits')
    package = ET.fromstring(archive.read(package_entry))
    manifest = package.find('o:manifest', ns)
    spine = package.find('o:spine', ns)
    if package.tag != f"{{{ns['o']}}}package" or manifest is None or spine is None:
        raise ValueError("Invalid EPUB package")
    items = {}
    for item in manifest.findall('o:item', ns):
        ident = item.attrib['id']
        if ident in items:
            raise ValueError("Duplicate EPUB manifest ID")
        items[ident] = item
    selected = []
    for ref in spine.findall('o:itemref', ns):
        item = items[ref.attrib['idref']]
        media = item.attrib['media-type']
        if 'nav' not in item.get('properties', '').split() and media in ('application/xhtml+xml', 'image/svg+xml'):
            path = epub_path(package_path, item.attrib['href'])
            if path not in members:
                raise ValueError("Missing EPUB spine member")
            selected.append((members[path], media))
    return selected, metadata_size


def epub_entry_pages(archive, entries, total=0, *, include_metadata_only=False):
    for entry, media in entries:
        total += entry.file_size
        if total > EPUB_EXTRACT_LIMIT:
            raise ValueError('EPUB exceeds extraction limits')
        content = archive.read(entry)
        if media == 'image/svg+xml':
            svg = ET.fromstring(content)

            def visible(node):
                if node.tag.rsplit('}', 1)[-1] in ('script', 'style', 'title', 'desc', 'defs'):
                    return ''
                return (node.text or '') + ''.join(visible(child) + (child.tail or '') for child in node)

            def text_runs(node):
                tag = node.tag.rsplit('}', 1)[-1]
                if tag in ('script', 'style', 'title', 'desc', 'defs'):
                    return
                if tag == 'text':
                    yield visible(node)
                    return
                for child in node:
                    yield from text_runs(child)

            text = '\n'.join(text_runs(svg))
        else:
            parser = TextExtractor()
            encoding = 'utf-16' if content.startswith((BOM_UTF16_BE, BOM_UTF16_LE)) else 'utf-8-sig'
            parser.feed(content.decode(encoding, errors='replace'))
            parser.close()
            text = ''.join(parser.parts) if parser.has_body_text or include_metadata_only else ''
        yield text, entry.filename


def epub_pages(data, legacy=False):
    data = io.BytesIO(data) if isinstance(data, bytes) else data
    data.seek(0)
    with zipfile.ZipFile(data) as archive:
        entries = archive.infolist()
        if len(entries) > 10_000:
            raise ValueError("EPUB exceeds extraction limits")
        members = {row.filename: row for row in entries}
        duplicate_members = len(members) != len(entries)
        if not legacy:
            if duplicate_members:
                raise ValueError("Duplicate EPUB member")
            mime = members['mimetype']
            if (mime.header_offset != 0 or mime.compress_type != zipfile.ZIP_STORED
                    or mime.file_size != len(EPUB_MIMETYPE) or archive.read(mime) != EPUB_MIMETYPE):
                raise ValueError("Invalid EPUB media type")
            selected, metadata_size = epub_spine(archive, members)
            yield from epub_entry_pages(archive, selected, metadata_size)
            return
        pages = []
        if not duplicate_members:
            try:
                selected, metadata_size = epub_spine(archive, members)
                pages = list(epub_entry_pages(archive, selected, metadata_size))
            except (ET.ParseError, KeyError, ValueError):
                pass
        if any(text.strip() for text, _ in pages):
            yield from pages
            return
        html_entries = (
            (entry, 'application/xhtml+xml') for entry in entries
            if entry.filename.lower().endswith(('.xhtml', '.html', '.htm'))
        )
        yield from epub_entry_pages(archive, html_entries, include_metadata_only=True)


def textbook_pages(filename, data, legacy=False):
    if filename.endswith(".epub"):
        yield from epub_pages(data, legacy=legacy)
    else:
        from pypdf import PdfReader

        data = io.BytesIO(data) if isinstance(data, bytes) else data
        data.seek(0)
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


def textbook_parts(filename, data, legacy=False):
    pages = textbook_pages(filename.lower(), data, legacy=legacy)
    for number, (text, section) in enumerate(pages, 1):
        for part, start in enumerate(range(0, len(text), RECORD_CHARACTERS)):
            passage = text[start:start + RECORD_CHARACTERS]
            if passage.strip():
                yield number, section, part, passage


def book_path(root, book):
    return root / 'uploads' / (book['id'] + Path(book['filename']).suffix.lower())


@contextmanager
def read_original(root, book):
    with book_path(root, book).open('rb') as data:
        if hashlib.file_digest(data, 'sha256').hexdigest() != book['sha256']:
            raise ValueError("Textbook differs from its registered original")
        data.seek(0)
        yield data


def index_size(filename, data, legacy=False, *, max_characters=None):
    count = characters = 0
    for _, _, _, passage in textbook_parts(filename, data, legacy=legacy):
        count += 1
        characters += len(passage)
        if max_characters is not None and characters > max_characters:
            raise ValueError("Textbook must contain extractable text within the size limit")
    return {"index_records": count, "index_characters": characters}


def records(root, books):
    rows = []
    now = datetime.now(timezone.utc).isoformat()
    for book in books:
        with read_original(root, book) as data:
            parts = textbook_parts(book['filename'], data, legacy=not book.get('epub_package_validated'))
            for number, section, part, passage in parts:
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
                    **({"doi": book["doi"]} if book.get("doi") else {}),
                    **({"isbn": book["isbn"]} if book.get("isbn") else {}),
                    **({"authors": book["authors"]} if book.get("authors") else {}),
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


def build_budget(config):
    return 5.0 if context.is_openrouter(config["chat_url"]) or context.is_openrouter(config["embedding_url"]) else 100000


async def build(root):
    books = read(root / 'books.json', [])
    settings = read(root / 'settings.json', defaults())
    if not books or not all(settings.get(key) for key in ("chat_model", "embedding_model", "dimensions")):
        raise ValueError("Register textbooks and configure models first")
    snapshot = records(root, books)
    version = uuid4().hex
    generation = root / 'generations' / version
    generation.mkdir(mode=0o700)
    publishing = False
    try:
        config = model_config(settings)
        budget = build_budget(config)
        models = TextbookModels(config, max_calls=100000, budget=budget, ingestion=True)
        await context.build(snapshot, generation / 'index', models)
        corpus, rag = await context.open_index(generation / 'index', TextbookModels(config))
        try:
            await verify_textbook_retrieval(corpus, rag, snapshot["records"])
        finally:
            await context.close_engine(rag)
        write(generation / 'config.json', {field: config[field] for field in MODEL_FIELDS})
        write(generation / 'membership.json', {'version': version, 'book_ids': membership_from_snapshot(snapshot)})
        publishing = True
        write(root / 'active.json', {'version': version})
    except (Exception, asyncio.CancelledError, KeyboardInterrupt):
        if not publishing or read(root / 'active.json', {}).get('version') != version:
            shutil.rmtree(generation)
        raise
    return status(root)


async def search(root, request):
    context.check_search(request.get('query', ''), request.get('mode', 'mix'), request.get('k', 5))
    version = read(root / 'active.json', {}).get('version')
    if not isinstance(version, str) or len(version) != 32 or any(c not in '0123456789abcdef' for c in version):
        return {'retrieval': {'status': 'not_configured'}, 'results': []}
    generation = root / 'generations' / version
    settings = read(root / 'settings.json', defaults())
    models = TextbookModels(search_config(settings, generation_fields(generation)))
    if not openable(generation, models):
        raise RebuildRequired("This engine can no longer open the published textbook index")
    titles = {book['id']: book['title'] for book in read(root / 'books.json', [])}
    corpus, rag = await context.open_index(generation / 'index', models)
    try:
        result = await context.search(corpus, rag, request.get('query', ''), request.get('mode', 'mix'), request.get('k', 5))
        return {
            "retrieval": result["retrieval"] | {"index_version": version},
            "results": [
                {key: row[key] for key in ("text", "section", "source_id", "chunk_id")}
                | {"book_id": (book_id := row["source_id"].split(":")[0]), "title": titles[book_id],
                   "location": {"pdf_page": row["pdf_page"]}}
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
        answer = request.get("answer_model", settings.get("answer_model", ""))
        if not isinstance(answer, str) or len(answer) > 512:
            raise ValueError("Invalid model")
        settings["answer_model"] = answer.strip()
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
        filename.encode("utf-8")
        title.encode("utf-8")
        identity = uuid4().hex
        path = root / 'uploads' / (identity + Path(filename).suffix.lower())
        directory = None
        moved = committing = False
        try:
            if "transfer" in request:
                transfer = request["transfer"]
                if not isinstance(transfer, str) or str(UUID(transfer)) != transfer:
                    raise ValueError("Invalid transfer")
                directory = os.open(root / '.bizmap-incoming', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                fd = os.open(transfer, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
                data = os.fdopen(fd, 'rb')
                original = os.fstat(data.fileno())
                if not stat.S_ISREG(original.st_mode):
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
            data.seek(0)
            if filename.lower().endswith('.pdf') and data.read(5) != b'%PDF-':
                raise ValueError("Invalid textbook format")
            size = index_size(filename, data, max_characters=MAX_BOOK_CHARACTERS)
            if not size['index_characters']:
                raise ValueError("Textbook must contain extractable text within the size limit")
            books = read(root / 'books.json', [])
            data.seek(0)
            digest = hashlib.file_digest(data, 'sha256').hexdigest()
            if any(book.get('sha256') == digest for book in books):
                raise FileExistsError("Duplicate textbook")
            for book in books:
                if ('index_records' not in book or 'index_characters' not in book
                        or (book['filename'].lower().endswith('.epub') and book.get('epub_index_version') != 1)):
                    with read_original(root, book) as original_data:
                        book.update(index_size(book['filename'], original_data, legacy=not book.get('epub_package_validated')))
                    if book['filename'].lower().endswith('.epub'):
                        book['epub_index_version'] = 1
            if (size['index_records'] + sum(book['index_records'] for book in books) > context.MAX_SNAPSHOT_RECORDS
                    or size['index_characters'] + sum(book['index_characters'] for book in books) > MAX_CATALOG_CHARACTERS):
                raise ValueError("Textbook catalog exceeds the index size limits")
            title = title.strip() or textbook_title(filename, data)
            book = {'id': identity, 'title': title, 'filename': filename, 'sha256': digest, **size}
            if filename.lower().endswith('.epub'):
                book.update(epub_index_version=1, epub_package_validated=True)
            if directory is not None:
                os.rename(transfer, path, src_dir_fd=directory)
                moved = True
                final = path.stat(follow_symlinks=False)
                data.seek(0)
                final_digest = hashlib.file_digest(data, 'sha256').hexdigest()
                if (original.st_dev, original.st_ino, original.st_size, original.st_mtime_ns) != (final.st_dev, final.st_ino, final.st_size, final.st_mtime_ns) or final_digest != digest:
                    raise ValueError("Transfer changed during upload")
            else:
                with path.open('xb') as output:
                    moved = True
                    output.write(content)
            books.append(book)
            committing = True
            write(root / 'books.json', books)
        except (Exception, KeyboardInterrupt):
            if not committing or not any(row['id'] == identity for row in read(root / 'books.json', [])):
                path.unlink(missing_ok=True)
            raise
        finally:
            if 'data' in locals() and hasattr(data, 'close'):
                data.close()
            if directory is not None:
                os.close(directory)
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
        command = next((value for value in sys.argv[1:] if value in COMMANDS), "")
        reply = {}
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
                if isinstance(error, ConnectionRefused):
                    reply.update(http_status=error.http_status, key_source=error.key_source)
        elif command in ('build', 'search') and isinstance(error, ValueError):
            code = ('invalid_query' if isinstance(error, context.InvalidQuery)
                    else 'rebuild_required' if isinstance(error, RebuildRequired)
                    else 'key_missing' if isinstance(error, SearchKeyMissing)
                    else 'not_ready')
        elif command == 'build':
            code = 'model_or_index_failed'
        else:
            code = 'operation_failed'
        print(json.dumps({'error': code, **reply}))
        sys.exit(1)
