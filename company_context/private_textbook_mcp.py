"""Bearer-authenticated MCP for the owner's active private textbook index. Binds 127.0.0.1 unless --host says otherwise; beyond loopback the token travels in clear over HTTP, so use a private network only."""

import argparse
import asyncio
from contextlib import suppress
import json
import os
from pathlib import Path
import stat
import sys

from anyio import CancelScope
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import StrictInt

from company_context import context
from company_context.mcp_http import authenticated_http_app

SEARCH_TIMEOUT = 110
# The worker prints an error code from a fixed vocabulary, so the client can be told why without any private detail reaching it.
WORKER_REFUSALS = {
    'rebuild_required': 'The private textbook index no longer fits the current model settings, so ask the operator to build the textbooks again.',
    'key_missing': 'The private textbook search needs the embedding endpoint API key, which the current model settings no longer hold.',
    'not_ready': 'The private textbook index has not been built yet.',
}


def token_from_file(path):
    with open(path, opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError(f'{path} must be a regular file owned by UID {os.getuid()} with mode 0600 or stricter')
        token = stream.read().strip()
    if len(token) < 32:
        raise ValueError('Token must contain at least 32 characters')
    return token


def validate_root(root):
    root = Path(root)
    if not root.is_absolute() or root.is_symlink():
        raise ValueError('Textbook root must be an absolute private directory')
    info = root.stat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError('Textbook root must be an owner-only directory')
    return root


async def search_worker(root, request):
    with CancelScope(shield=True):
        process = await asyncio.create_subprocess_exec(
            sys.executable, '-m', 'company_context.private_textbooks', '--root', str(root), 'search',
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )
    try:
        stdout, _ = await process.communicate(json.dumps(request).encode())
        if process.returncode:
            code = json.loads(stdout).get('error') if stdout.strip() else None
            raise ToolError(WORKER_REFUSALS.get(code, 'Private textbook search failed'))
        return json.loads(stdout)
    finally:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.kill()
            with CancelScope(shield=True):
                await process.communicate()


def create_app(root, token_file):
    root = validate_root(root)
    token_from_file(token_file)
    lock = asyncio.Lock()
    mcp = MCPServer('private-textbooks', instructions='Search the owner-managed private textbook index. Do not send private passages to public services.')

    @mcp.tool()
    async def search_book(query: str, k: StrictInt = 5, mode: str = 'mix') -> dict:
        """Search all books in the active private index. Query must be at most 8000 characters and weigh at least 3,
        where a Korean, Chinese or Japanese character weighs 2 and any other character 1; k is 1..100, and mode is mix or naive. Filtering by book is not supported."""
        query = query.strip()
        try:
            context.check_search(query, mode, k)
        except ValueError as error:
            raise ToolError(str(error)) from None
        async def run():
            async with lock:
                return await search_worker(root, {'query': query, 'k': k, 'mode': mode})
        try:
            return await asyncio.wait_for(run(), timeout=SEARCH_TIMEOUT)
        except TimeoutError:
            raise ToolError('Private textbook search timed out') from None
        except ToolError:
            raise
        except Exception:
            raise ToolError('Private textbook search failed') from None

    return authenticated_http_app(mcp, lambda: token_from_file(token_file))


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--token-file', type=Path, required=True)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8771)
    return parser.parse_args(argv)


def main():
    os.umask(0o077)
    args = parse_args(sys.argv[1:])
    import uvicorn
    uvicorn.run(create_app(args.root, args.token_file), host=args.host, port=args.port, access_log=False)


if __name__ == '__main__':
    main()
