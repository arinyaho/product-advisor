"""Authenticated loopback MCP for the owner's active private textbook index."""

import argparse
import asyncio
import hmac
import os
from pathlib import Path
import stat

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings

from company_context import private_textbooks


def token_from_file(path):
    path = Path(path)
    info = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError('Token file must be an owner-only regular file')
    token = path.read_text().strip()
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


def create_app(root, token_file):
    root = validate_root(root)
    token_from_file(token_file)
    lock = asyncio.Lock()
    mcp = MCPServer('private-textbooks', instructions='Search the owner-managed private textbook index. Do not send private passages to public services.')

    @mcp.tool()
    async def search_book(query: str, k: int = 5, mode: str = 'mix') -> dict:
        """Search all books in the active private index. Query must be 3..8000 characters,
        k is 1..20, and mode is mix or naive. Filtering by book is not supported."""
        query = query.strip()
        if mode not in ('mix', 'naive') or type(k) is not int or not 1 <= k <= 20 or not 3 <= len(query) <= 8000:
            raise ToolError('Use mode mix/naive, k 1..20 and a query of 3..8000 characters')
        async def run():
            async with lock:
                return await private_textbooks.search(root, {'query': query, 'k': k, 'mode': mode})
        try:
            return await asyncio.wait_for(run(), timeout=110)
        except TimeoutError:
            raise ToolError('Private textbook search timed out') from None
        except Exception:
            raise ToolError('Private textbook search failed') from None

    inner = mcp.streamable_http_app(stateless_http=True, transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False))

    async def guarded(scope, receive, send):
        if scope['type'] == 'http':
            headers = [value for key, value in scope['headers'] if key.lower() == b'authorization']
            value = headers[0] if len(headers) == 1 else b''
            supplied = value[7:] if value[:7].lower() == b'bearer ' else b''
            try:
                valid = hmac.compare_digest(supplied, token_from_file(token_file).encode())
            except (OSError, ValueError, UnicodeError):
                valid = False
            if not valid:
                await send({'type': 'http.response.start', 'status': 401, 'headers': [(b'www-authenticate', b'Bearer')]})
                await send({'type': 'http.response.body', 'body': b'unauthorized'})
                return
        await inner(scope, receive, send)
    return guarded


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--token-file', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8771)
    args = parser.parse_args()
    import uvicorn
    uvicorn.run(create_app(args.root, args.token_file), host='127.0.0.1', port=args.port, access_log=False)


if __name__ == '__main__':
    main()
