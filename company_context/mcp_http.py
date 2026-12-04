import hmac
from collections.abc import Callable

from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings


def authenticated_http_app(mcp: MCPServer, read_token: Callable[[], str]):
    """Wrap an MCP app with per-request bearer authentication. The token is the only control and travels in clear over plain HTTP, so bind beyond loopback only on a private network."""
    inner = mcp.streamable_http_app(
        stateless_http=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )

    async def guarded(scope, receive, send):
        if scope["type"] == "http":
            headers = [value for key, value in scope["headers"] if key.lower() == b"authorization"]
            value = headers[0] if len(headers) == 1 else b""
            supplied = value[7:] if value[:7].lower() == b"bearer " else b""
            try:
                valid = hmac.compare_digest(supplied, read_token().encode())
            except (OSError, ValueError):
                valid = False
            if not valid:
                await send({
                    "type": "http.response.start",
                    "status": 401,
                    "headers": [(b"www-authenticate", b"Bearer")],
                })
                await send({"type": "http.response.body", "body": b"unauthorized"})
                return
        await inner(scope, receive, send)

    return guarded
