import json
from unittest.mock import patch

import pytest
from starlette.testclient import TestClient

from company_context import private_textbook_mcp as server


def rpc(client, method, params=None, token='x' * 32):
    return client.post('/mcp', headers={'Authorization': 'Bearer ' + token, 'Accept': 'application/json, text/event-stream'}, json={'jsonrpc': '2.0', 'id': 1, 'method': method, 'params': params or {}})


def result(response):
    text = response.text
    return json.loads(text.split('data: ', 1)[1].strip()) if text.startswith('event:') else response.json()


def test_wire_auth_validation_and_current_version(tmp_path):
    token = tmp_path / 'token'
    token.write_text('x' * 32)
    token.chmod(0o600)
    root = tmp_path / 'state'
    root.mkdir(mode=0o700)
    (root / 'active.json').write_text('{"version":"first"}')
    async def search(path, request):
        version = json.loads((path / 'active.json').read_text())['version']
        return {'retrieval': {'status': 'ready', 'index_version': version}, 'results': []}
    with patch.object(server.private_textbooks, 'search', side_effect=search) as retrieval, TestClient(server.create_app(root, token)) as client:
        assert rpc(client, 'tools/list', token='wrong').status_code == 401
        tools = result(rpc(client, 'tools/list'))['result']['tools']
        assert [tool['name'] for tool in tools] == ['search_book']
        params = {'name': 'search_book', 'arguments': {'query': '  pricing  '}}
        first = result(rpc(client, 'tools/call', params))['result']
        retrieval.assert_awaited_once_with(root, {'query': 'pricing', 'k': 5, 'mode': 'mix'})
        assert json.loads(first['content'][0]['text'])['retrieval']['index_version'] == 'first'
        (root / 'active.json').write_text('{"version":"second"}')
        second = result(rpc(client, 'tools/call', params))['result']
        assert json.loads(second['content'][0]['text'])['retrieval']['index_version'] == 'second'
        for args in ({'query': 'x'}, {'query': 'valid', 'k': 21}, {'query': 'valid', 'mode': 'bad'}):
            assert result(rpc(client, 'tools/call', {'name': 'search_book', 'arguments': args}))['result']['isError']


def test_rejects_unsafe_token_file(tmp_path):
    token = tmp_path / 'token'
    token.write_text('x' * 32)
    token.chmod(0o644)
    with pytest.raises(ValueError):
        server.create_app(tmp_path, token)


def test_unconfigured_and_sanitized_failure(tmp_path):
    token = tmp_path / 'token'
    token.write_text('x' * 32)
    token.chmod(0o600)
    with TestClient(server.create_app(tmp_path, token)) as client:
        params = {'name': 'search_book', 'arguments': {'query': 'pricing'}}
        response = result(rpc(client, 'tools/call', params))['result']
        assert json.loads(response['content'][0]['text']) == {'retrieval': {'status': 'not_configured'}, 'results': []}
        async def fail(*args):
            raise RuntimeError('private credential or source text')
        with patch.object(server.private_textbooks, 'search', fail):
            response = result(rpc(client, 'tools/call', params))['result']
        assert response['isError']
        assert 'private credential or source text' not in json.dumps(response)
