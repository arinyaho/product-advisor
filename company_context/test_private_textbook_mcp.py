import asyncio
import json
import os
import sys
from unittest.mock import patch

import anyio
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
    with patch.object(server, 'search_worker', side_effect=search) as retrieval, TestClient(server.create_app(root, token)) as client:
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
        rotated = tmp_path / 'rotated-token'
        rotated.write_text('y' * 32)
        rotated.chmod(0o600)
        rotated.replace(token)
        assert rpc(client, 'tools/list').status_code == 401
        assert rpc(client, 'tools/list', token='y' * 32).status_code == 200
        for args in ({'query': 'x'}, {'query': 'valid', 'k': 101}, {'query': 'valid', 'k': True},
                     {'query': 'valid', 'k': '3'}, {'query': 'valid', 'mode': 'bad'}):
            assert result(rpc(client, 'tools/call', {'name': 'search_book', 'arguments': args},
                              token='y' * 32))['result']['isError']
        assert retrieval.await_count == 2


def test_rejects_unsafe_token_file(tmp_path):
    token = tmp_path / 'token'
    token.write_text('x' * 32)
    token.chmod(0o644)
    with pytest.raises(ValueError):
        server.create_app(tmp_path, token)
    token.chmod(0o600)
    link = tmp_path / 'token-link'
    link.symlink_to(token)
    with pytest.raises(OSError):
        server.create_app(tmp_path, link)


def test_unconfigured_search(tmp_path):
    token = tmp_path / 'token'
    token.write_text('x' * 32)
    token.chmod(0o600)
    with TestClient(server.create_app(tmp_path, token)) as client:
        params = {'name': 'search_book', 'arguments': {'query': 'pricing'}}
        response = result(rpc(client, 'tools/call', params))['result']
        assert json.loads(response['content'][0]['text']) == {'retrieval': {'status': 'not_configured'}, 'results': []}


def test_search_worker_times_out_and_discards_private_diagnostics(tmp_path, monkeypatch, capfd):
    token = tmp_path / 'token'
    token.write_text('x' * 32)
    token.chmod(0o600)
    spawn = asyncio.create_subprocess_exec
    children = []
    programs = iter((
        'import sys, time; sys.stdin.read(); time.sleep(30)',
        'import sys; print("synthetic private diagnostics", file=sys.stderr); sys.exit(1)',
        'print(\'{"retrieval":{"status":"ready"},"results":[]}\')',
    ))

    async def start(*args, **kwargs):
        child = await spawn(sys.executable, '-c', next(programs), **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(asyncio, 'create_subprocess_exec', start)
    with TestClient(server.create_app(tmp_path, token)) as client:
        params = {'name': 'search_book', 'arguments': {'query': 'pricing'}}
        with monkeypatch.context() as timeout:
            timeout.setattr(server, 'SEARCH_TIMEOUT', 0.5)
            expired = result(rpc(client, 'tools/call', params))['result']
        assert expired['isError']
        assert 'timed out' in expired['content'][0]['text']
        assert children[0].returncode is not None
        failed = result(rpc(client, 'tools/call', params))['result']
        assert failed['isError']
        assert 'synthetic private diagnostics' not in json.dumps(failed)
        assert 'synthetic private diagnostics' not in capfd.readouterr().err
        ready = result(rpc(client, 'tools/call', params))['result']
        assert json.loads(ready['content'][0]['text'])['retrieval']['status'] == 'ready'


@pytest.mark.parametrize('code, remedy', [
    ('rebuild_required', 'build the textbooks again'),
    ('key_missing', 'api key'),
    ('not_ready', 'not been built'),
    ('operation_failed', 'search failed'),
])
def test_search_tool_reports_why_the_worker_refused(tmp_path, monkeypatch, code, remedy):
    token = tmp_path / 'token'
    token.write_text('x' * 32)
    token.chmod(0o600)
    spawn = asyncio.create_subprocess_exec

    async def start(*args, **kwargs):
        return await spawn(sys.executable, '-c',
                           f'import sys; print(\'{{"error": "{code}"}}\'); sys.exit(1)', **kwargs)

    monkeypatch.setattr(asyncio, 'create_subprocess_exec', start)
    with TestClient(server.create_app(tmp_path, token)) as client:
        refused = result(rpc(client, 'tools/call', {'name': 'search_book', 'arguments': {'query': 'pricing'}}))['result']
        assert refused['isError']
        reason = refused['content'][0]['text'].lower()
        assert remedy in reason
        # One remedy per code: a refusal never offers the other two.
        assert sum(other in reason for other in ('build the textbooks again', 'api key', 'not been built')) <= 1


@pytest.mark.parametrize('cancel_during_startup', [False, True])
def test_worker_cleanup_survives_request_cancellation(tmp_path, monkeypatch, cancel_during_startup):
    async def cancel_search():
        started = anyio.Event()
        finish_startup = anyio.Event()

        class Worker:
            returncode = None
            killed = False

            async def communicate(self, request=None):
                if not self.killed:
                    started.set()
                    await anyio.sleep_forever()
                await anyio.sleep(0)
                self.returncode = -9
                return b'', None

            def kill(self):
                self.killed = True

        worker = Worker()

        async def spawn(*args, **kwargs):
            if cancel_during_startup:
                started.set()
                await finish_startup.wait()
            return worker

        monkeypatch.setattr(asyncio, 'create_subprocess_exec', spawn)
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(server.search_worker, tmp_path, {'query': 'pricing'})
            await started.wait()
            tasks.cancel_scope.cancel()
            finish_startup.set()
        assert worker.returncode == -9

    anyio.run(cancel_search)


def test_host_argument_sets_the_listen_address(tmp_path):
    base = ['--root', str(tmp_path), '--token-file', str(tmp_path / 'token'), '--port', '8771']
    assert server.parse_args(base + ['--host', '0.0.0.0']).host == '0.0.0.0'
    assert server.parse_args(base).host == '127.0.0.1'


def test_bad_token_file_error_names_path_and_uid(tmp_path):
    from company_context.private_textbook_mcp import token_from_file
    path = tmp_path / "token"
    path.write_text("x" * 40)
    path.chmod(0o644)
    with pytest.raises(ValueError) as error:
        token_from_file(path)
    assert str(path) in str(error.value) and str(os.getuid()) in str(error.value)
