"""measure.py agrees with the paper on the paper's responses, and gets from a request to a table with a small local server."""
import json
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from measure import premium, questions, rule, where_it_pays, without_brackets
from undecided.grading import grade
from undecided.stats import load, pick


def test_paper_values():
    d = pick(load('extension'), setting='extension articles', model='gpt-oss-20b', wording=['passages', 'a'])
    assert list(premium(d).premium) == ['3.84 [2.99, 4.93]', '1.13 [1.06, 1.21]']      # Table 6
    r = rule(pick(load('transfer'), model='gpt-oss-20b', run=''))
    assert list(r)[:2] == ['0.54 [0.49, 0.60]', '1.36 [1.31, 1.41]']                   # Table 2
    assert r.iloc[-1] == 'above 12.9%'                                                # Table 9


@pytest.mark.parametrize('settleable, unsettleable, answer', [(1, 1, 'above 12.9%'), (.1, 1, 'every share'), (1, 10, 'none'), (.1, 10, 'below')])
def test_where_it_pays(settleable, unsettleable, answer):
    d = pick(load('transfer'), model='gpt-oss-20b', run='')
    factor = d.version.map({'settleable': settleable, 'unsettleable': unsettleable}).where(d.condition == 'stopping rule', 1)
    assert where_it_pays(d.assign(completion_tokens=d.completion_tokens * factor)).startswith(answer)


@pytest.mark.parametrize('text, outcome', [
    ('ANSWER: 22', 'A'), ('ANSWER: <22>', 'A'), ('ANSWER: <value> 22', 'A'), ('**ANSWER:** <value>17</value>', 'B'),
    ('ANSWER: <CONFLICT>', 'conflict'), ('ANSWER: <19>', 'other'), ('so <think>\nANSWER: 17\n</think>\nANSWER: 22<|im_end|>', 'A')])
def test_brackets(text, outcome):
    assert grade(without_brackets(text), '22', '17', 'worlds', reasoning=False)[1] == outcome


def test_questions():
    q = questions('premium')
    assert (len(q), q.unit.nunique()) == (47 * 3 * 2, 47)
    q = questions('rule')
    sizes = {'settleable': 600, 'unsettleable': 150}
    assert q.groupby(['condition', 'version']).size().to_dict() == {(c, v): n for c in ('unresolved', 'stopping rule') for v, n in sizes.items()}


class Server(BaseHTTPRequestHandler):
    """Answers with the first number in the prompt. The first call fails."""
    calls = []

    def do_POST(self):
        Server.calls.append(self.path)
        first = len(Server.calls) == 1
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if first:
            return self.send_error(503)
        assert body['temperature'] == 0.5 and [m['role'] for m in body['messages']] == ['system', 'user']
        value = re.search(r'\d+', body['messages'][1]['content'])
        reply = {'choices': [{'message': {'content': f'ANSWER: {value and value[0]}'}, 'finish_reason': 'stop'}],
                 'usage': {'completion_tokens': 100 + len(body['messages'][1]['content']) % 7 * len(body['messages'][0]['content'])}}
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(reply).encode())

    def log_message(self, *_):
        pass


@pytest.mark.parametrize('test, n', [('premium', 282), ('rule', 1500)])
def test_end_to_end(test, n, tmp_path):
    Server.calls.clear()
    server = ThreadingHTTPServer(('127.0.0.1', 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    (tmp_path / 'data').symlink_to(Path('data').resolve())
    command = [sys.executable, str(Path('measure.py').resolve()), test, '--model', 'a/b', '--url', f'http://127.0.0.1:{server.server_port}/v1',
               '--options', '{"temperature": 0.5}']
    done = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    path = tmp_path / 'runs/a--b' / f'{test}.jsonl'
    lines = path.read_text().splitlines()
    assert len(lines) == n and len(Server.calls) == n + 1
    path.write_text('\n'.join(lines[:-5]) + '\n')
    done = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)      # asks only for the five missing responses
    assert done.returncode == 0 and len(path.read_text().splitlines()) == n and len(Server.calls) == n + 6
    done = subprocess.run(command[:-1] + ['{"temperature": 1}'], cwd=tmp_path, capture_output=True, text=True)      # never mixes two settings
    assert done.returncode == 1 and 'other options' in done.stderr and len(Server.calls) == n + 6
    server.shutdown()
