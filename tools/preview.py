"""Read-only interface for a source checkout. No simulator, storage or model imports."""
import argparse
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lab_core.metrics import _scores
from lab_core.pages import StaticHandler


def empty_routes():
    config = json.loads((ROOT / 'lab_core/preview_config.json').read_text(encoding='utf-8'))
    lab = config['lab']
    for branch in lab['variants']:
        lab['progress'][branch]['matrix'] = {
            model: {t: dict(_scores([]), seeds_complete=False) for t in lab['tasks']}
            for model in lab['models']
        }
    endpoints = {}
    for lang in ('ko', 'en'):
        api = '/api/inspection/' + lang
        scope = 'inspection5_' + lang
        common = dict(language=lang, tasks=lab['tasks'], models=lab['models'])
        endpoints[api] = dict(lab, **common, preview=True, run='isaac_20261219_' + scope)
        endpoints[api+'/replays'] = dict(rows=[])
        endpoints[api+'/manual'] = dict(config['manual'], **common)
        endpoints['/api/lab/eval/'+scope] = dict(config['evaluation'], **common, scope=scope)
    return endpoints


class Preview(StaticHandler):
    routes = empty_routes()

    def api_get(self, path, head):
        if path in self.routes:
            return self.json_response(200, self.routes[path], head)
        return super().api_get(path, head)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8770)
    args = parser.parse_args()
    with ThreadingHTTPServer((args.host, args.port), Preview) as server:
        print(f"Read-only preview  http://127.0.0.1:{server.server_port}/lab", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
