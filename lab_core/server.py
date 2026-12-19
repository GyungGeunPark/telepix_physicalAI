"""Local console for the Korean and English assembly and inspection experiments."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]

# Bootstrap before importing project dependencies or resolving the sibling http.py.
if __name__ == "__main__" and (os.environ.get("TELEPIX_IN_UST") != "1" or not __package__):
    os.execvp("bash", ["bash", str(ROOT / "tools/lab.sh"), "-m", "lab_core.server", *sys.argv[1:]])

import argparse
from http.server import ThreadingHTTPServer
import json
import re
from urllib.parse import urlsplit
from lab_core.pages import StaticHandler

from inspection5 import manual_web
from inspection5.web import Lab
from inspection5.publications import PAIRED
from lab_core.http import RequestError
from lab_eval import web as evaluation

RUNS = ROOT / "runs"
LABS = {lang: Lab(lang) for lang in ("en", "ko")}
SCOPE = r"(inspection5_(?:en|ko))"
EVAL_API = re.compile(r"/api/lab/eval/" + SCOPE)
EVAL_VIDEO = re.compile(r"/lab/eval/" + SCOPE + r"/([^/]+)/(easy|hard)/([a-z]+)/([0-9]+)(-inspection)?[.]mp4")
API = re.compile(r"/api/inspection/(en|ko)(/manual|/replays)?")
DEMO = re.compile(r"/inspection/(en|ko)/manual/replay/([^/]+)/([a-z]+)/([0-9]+)(-inspection)?[.]mp4")
VIEW = re.compile(r"/inspection/(en|ko)/(live[.]jpg|results/([^/]+))")
VIDEO = re.compile(r"/files/([^/]+)/([a-zA-Z0-9_/-]+[.]mp4)")


def replay_path(run, relative):
    if run in {app.RUN for app in LABS.values()}:
        base = RUNS / run
        path = base / relative
        if path == path.resolve() and path.is_relative_to(base) and path.is_file():
            return path
    raise RequestError("영상을 찾지 못했습니다.", 404)


class Handler(StaticHandler):
    reports = frozenset("reports/" + name for name in PAIRED)

    def handle_request(self, fn):
        # Bind local actions and data reads to a single, unambiguous loopback Host.
        hosts = self.headers.get_all("Host", [])
        if len(hosts) != 1 or not re.fullmatch(r"(?:127[.]0[.]0[.]1|localhost)(?::[0-9]{1,5})?", hosts[0]):
            self.json_response(403, {"error": "로컬 실험실 주소를 사용하세요."}, self.command == "HEAD")
            return
        return super().handle_request(fn)

    def api_get(self, path, head):
        if selection := EVAL_API.fullmatch(path):
            self.json_response(200, evaluation.status(RUNS, selection[1]), head)
        elif clip := EVAL_VIDEO.fullmatch(path):
            self.file_response(evaluation.video(RUNS, *clip.groups()[:5], inspection=bool(clip[6])), head)
        elif api := API.fullmatch(path):
            lang, endpoint = api.groups()
            if endpoint == "/replays":
                data = LABS[lang].replays(RUNS, self.path)
            elif endpoint == "/manual":
                data = manual_web.status(RUNS, lang)
            else:
                data = LABS[lang].status(RUNS)
            self.json_response(200, data, head)
        elif demo := DEMO.fullmatch(path):
            video = manual_web.video(RUNS, *demo.groups()[:4], inspection=bool(demo[5]))
            self.file_response(video, head)
        elif video := VIDEO.fullmatch(path):
            self.file_response(replay_path(*video.groups()), head)
        elif view := VIEW.fullmatch(path):
            console = LABS[view[1]]
            if view[3]:
                self.file_response(console.document(RUNS, view[3]), head)
                return
            image = console.frame(RUNS)
            self.send_response(200 if image else 204)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(image)))
            self.end_headers()
            if image and not head:
                self.wfile.write(image)
        else:
            raise RequestError("요청한 경로를 찾지 못했습니다.", 404)

    def _collection_key(self):
        from lab_core.manual_agent import codex_available, valid_api_key
        method = self.headers.get_all("X-Telepix-Planner", [])
        headers = self.headers.get_all("Authorization", [])
        if method == ["codex"] and not headers:
            if not codex_available():
                raise RequestError("Codex 로그인이 필요합니다. API 키 입력 방식도 사용할 수 있습니다.", 401)
            return None
        if not method and len(headers) == 1 and headers[0].startswith("Bearer "):
            key = headers[0][7:]
            if valid_api_key(key):
                return key
        raise RequestError("OpenAI API 키를 입력하거나 로그인된 Codex를 선택하세요.", 401)

    def post(self):
        path = urlsplit(self.path).path
        selection = EVAL_API.fullmatch(path)
        api = API.fullmatch(path)
        if not selection and (not api or api[2] == "/replays"):
            raise RequestError("요청한 경로를 찾지 못했습니다.", 404)
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            raise RequestError("로컬 콘솔에서 요청해 주세요.", 403)
        if self.headers.get_content_type() != "application/json":
            raise RequestError("JSON 요청 형식이 필요합니다.", 415)
        length = self.headers.get("Content-Length", "")
        if not length.isdigit() or int(length) > 8192:
            raise RequestError("요청 크기를 확인해 주세요.")
        try:
            body = json.loads(self.rfile.read(int(length)))
        except (UnicodeError, ValueError):
            raise RequestError("올바른 JSON을 입력해 주세요.") from None
        if not isinstance(body, dict):
            raise RequestError("설정 항목이 올바르지 않습니다.")
        if self.client_address[0] not in ("127.0.0.1", "::1"):
            raise RequestError("로컬 콘솔에서 실행해 주세요.", 403)
        collecting = api and api[2] == "/manual" and body.get("stage") == "collect"
        if not collecting and ("Authorization" in self.headers or "X-Telepix-Planner" in self.headers):
            raise RequestError("인증 정보는 에이전틱 수집에만 사용합니다.")
        if collecting:
            key = self._collection_key()
            result = manual_web.launch(ROOT, RUNS, api[1], body, api_key=key)
        elif selection:
            result = evaluation.launch(ROOT, RUNS, selection[1], body)
        elif api[2] == "/manual":
            result = manual_web.launch(ROOT, RUNS, api[1], body)
        else:
            result = LABS[api[1]].launch(ROOT, RUNS, body)
        self.json_response(202, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    args = parser.parse_args()
    RUNS.mkdir(exist_ok=True)
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        print(f"TelePIX console  http://{args.host}:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
