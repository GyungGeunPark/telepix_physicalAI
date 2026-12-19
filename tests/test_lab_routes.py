"""Exercise both language routes with temporary ledgers and no running experiments."""
from http.client import HTTPConnection
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from lab_core import server, pages


class Routes(unittest.TestCase):
    def setUp(self):
        runs = Path(self.enterContext(tempfile.TemporaryDirectory())) / "runs"
        runs.mkdir()
        self.enterContext(patch.object(server, "RUNS", runs))
        self.enterContext(patch.object(server.Handler, "log_message", lambda *args: None))
        web = self.enterContext(server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler))
        thread = threading.Thread(target=web.serve_forever, args=(.02,), daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(web.shutdown)
        self.port = web.server_port

    def request(self, path, method="GET", headers=None):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=4)
        try:
            conn.request(method, path, b"{}" if method == "POST" else None,
                         {"Content-Type": "application/json", **(headers or {})})
            res = conn.getresponse()
            return res.status, res.getheader("Location"), res.read()
        finally:
            conn.close()

    def get_json(self, path):
        status, _, body = self.request(path)
        self.assertEqual(status, 200, path)
        return json.loads(body)

    def test_language_bookmarks(self):
        self.assertEqual(self.request("/")[:2], (302, "/lab?lang=ko"))
        page = self.request("/lab")
        self.assertEqual(page[0], 200)
        self.assertIn(b"/lab_manual.css", page[2])
        self.assertNotIn(b"suite-switch", page[2])
        for query in ("lang=en", "lang=ko", "suite=inspection", "suite=inspection&lang=en"):
            self.assertEqual(self.request("/lab?" + query), page)
        for name in pages.STATIC:
            self.assertEqual(self.request("/" + name, "HEAD")[0], 200, name)

    def test_no_retired_routes(self):
        for slug in ("bench", "quant", "dynamic", "five", "manual", "vla", "runs", "hard", "ko5"):
            for path in ("/" + slug, "/" + slug + ".js", "/api/" + slug, "/api/" + slug + "/replays",
                         "/api/" + slug + "/manual", "/" + slug + "/live.jpg",
                         "/" + slug + "/results/REPORT.md", "/" + slug + "/manual/replay/job/fit/1.mp4"):
                self.assertEqual(self.request(path)[0], 404, path)
            for suffix in ("", "/manual"):
                self.assertEqual(self.request("/api/" + slug + suffix, "POST")[0], 404, slug)
        for lang in ("en", "ko"):
            route = "/api/lab/eval/" + lang
            for method in ("GET", "POST"):
                self.assertEqual(self.request(route, method)[0], 404, route)
            self.assertEqual(self.request(f"/lab/eval/{lang}/job/easy/fit/1.mp4")[0], 404)
        for path in ("/lab?suite=assembly", "/lab?lang=en&suite=assembly", "/?suite=assembly",
                     "/lab?suite=inspection&suite=assembly", "/lab?lang=en&lang=ko",
                     "/lab?lang=de", "/lab?suite=", "/hard_manual.css", "/hard/manual/report/latest.pdf",
                     "/api/inspection/de", "/api/lab/eval/inspection5_de"):
            self.assertEqual(self.request(path)[0], 404, path)

    def test_current_api(self):
        tasks = ["fit", "stack", "panel", "inspect", "rotate"]
        for lang in ("en", "ko"):
            scope = "inspection5_" + lang
            api = "/api/inspection/" + lang
            baseline = self.get_json(api)
            self.assertEqual(baseline["run"], "isaac_20261219_" + scope)
            self.assertEqual(self.request(f"/inspection/{lang}/live.jpg")[0], 204)
            self.assertEqual(self.get_json(api + "/replays?variant=clean&source=demo&task=fit"), {"rows": []})
            manual = self.get_json(api + "/manual")
            evaluation = self.get_json("/api/lab/eval/" + scope)
            self.assertEqual(evaluation["scope"], scope)
            for response in (baseline, manual, evaluation):
                self.assertEqual(response["language"], lang)
                self.assertEqual(list(response["tasks"]), tasks)

    def test_posts_dispatch_by_language(self):
        for lang in ("en", "ko"):
            scope = "inspection5_" + lang
            api = "/api/inspection/" + lang
            for url, handler, args in ((api, server.LABS[lang], ()),
                                       (api + "/manual", server.manual_web, (lang,)),
                                       ("/api/lab/eval/" + scope, server.evaluation, (scope,))):
                with patch.object(handler, "launch", return_value={"id": "fixture"}) as launch:
                    self.assertEqual(self.request(url, "POST")[0], 202)
                    launch.assert_called_once_with(server.ROOT, server.RUNS, *args, {})
            self.assertEqual(self.request(api + "/replays", "POST")[0], 404)

    def test_clips_and_results(self):
        for lang in ("en", "ko"):
            run = f"isaac_20261219_inspection5_{lang}"
            folder = server.RUNS / run
            folder.mkdir()
            clip = folder / "test.mp4"
            clip.write_bytes(b"clip")
            (folder / "other.mp4").symlink_to(clip.name)
            url = "/files/" + run + "/"
            self.assertEqual(self.request(url + clip.name), (200, None, b"clip"))
            self.assertEqual(self.request(url + clip.name, headers={"Range": "bytes=1-2"}), (206, None, b"li"))
            for invalid in ("other.mp4", "test.pt", "../test.mp4", "%00.mp4"):
                self.assertEqual(self.request(url + invalid)[0], 404)
            (folder / "REPORT.md").write_text(lang)
            self.assertEqual(self.request(f"/inspection/{lang}/results/REPORT.md")[2], lang.encode())
            scope = "inspection5_" + lang
            for suffix, inspection in ((".mp4", False), ("-inspection.mp4", True)):
                with patch.object(server.manual_web, "video", return_value=clip) as video:
                    self.assertEqual(self.request(f"/inspection/{lang}/manual/replay/job/inspect/1{suffix}")[0], 200)
                    video.assert_called_once_with(server.RUNS, lang, "job", "inspect", "1", inspection=inspection)
                with patch.object(server.evaluation, "video", return_value=clip) as video:
                    self.assertEqual(self.request(f"/lab/eval/{scope}/job/hard/rotate/2{suffix}")[0], 200)
                    video.assert_called_once_with(server.RUNS, scope, "job", "hard", "rotate", "2", inspection=inspection)
        for slug in ("quant5", "hard5", "ko5"):
            folder = server.RUNS / ("isaac_20261219_" + slug)
            folder.mkdir()
            (folder / "test.mp4").write_bytes(b"clip")
            self.assertEqual(self.request("/files/" + folder.name + "/test.mp4")[0], 404)

    def test_guides(self):
        for guide in ("README.md", "docs/docker.md"):
            self.assertEqual(self.request("/reader/" + guide)[0], 200)
            self.assertEqual(self.request("/docs/" + guide), (200, None, (server.ROOT / guide).read_bytes()))
        self.assertEqual(self.request("/docs/docker.md"), self.request("/docs/docs/docker.md"))
        for path in ("/docs/../README.md", "/docs/lab_core/server.py", "/docs/reports/%2e%2e/server.py",
                     "/reader/ko5/GUIDE.md", "/docs/hard5/GUIDE.md", "/docs/hard5/MANUAL.md", "/docs/ko5/GUIDE.md"):
            self.assertEqual(self.request(path)[0], 404, path)

    def test_only_loopback_hosts(self):
        for url, method in (("/lab", "GET"), ("/api/inspection/ko/manual", "GET"),
                            ("/api/lab/eval/inspection5_en", "POST")):
            self.assertEqual(self.request(url, method, {"Host":"untrusted.example"})[0], 403)

    def test_collect_needs_one_local_auth_method(self):
        path = "/api/inspection/ko/manual"
        key = "sk-" + "x"*21
        def send(headers):
            conn = HTTPConnection("127.0.0.1", self.port, timeout=5)
            try:
                conn.request("POST", path, json.dumps(dict(stage="collect", tasks=["fit"], per_task=1, batch=1)),
                             {"Content-Type":"application/json", **headers})
                reply = conn.getresponse()
                self.assertNotIn(key.encode(), reply.read())
                return reply.status
            finally:
                conn.close()
        with patch.object(server.manual_web, 'launch', return_value={'id':'fixture'}) as launch:
            self.assertEqual(send({}),401)
            token = {'Authorization':'Bearer '+key}
            self.assertEqual(send(dict(token, Origin='https://example.org')),403)
            self.assertEqual(send({**token, 'X-Telepix-Planner':'codex'}),401)
            launch.assert_not_called()
            self.assertEqual(send(token),202)
            self.assertNotIn(key, str(launch.call_args.args))
            self.assertEqual(launch.call_args.kwargs, dict(api_key=key))
