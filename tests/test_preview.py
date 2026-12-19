"""Check that an unconfigured preview never reads recordings or launches jobs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from lab_core import server
from tools.preview import Preview


class PreviewTests(TestCase):
    def test_preview_matches_empty_current_lab(self):
        with TemporaryDirectory() as tmp:
            runs = Path(tmp)
            for lang, lab in server.LABS.items():
                base = "/api/inspection/" + lang
                scope = "inspection5_" + lang
                expected = {
                    base: dict(lab.status(runs), preview=True),
                    base + "/replays": {"rows": []},
                    base + "/manual": server.manual_web.status(runs, lang),
                    "/api/lab/eval/" + scope: server.evaluation.status(runs, scope),
                }
                # The public preview cannot expose or request local authentication.
                self.assertNotIn("planner", Preview.routes[base + "/manual"])
                self.assertIn("model", expected[base + "/manual"].pop("planner"))
                for url, data in expected.items():
                    self.assertEqual(json.loads(json.dumps(Preview.routes[url])),
                                     json.loads(json.dumps(data)), url)
            self.assertEqual(list(runs.iterdir()), [])
        self.assertEqual(len(Preview.routes), 8)

    def test_preview_cannot_launch_or_publish(self):
        from lab_core.http import RequestError
        instance = object.__new__(Preview)
        with self.assertRaises(RequestError) as error:
            instance.post()
        self.assertEqual(error.exception.status, 403)
        self.assertFalse(Preview.reports)
        self.assertFalse(any("results" in url or "files" in url for url in Preview.routes))
