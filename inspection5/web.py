"""Language-specific HTTP adapters without process-global language switches."""
from collections import Counter
from lab_core.locking import claim
import os
import shlex
import subprocess
import threading
from urllib.parse import parse_qs, urlsplit

from lab_core.http import RequestError, _finite, _json, _public_file, _reap, _tail, cli_busy, locked
from lab_core.metrics import MODELS, POPULATIONS, VARIANTS, CLUTTER_COUNTS, _eval, _rows, _scores
from inspection5.spec import cases, EVALUATIONS, NAMES as TASKS, split

from inspection5.publications import PAIRED, STEM


def comparison_ready(runs):
    return all(_public_file(runs/("isaac_20261219_inspection5_"+language),name)
               for language in ("en","ko") for name in ("audit.json","report_summary.json"))


def publications(runs):
    directory = runs.parent / "reports"
    published = _json(directory,STEM+".json").get("artifacts",{})
    return {key:label for key,label in PAIRED.items() if key in published
            and _public_file(directory,key) and not (directory/key).is_symlink()}


STAGES = {"all": "수집부터 보고서까지", "collect": "시범 수집", "train": "모델 학습",
          "evaluate": "정책 평가", "verify": "기록 검증", "report": "보고서 작성", "compare": "한영 비교 보고서 및 검사 분석"}
DOCS = {"REPORT.md":"보고서 MD", "SUMMARY.pdf":"보고서 PDF", "scenes.csv":"환경 배치 CSV",
        "trials.csv":"시행별 CSV", "EXAMPLES.zip":"보고서·영상 ZIP"}


class Lab:
    def __init__(self, language):
        if language not in ("ko", "en"):
            raise ValueError(language)
        self.language = language
        self.RUN = "isaac_20261219_inspection5_" + language

    def folder(self, runs):
        base = runs / self.RUN
        if base.is_symlink():
            raise RequestError("실험 디렉터리를 확인해 주세요.", 409)
        return base


    def document(self, runs, filename):
        base = self.folder(runs)
        path = _public_file(base, filename) if filename in DOCS else None
        if path is None or (base / filename).is_symlink():
            raise RequestError("보고서가 아직 준비되지 않았습니다.", 404)
        return path


    def frame(self, runs):
        path = _public_file(self.folder(runs), "live.jpg")
        if path:
            try:
                data = path.read_bytes()
                if data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9"):
                    return data
            except OSError:
                pass
        return b""


    def status(self, runs):
        base = self.folder(runs)
        stat = _json(base, "status.json")
        current = {key: stat[key] for key in ("phase", "message", "task", "model", "variant", "updated")
                   if type(stat.get(key)) is str}
        current.update({key: stat[key] for key in ("done", "total") if _finite(stat.get(key))})
        sample_plan = Counter(split(seed) for task, seed in cases() if task == next(iter(TASKS)))
        demos = _rows(base, "clean/data/manifest.json", "episodes")
        counts = Counter(r["task"] for r in demos if r.get("task") in TASKS)
        trained = [m for m in MODELS if _json(base, f"clean/models/{m}/receipt.json")]
        progress = {"clean": {"demos": {t: counts[t] for t in TASKS}, "trained": trained,
                              "splits": dict(Counter(r.get("split") for r in demos if r.get("split") in ("train","val")))}}
        planned = {task: set() for task in TASKS}
        for task, seed in cases(True):
            planned[task].add(seed)
        can_diagnose = True
        for branch in VARIANTS:
            matrix = {m: {} for m in MODELS}
            for m in MODELS:
                for t in TASKS:
                    rows = _eval(base, branch, m, t)
                    matrix[m][t] = _scores(rows)
                    matrix[m][t]["seeds_complete"] = len(rows)==EVALUATIONS and {r["seed"] for r in rows}==planned[t]
                    if len(rows) != EVALUATIONS or {r["seed"] for r in rows} != planned[t]:
                        can_diagnose = False
            progress[branch] = {"matrix": matrix, "weights_from": "clean", "inputs_from": branch}
        image = _public_file(base, "live.jpg")
        busy = locked(base / "bench.lock")
        return dict(run=self.RUN, tasks=TASKS, models=MODELS, variants=VARIANTS, stages=STAGES,
                    demos_per_task=sum(sample_plan.values()), demo_plan=dict(sample_plan),
                    evaluations_per_task=EVALUATIONS, clutter_counts=CLUTTER_COUNTS,
                    populations=POPULATIONS, language=self.language, can_diagnose=False, panel_complete=can_diagnose, state=current, progress=progress, busy=busy,
                    occupied=busy or locked(runs / ".web-job.lock") or cli_busy(runs),
                    live=_json(base, "live.json"), frame=str(image.stat().st_mtime_ns) if image else None,
                    log=_tail(base, "progress.log"), console=_tail(base, "web-console.log"),
                    can_compare=comparison_ready(runs), paired_docs=publications(runs),
                    docs={k: v for k, v in DOCS.items()
                          if _public_file(base, k) and not (base / k).is_symlink()})


    def replays(self, runs, url):
        q = parse_qs(urlsplit(url).query, keep_blank_values=True)
        if set(q) - {"level"} != {"variant", "source", "task"} or any(len(v) != 1 for v in q.values()):
            raise RequestError("실험 조건과 모델, 태스크를 선택해 주세요.")
        level = q.get("level", [None])[0]
        if level is not None and level not in {str(i) for i in CLUTTER_COUNTS}:
            raise RequestError("방해 소품 수는 0~3개 중에서 선택해 주세요.")
        variant, source, task = (q[k][0] for k in ("variant", "source", "task"))
        if task not in TASKS or not ((variant in VARIANTS and source in MODELS)
                                     or (variant in POPULATIONS and source == "demo")):
            raise RequestError("리플레이 조건을 확인해 주세요.")
        base = self.folder(runs)
        if source == "demo":
            rows = [r for r in _rows(base, f"{variant}/data/manifest.json", "episodes")
                    if r.get("task") == task]
        else:
            rows = _eval(base, variant, source, task)
        out = []
        for r in rows:
            if level and r.get("level", 0) != int(level):
                continue
            name = f"video/{source}/{task}/{r['seed']}.mp4"
            rel = f"{variant}/{name}"
            public = r.get("video") == name and _public_file(base, rel)
            fields = ("seed", "task", "variant", "model", "training_variant", "evaluation_variant",
                      "checkpoint_sha256", "input_sha256", "split", "level", "direction", "pick_xy", "goal_xy", "targets",
                      "lighting", "obstacle", "obstacle_contact", "table_z", "table_offset_mm",
                      "instruction", "instruction_id", "texture", "tcp_distance_mm", "tcp_mean_mm_s", "tcp_peak_mm_s",
                      "first_obstacle_step", "first_success_step", "completion_s", "ps", "reason", "success", "metrics", "events", "stages")
            face = f"video/inspection/{source}/{task}/{r['seed']}.mp4"
            face_public = r.get("inspection_video")==face and _public_file(base, f"{variant}/{face}")
            out.append({"inspection_video":f"/files/{self.RUN}/{variant}/{face}" if face_public else None, **{k: r[k] for k in fields if k in r},
                        "video": f"/files/{self.RUN}/{rel}" if public else None})
        return {"rows": out}


    def arguments(self, body):
        stage, branch = body.get("stage"), body.get("variant")
        if not isinstance(stage, str) or stage not in STAGES or set(body) - {"stage", "variant"}:
            raise RequestError("실행 설정을 확인해 주세요.")
        args = [stage]
        if "variant" in body:
            if stage != "evaluate" or not isinstance(branch, str) or branch not in VARIANTS:
                raise RequestError("이 단계에서 실행할 조건을 확인해 주세요.")
            args.extend(["--variant", branch])
        return args


    def launch(self, root, runs, body):
        args = self.arguments(body)
        base = self.folder(runs)
        if args[0] == "compare" and not comparison_ready(runs):
            raise RequestError("두 언어의 평가 검증과 보고서 작성을 먼저 마쳐 주세요.", 409)
        if (os.environ.get("TELEPIX_IN_UST") != "1" or not (root / "inspection5/__main__.py").is_file()
                or not (root / "tools/lab.sh").is_file()):
            raise RequestError("ust 컨테이너와 실험 실행 파일을 확인해 주세요.", 409)
        with (runs / ".web-job.lock").open("a") as lease:
            try:
                claim(lease)
            except BlockingIOError as exc:
                raise RequestError("다른 웹 작업이 진행 중입니다.", 409) from exc
            if locked(base / "bench.lock") or cli_busy(runs):
                raise RequestError("터미널에서 실험이 진행 중입니다.", 409)
            base.mkdir(exist_ok=True)
            logfile = base / "web-console.log"
            if logfile.is_symlink():
                raise RequestError("웹 로그 경로를 확인해 주세요.", 409)
            cmd = ["bash", "tools/lab.sh", "-m", "inspection5", *args]
            try:
                with logfile.open("a", encoding="utf-8") as out:
                    print("\n" + shlex.join(cmd), file=out, flush=True)
                    process = subprocess.Popen(cmd, cwd=root, env=dict(os.environ, TELEPIX_LANG=self.language), pass_fds=(lease.fileno(),),
                                               start_new_session=True, stdin=subprocess.DEVNULL,
                                               stdout=out, stderr=subprocess.STDOUT)
            except OSError as exc:
                raise RequestError("실험 프로그램을 실행할 수 없습니다.", 500) from exc
            threading.Thread(target=_reap, args=(process, logfile), daemon=True).start()
        return {"run": self.RUN, "pid": process.pid, **body}
