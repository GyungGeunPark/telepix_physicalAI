"""Read-only preflight for the full inspection lab, using only Python's standard library."""
import argparse
from pathlib import Path
import os
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
WS = ROOT.parent
WALKER = WS / "3humanoid/UBTech_walker_S2"
NATIVE = WS / ".runtime/isaaclab3/native"
PYTHON = WS / ".venvs/lerobot/bin/python"
OVERLAY = ROOT / ".venv/lib/python3.12/site-packages"
FEATURES = {
    "web": "전체 실험실 웹 서버와 공통 Python",
    "render": "Isaac Lab 수집·정책평가 렌더링",
    "agent": "에이전틱 수집용 API 통신 모듈과 선택적 Codex 로그인",
    "policy": "ACT·Diffusion Policy 학습",
    "pi05": "π0.5 전용 환경과 가중치",
    "groot": "GR00T N1.7 전용 환경과 가중치",
    "report": "PDF 생성·브라우저 검증",
    "saved": "기존 한영 기준 실험 재검산 자료",
}


def accessible(path, mode):
    try:
        if mode == "dir":
            return path.is_dir() and os.access(path, os.R_OK | os.X_OK)
        if mode == "write":
            return path.is_dir() and os.access(path, os.W_OK | os.X_OK)
        mask = os.X_OK if mode == "exec" else os.R_OK
        return path.is_file() and path.stat().st_size > 0 and os.access(path, mask)
    except OSError:
        return False


def run(*args):
    """Never echo child output, paths from the environment, or login details."""
    try:
        return subprocess.run(args, cwd=ROOT, stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              timeout=30, check=False).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def python_probe(python, code, *paths):
    # The preflight itself runs without site-packages. Probe isolated child
    # interpreters with each runtime's own module search path.
    prefix = "import sys; sys.path[:0] = sys.argv[1:]; "
    return run(python, "-IB", "-c", prefix + code, *paths)


def check(feature):
    errors = []

    def need(condition, advice):
        if not condition:
            errors.append(advice)

    def paths(base, names, advice, mode="file"):
        missing = [str(name) for name in names if not accessible(base / name, mode)]
        if missing:
            shown = ", ".join(missing[:4])
            rest = f" 외 {len(missing) - 4}개" if len(missing) > 4 else ""
            errors.append(f"{advice} ({base} 아래 {shown}{rest})")

    if feature == "web":
        paths(ROOT, ["tools/lab.sh", "lab_core/server.py", "static/lab.html", "static/lab.js"],
              "현재 버전의 소스와 정적 파일을 함께 배치하세요.")
        need(accessible(PYTHON, "exec"), f"{PYTHON}과 연결된 Python 3.12를 복원하세요.")
        need(accessible(OVERLAY, "dir"), f"프로젝트 추가 패키지 경로를 복원하세요. {OVERLAY}")
        runs = ROOT / "runs"
        need(accessible(runs if runs.exists() else ROOT, "write"),
             "실행 계정에 runs/ 생성 또는 쓰기 권한이 필요합니다.")
        if not errors:
            need(python_probe(PYTHON, "import cv2, numpy, PIL, lab_core.server", ROOT, ROOT / "src", OVERLAY),
                 "웹 모듈을 불러오지 못했습니다. bash tools/lab.sh -m lab_core.server --help로 원인을 확인하세요.")

    elif feature == "render":
        paths(WALKER, ["simulation/python.sh"], "Isaac Lab 실행 스크립트를 준비하세요.")
        paths(Path("/isaac-sim"), ["setup_python_env.sh", "kit/libcarb.so"], "Isaac Sim 설치를 확인하세요.")
        paths(Path("/workspace/isaaclab"), ["source/isaaclab/isaaclab/app/app_launcher.py"],
              "Isaac Lab 소스를 확인하세요.")
        paths(WS, [".runtime/isaaclab3/native/bin/ffmpeg"],
              "영상 인코더와 심볼릭 링크를 복원하세요.", "exec")
        if not errors:
            # Follow the launcher's override, NGC environment and local fallback in that order.
            need(run("bash", WALKER / "simulation/python.sh", "isaac", "-B", "-c",
                     "import sys, numpy, scipy, importlib.util as u; "
                     "sys.exit(0 if sys.version_info[:2] == (3, 12) and "
                     "all(u.find_spec(m) for m in ('isaaclab', 'isaacsim', 'torch')) else 1)"),
                 "렌더러의 실제 Python 3.12와 Isaac Lab·Isaac Sim·PyTorch 모듈 경로를 확인하세요.")
        need(accessible(Path("/root/.local/bin/uv"), "exec"), "기준 이미지의 /root/.local/bin/uv를 확인하세요.")
        paths(ROOT, [f"runs/isaac_probe/assets/{name}.{ext}" for name in ("fit", "inspect")
                     for ext in ("usdc", "json")], "실험용 USD와 장면 메타데이터를 함께 복원하세요.")
        paths(ROOT / "assets", ["robot.xml", "upstream/a0912.urdf", "studio/wood.jpg", "studio/wood_r.jpg",
                                "studio/workshop.hdr", "studio/sources.json", "hard5/sources.json"],
              "로봇과 작업대 시각 자료를 준비하세요.")
        materials = ("plywood", "grey_plaster", "wooden_planks", "plastered_wall_02", "concrete_floor_02")
        paths(ROOT / "assets/hard5", [f"{m}_{kind}_1k.jpg" for m in materials for kind in ("diff", "rough")],
              "Hard 평가용 색상·거칠기 텍스처를 준비하세요.")
        need(run("nvidia-smi", "-L"), "호스트 NVIDIA 드라이버와 컨테이너 --gpus all 설정을 확인하세요.")

    elif feature == "agent":
        need(python_probe(PYTHON, "import ssl, http.client; from pathlib import Path; from lab_core.manual_agent import ask_api; "
                          "paths=ssl.get_default_verify_paths(); ctx=ssl.create_default_context(); "
                          "assert ctx.verify_mode==ssl.CERT_REQUIRED and ctx.check_hostname and "
                          "(ctx.get_ca_certs() or (paths.capath and any(Path(paths.capath).glob('*.0'))))",
                          ROOT, ROOT / "src", OVERLAY),
             "OpenAI API 통신 모듈과 TLS 인증서 경로를 확인하세요.")
        cli = Path("/root/.local/bin/codex")
        active = accessible(cli, "exec") and run(cli, "login", "status")
        print("  수집 시작 시 API 키를 입력합니다. 계정 권한은 첫 계획 요청에서 검증합니다.")
        print("  선택 사항 · 기존 Codex 로그인 " + ("확인" if active else "없음"))

    elif feature in ("policy", "pi05", "groot"):
        cuda = "import torch; sys.exit(0 if torch.cuda.is_available() else 1)"
        if feature == "policy":
            need(python_probe(PYTHON, cuda, OVERLAY), "학습용 Python의 PyTorch 설치와 CUDA GPU 인식을 확인하세요.")
        if feature == "pi05":
            runtime = WALKER / "runtime"
            baseline = WALKER / "GlobalHumanoidRobotChallenge_2026_Baseline"
            packages = (runtime / "release_20261117/python_packages", runtime / "python_packages", baseline)
            paths(WALKER / "models", ["pi05_base/model.safetensors", "paligemma_tokenizer/tokenizer.model"],
                  "사용 권한이 있는 π0.5 가중치와 PaliGemma 토크나이저를 준비하세요.")
            paths(baseline, ["src/lerobot/policies/pi05/modeling_pi05.py"], "기준 LeRobot 구현을 확인하세요.")
            paths(runtime, ["release_20261117/python_packages", "python_packages"],
                  "π0.5 전용 패키지를 복원하세요.", "dir")
            need(python_probe(PYTHON, "import sentencepiece, safetensors, transformers; " + cuda, *packages),
                 "π0.5용 Python 패키지 및 CUDA 인식을 확인하세요.")
        if feature == "groot":
            weights = Path(os.environ.get("TELEPIX_GR00T_MODELS", WALKER / "models/groot_n17"))
            base = weights / "GR00T-N1.7-3B"
            cosmos = weights / "nvidia/Cosmos-Reason2-2B"
            # Hide any custom root supplied through the environment.
            model_files = [base / f"model-0000{i}-of-00002.safetensors" for i in (1, 2)]
            model_files += [base / name for name in ("config.json", "model.safetensors.index.json", "processor_config.json")]
            model_files += [cosmos / name for name in ("config.json", "model.safetensors", "tokenizer.json")]
            need(all(accessible(p, "file") for p in model_files),
                 "GR00T-N1.7-3B의 두 가중치 조각과 nvidia/Cosmos-Reason2-2B, 설정·토크나이저를 확인하세요.")
            paths(WALKER, ["runtime/groot17_python.sh", "runtime/groot17/ffmpeg7/libavcodec.so.61",
                           "external/isaac_groot_n17/gr00t/model/gr00t_n1d7/gr00t_n1d7.py"],
                  "GR00T 전용 실행 스크립트, FFmpeg와 원본 구현을 확인하세요.")
            paths(WALKER, ["runtime/groot17/video_cpu"], "GR00T 영상 패키지를 복원하세요.", "dir")
            need(accessible(Path("/root/.local/bin/uv"), "exec"), "GR00T 실행용 uv 설치를 확인하세요.")
            need(python_probe(WALKER / "runtime/groot17/venv/bin/python",
                              "import safetensors, transformers; " + cuda),
                 "GR00T 전용 가상환경과 CUDA 인식을 확인하세요.")

    elif feature == "report":
        paths(NATIVE, ["node/bin/node", "browser/browsers/chromium-1200/chrome-linux64/chrome"],
              "브라우저 검증용 Node.js와 Chromium 실행 파일을 준비하세요.", "exec")
        paths(NATIVE, ["browser/node_modules/playwright/index.mjs", "browser/fonts.conf"],
              "Playwright와 글꼴 설정을 복원하세요.")
        paths(NATIVE, ["browser/os-root/usr/lib/x86_64-linux-gnu"], "브라우저 공유 라이브러리를 확인하세요.", "dir")
        paths(WALKER, ["correction_lab/static/fonts/NotoSansKR-wght.ttf"], "PDF용 한국어 글꼴을 준비하세요.")

    elif feature == "saved":
        for lang in ("en", "ko"):
            folder = ROOT / "runs" / f"isaac_20261219_inspection5_{lang}"
            files = ["audit.json", "report_summary.json", "source/original.json", "source/SHA256.json",
                     "clean/data/manifest.json", "easy/eval/inputs.npz", "hard/eval/inputs.npz"]
            for model in ("act", "diffusion", "pi05", "groot"):
                ext = "pt" if model in ("act", "diffusion") else "safetensors"
                files.extend([f"clean/models/{model}/model.{ext}", f"clean/models/{model}/training.json"])
            paths(folder, files, f"{lang} 기준 실험의 원장·입력·체크포인트를 복원하세요.")
        need(python_probe(PYTHON, "from inspection5.provenance import evidence; evidence()",
                          ROOT, ROOT / "src", OVERLAY),
             "보관한 선행 증빙의 일부만 복원했거나 파일 해시가 다릅니다.")
    return errors


def main():
    parser = argparse.ArgumentParser(description="기존 ust에서 전체 실험실의 외부 의존성을 읽기 전용으로 점검합니다.",
                                     epilog="\n".join(f"{key}  {name}" for key, name in FEATURES.items()),
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--feature", action="append", choices=FEATURES, help="기능 선택. 여러 번 지정할 수 있으며 기본은 전체입니다.")
    args = parser.parse_args()
    if not Path("/.dockerenv").exists() or ROOT != Path("/workspace/isaaclab/ust_ws/telepix"):
        print("기존 ust 안에서 실행하세요. 작업공간 전체를 /workspace/isaaclab/ust_ws에 마운트해야 합니다.", file=sys.stderr)
        return 1
    selected = set(args.feature or FEATURES)
    selected.add("web")
    if "agent" in selected:
        selected.add("render")
    failed = 0
    for key, label in FEATURES.items():
        if key not in selected:
            continue
        errors = check(key)
        print(f"[{'점검 필요' if errors else '확인'}] {key} · {label}", flush=True)
        for error in errors:
            print(f"  - {error}", flush=True)
        failed += bool(errors)
    print(f"총 {len(selected)}개 항목 중 점검 필요 {failed}개. 파일 전체 무결성·인증·실제 실험은 별도 확인하세요.")
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
