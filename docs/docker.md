# 조립·검사 실험실 Docker 실행 가이드

한국어와 영어 실험은 같은 `ust` 컨테이너에서 실행합니다. 아래는 **GPU를 사용하는 전체 실험 환경**을 준비하는 방법입니다. 소스만으로 시작할 수 있는 범위와 실험 절차는 [프로젝트 안내](../README.md)를 참고하세요. 명령은 호스트의 Bash에서 실행합니다.

## 다른 PC에서 GPU 실험 실행

Linux x86-64, NVIDIA 드라이버, NVIDIA Container Toolkit, Docker Engine과 Compose를 준비합니다. [NVIDIA의 Isaac Lab 설치 안내](https://isaac-sim.github.io/IsaacLab/main/source/isaaclab/installation.html)에 나온 `nvcr.io/nvidia/isaac-lab:3.0.0`을 GPU용 기반 이미지로 사용합니다. RTX 렌더링에 필요한 Isaac Sim을 포함한 태그를 선택합니다. 프로젝트 코드는 Git에서 받고, 전용 가상환경과 로봇 자산은 별도 파일로 준비합니다.

### 1단계 · 실행 이미지 준비

아래 A와 B 중 한 가지만 진행합니다. 두 방법 모두 결과 이미지 이름은 `telepix-runtime:inspection5`입니다. 이 로컬 태그는 공개 레지스트리에서 자동으로 내려받지 않습니다. [Isaac Sim 사용 조건](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_container.html)을 검토하고 동의한 경우에만 현재 셸에서 `export ACCEPT_EULA=Y`를 실행합니다. 사용 정보 수집에도 동의할 경우에만 `export PRIVACY_CONSENT=Y`를 추가합니다.

**A. 공식 기반 이미지와 전용 런타임으로 직접 빌드**

저장소 최상위에서 진행합니다. 아래 예시는 제공자로부터 받은 `runtime.tar`와 `runtime.tar.sha256` 두 파일만 `$HOME/telepix-files`에 둔 경우입니다. 원본 실험 영상과 사용자 홈을 빌드 경로에 넣지 않습니다. 런타임 TAR는 약 25 GiB이며 Docker 이미지와 임시 파일을 위한 여유 공간도 필요합니다.

```bash
set -euo pipefail
bundle="$HOME/telepix-files"
(cd "$bundle" && sha256sum -c runtime.tar.sha256)
base='nvcr.io/nvidia/isaac-lab:3.0.0@sha256:f70acc9ed3bc3fc67099a0c5715379c432cc9965623cabbaf54f74599997e245'
docker pull "$base"
docker image inspect "$base" --format '{{.Id}} {{.Config.User}} {{.Config.WorkingDir}}'
docker build -f docker/runtime.Dockerfile -t telepix-runtime:inspection5 "$bundle"
```

Dockerfile은 이 장비에서 확인한 이미지 다이제스트를 고정합니다. 공식 이미지의 실행 사용자는 `isaaclab`, 작업 디렉터리는 `/workspace/isaaclab`, 기본 Python은 `/opt/isaaclab-venv/bin/python`입니다. 기본 진입점 `/isaac-sim/runheadless.sh`를 프로젝트 서버 실행기로 바꿉니다. 웹과 학습에 사용하는 Python은 런타임 TAR에서 복원합니다. **공식 이미지만으로는 웹 서버나 학습에 필요한 모든 파일이 준비되지 않습니다.**

공식 이미지의 `ISAACSIM_VERSION`은 `latest-release-6-2` 계열을 가리킵니다. 기존 실험 장비는 Isaac Sim 6.1.0-rc.26을 사용했습니다. 공식 이미지의 메타데이터와 빌드 명령의 구문을 대조했습니다. 새 이미지 빌드, 부팅 및 물리·렌더링 결과의 동등성은 아직 확인하지 않았습니다. 빌드에 성공한 경우 아래 진단을 마친 뒤 먼저 한 작업에 대해 시범 한 건과 세 카메라 영상을 확인하세요.

**B. 이미 빌드한 실행 이미지 받기**

전달받은 이미지의 출처와 배포 권한을 확인합니다. `telepix-runtime.tar`는 A의 `runtime.tar`와 용도가 다릅니다. 아래 두 명령은 전달받은 파일을 둔 디렉터리에서 실행합니다.

```bash
sha256sum -c telepix-runtime.tar.sha256
docker image load -i telepix-runtime.tar
```

두 방법 모두 다음 명령으로 준비 상태를 확인합니다.

```bash
docker image inspect telepix-runtime:inspection5 --format '{{.Id}} {{.Architecture}}'
docker ps -a --filter 'name=^/ust$'
```

기존 `ust`가 있으면 새 컨테이너를 만들지 않습니다. 이 프로젝트의 미리보기를 먼저 열었다면 해당 저장소에서 `docker compose down`으로 미리보기만 종료합니다.

### 2단계 · 모델 경로와 컨테이너 시작

체크아웃한 폴더에서 진행합니다. Compose의 서비스 이름은 `lab`이고 컨테이너 이름은 `ust`입니다. 위에서 설정한 사용 조건 관련 환경 변수를 같은 셸에서 유지합니다. 기본 경로는 저장소의 `models/`입니다. ACT와 Diffusion부터 실행할 경우 이 디렉터리를 비워 두어도 됩니다. VLA를 사용하려면 2절의 `W/models` 아래 구조로 접근 권한이 있는 모델을 준비합니다. 이미 모델이 있는 디렉터리를 `TELEPIX_MODELS`로 지정할 수도 있습니다. 모델 디렉터리에는 다음 경로가 있어야 합니다.

```text
models/
├── pi05_base/model.safetensors
├── paligemma_tokenizer/tokenizer.model
└── groot_n17/
    ├── GR00T-N1.7-3B/       (설정, 토크나이저, 분할 가중치)
    ├── Cosmos-Reason2-2B/   (설정, 토크나이저, 가중치)
    └── nvidia/Cosmos-Reason2-2B -> ../Cosmos-Reason2-2B
```

마지막 항목은 상대 심볼릭 링크입니다. 복사 도구에서 링크를 보존합니다. 현재 모델 식별자, 해시 및 오프라인 로더는 `src/bench_pi05.py`, `bench_gr/native.py`에서 확인할 수 있습니다.

```bash
mkdir -p models
export TELEPIX_MODELS="$PWD/models"
docker compose -f compose.gpu.yaml config --quiet
docker compose -f compose.gpu.yaml up -d
docker compose -f compose.gpu.yaml logs --tail=40 lab
docker exec ust /isaac-sim/kit/python/bin/python3 -IBS tools/doctor.py --feature web --feature render --feature policy --feature report
curl -fsS -o /dev/null -w 'HTTP %{http_code}\n' http://127.0.0.1:8770/lab
```

- [웹 실험실](http://127.0.0.1:8770/lab)에서 한영 전환과 작업 5종을 확인합니다. 화면을 처음 열면 아직 수집한 데이터와 학습 모델이 없습니다. **기준 실험 → 시범 수집**으로 시작합니다. 수집된 Clean 시범 275개가 준비되면 **수동 실험 → 모델 학습**에서 ACT 또는 Diffusion Policy를 학습하고 **정책 평가**에서 해당 체크포인트를 선택합니다.
- `bash tools/lab.sh -m inspection5 --help`로 CLI를 확인합니다. 실행기는 호스트의 작업 폴더와 GPU Compose가 연결한 `tools/`의 상위 폴더가 같은지 확인합니다.
- `docker exec ust /isaac-sim/kit/python/bin/python3 -IBS tools/doctor.py --feature pi05 --feature groot`로 두 VLA를 점검합니다. **에이전틱 수집**은 웹에서 매번 API 키를 입력해 실행할 수 있습니다. 컨테이너에 CLI를 설치하지 않아도 됩니다.
- GPU Compose의 상태 검사는 상시 실행되는 웹 서버의 `/lab` 응답을 확인합니다. 시뮬레이터는 작업이 시작될 때 로드합니다. 기본 포트는 8770이고 `TELEPIX_PORT`로 지정할 수 있습니다. GPU 메모리가 부족하면 `FIVE_RENDERERS=1 docker compose -f compose.gpu.yaml up -d`로 렌더러 수를 제한합니다. 실행 중인 실험이 없을 때만 설정을 바꿉니다.
- 종료할 때는 `docker compose -f compose.gpu.yaml stop`을 사용합니다. 다시 시작하려면 같은 디렉터리에서 `docker compose -f compose.gpu.yaml start`를 사용합니다. 볼륨을 삭제하는 `down -v`를 사용하면 실행 기록을 잃습니다.
- 새 이미지에서 처음 생성된 `runs` 볼륨에는 공용 USD가 들어 있습니다. GPU Compose가 `release/`를 읽기 전용으로 연결합니다. `tools/start_lab.sh`가 서버를 띄우기 전에 Git LFS의 Clean 자료와 자산 해시를 확인하고 비어 있는 언어 경로에만 설치합니다. 6개 묶음은 약 3.14 GiB입니다. 저장소 작업 사본과 Git LFS 캐시, Docker 볼륨에 각각 저장할 공간을 확보하세요. LFS 원본이 없으면 현재 볼륨을 유지합니다. 과거 성적 재현용 데이터는 별도 백업입니다. 비어 있는 작업공간으로 복원할 때만 실행 기록과 보고서의 출처를 확인한 뒤 `runs/`와 `reports/`를 복사합니다. `--feature saved`는 원본을 복원한 장비에서 사용합니다.

### 수집 인증과 새 PC에서의 확인 순서

1. `bash tools/lab.sh tools/doctor.py --feature agent --feature policy`로 렌더러, Python, TLS 인증서와 GPU를 점검합니다. 이 명령은 키를 받거나 유료 요청을 보내지 않습니다.
2. [로컬 수집 화면](http://127.0.0.1:8770/lab?lang=ko#manual-collect)에서 **OpenAI API 키**를 선택하고 본인이 사용할 키를 입력합니다. API 프로젝트에 `gpt-6.3-astra` 모델 권한과 사용 가능 한도가 필요합니다. 입력란은 로컬 GPU 서버에서만 활성화됩니다. 웹 서버는 루프백 주소에서만 사용하세요.
3. 먼저 부품 끼우기 1회를 요청합니다. 첫 번째 시드 계획이 인증을 겸합니다. 서버가 `https://api.openai.com/v1/responses`로 시드 후보, 배치와 앞선 결과를 보내며 `store=false`를 지정합니다. 결과가 올바르면 시뮬레이터가 시작됩니다. 키가 잘못됐거나 모델에 접근할 수 없는 경우 실행 기록에서 사유를 확인합니다. 중간에 실패해도 다른 계정으로 바꾸지 않습니다.
4. 입력한 키는 이 작업의 서버와 수집 프로세스 사이에서 표준 입력 파이프로만 전달합니다. 서버 로그나 실행 파일에 키를 넣지 않습니다. 키는 수집 작업마다 새로 입력하고 [OpenAI 키 관리](https://platform.openai.com/api-keys)에서 폐기할 수 있습니다. [API 키 보호 지침](https://help.openai.com/en/articles/5112595-best-practices-for-api-key-safety)을 따르세요. 브라우저의 네트워크 기록이나 개발자 도구 내보내기 파일을 공유하지 마세요.
5. 학습 시험에는 LFS로 설치한 기준 데이터를 선택하거나 Clean 시범 5종 × 55개를 한 기록으로 수집합니다. ACT는 최소 2 epochs, 두 VLA는 배치 32에서 최소 8 steps로 동작을 확인할 수 있습니다. 정책평가에서 방금 학습한 체크포인트, 작업 한 개와 Easy 또는 Hard 1회를 선택합니다. 단축 학습은 실행 확인용입니다.

### 제공자용 런타임 패키지 준비

기존 `ust`의 마운트된 가상환경은 일반적인 기반 이미지 저장만으로 전달되지 않습니다. `tools/pack_runtime.py`는 런타임과 가상환경을 컨테이너 경로 그대로 묶고 `docker/runtime.Dockerfile`에서 기반 이미지에 추가합니다. 연구 파일과 가상환경이 모두 있는 기존 장비에서만 아래 준비 단계를 실행합니다.

- 구성 파일은 약 25 GiB이며 uv, CPython, 전용 Python 환경, 영상 처리·보고서 도구, 로봇 자산을 포함합니다. 과거 보고서와 선행 발행 자료 8개는 포함하지 않습니다. 실제 학습 가중치, 학습 에피소드, 평가 원장 전체, 개인 계정 홈과 인증은 수집 대상에서 제외합니다. **내부 전송용**이며 소스 공개 범위에 포함하지 않습니다.
- 수령자에게 제공하기 전 빌드 목록과 실제 파일을 검토하고 Isaac Sim·모델 코드·자산·선행 자료의 공유 권한 및 라이선스를 확인합니다. 배포를 허용받지 않은 파일은 공유하지 않습니다.
- 이 프로젝트에서는 새 컨테이너가 필요하면 작업을 멈추고 사용자 지시를 기다립니다. 아래 빌드 및 Docker 저장 명령은 관리자가 승인 후 실행할 수 있도록 제공합니다. 실제 새 이미지 빌드와 다른 장비 부팅 검증은 아직 진행하지 않았습니다.

```bash
set -euo pipefail
umask 077
out=$(mktemp -d "$HOME/telepix-runtime.XXXXXXXX")
mkdir "$out/context"
proj=/workspace/isaaclab/ust_ws/telepix
docker exec -w "$proj" ust /isaac-sim/kit/python/bin/python3 -IBS tools/pack_runtime.py > "$out/files.txt"
printf '검토할 파일 목록 %s\n' "$out/files.txt"
```

목록 검토 후 같은 Bash 세션과 프로젝트 경로에서 진행합니다. 아래에서 생성한 두 파일이 A에서 쓰는 런타임과 체크섬입니다. 배포 전 파일의 출처와 수령자 권한을 별도로 확인하세요.

```bash
docker exec -w "$proj" ust /isaac-sim/kit/python/bin/python3 -IBS tools/pack_runtime.py --tar > "$out/context/runtime.tar"
tar -tf "$out/context/runtime.tar" | sed 's|/$||' > "$out/packed.txt"
cmp "$out/files.txt" "$out/packed.txt"
(cd "$out/context" && sha256sum runtime.tar > runtime.tar.sha256)
```

B의 완성 이미지를 준비해야 한다면 다음 명령을 사용합니다. 개인 계정으로 작업한 컨테이너를 그대로 저장하지 마세요. [Docker 이미지 저장 시에는 상위 레이어도 포함됩니다](https://docs.docker.com/reference/cli/docker/image/save/). GPU 기반 이미지는 위에서 명시한 공식 이미지를 사용합니다.

```bash
docker build -f docker/runtime.Dockerfile -t telepix-runtime:inspection5 "$out/context"
docker image save telepix-runtime:inspection5 -o "$out/telepix-runtime.tar"
(cd "$out" && sha256sum telepix-runtime.tar > telepix-runtime.tar.sha256)
```

GPU용 Compose는 저장소의 각 소스 디렉터리를 읽기 전용으로 연결합니다. `runs`와 `reports`는 쓰기 가능한 Docker 볼륨입니다. 이미지 안의 가상환경을 가리는 프로젝트 전체 마운트를 추가하지 않습니다.

## 1. 기존 컨테이너로 시작

```bash
cd "$HOME/ust_ws/telepix"
docker inspect ust --format '{{.State.Status}} {{.Config.Image}} {{.Image}} {{.HostConfig.NetworkMode}}'
docker inspect ust --format '{{range .Mounts}}{{println .Source "->" .Destination .RW}}{{end}}'
```

- `running`이면 그대로 사용합니다. `exited` 또는 `created` 상태일 때만 `docker start ust`로 시작합니다.
- `No such object`이면 Docker 연결 대상과 `docker ps -a`를 확인합니다. 기존 장비에서는 새로 만들기 전에 관리자에게 확인하세요. 새 장비용 생성 예시는 3절에 있습니다.
- `$HOME/ust_ws` 전체가 `/workspace/isaaclab/ust_ws`에 읽기·쓰기로 연결되어야 합니다. `tools/lab.sh`는 현재 프로젝트의 실제 경로와 컨테이너에 연결된 경로를 비교한 뒤 컨테이너 안에서 Python을 실행합니다.

```bash
docker exec ust nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
bash tools/lab.sh -c 'import sys, torch, cv2; print(sys.executable, sys.version.split()[0], torch.__version__, cv2.__version__, torch.cuda.is_available())'
bash tools/lab.sh -m lab_core.server --help
bash tools/lab.sh -m lab_core.server --host 127.0.0.1 --port 8770
```

[실험실](http://127.0.0.1:8770/lab)을 열고 한국어·영어 전환 및 조립·검사 다섯 작업을 확인합니다. `--network host`를 사용하므로 `-p` 옵션 없이 호스트의 8770번 포트를 직접 씁니다. 서버가 이미 실행 중이면 중복으로 띄우지 말고 다른 터미널에서 응답을 확인합니다.

```bash
curl -fsS -o /dev/null -w 'HTTP %{http_code}\n' http://127.0.0.1:8770/lab
```

정상 응답은 `HTTP 200`입니다. 웹 응답만으로는 렌더링이나 학습 가능 여부를 판단할 수 없습니다. 종료 시에는 실행 중인 실험이 없는지 확인하고 서버를 시작한 터미널에서 `Ctrl+C`를 누릅니다. 다른 작업도 사용하는 `ust`는 계속 켜 둡니다.

## 2. 이미지와 작업공간

다음 값은 기존 실험 장비의 `docker inspect ust`, `docker image inspect` 및 컨테이너 내부에서 확인한 구성입니다. 장비와 소프트웨어 버전은 재현을 위한 기록입니다.

| 구분 | 확인한 값 |
|---|---|
| 기존 이미지 | 연구 장비 전용 로컬 이미지, `linux/amd64`. 정확한 이름과 ID는 1절의 `docker inspect`로 확인 |
| 호스트 | Docker Engine 29.10.2, NVIDIA Container Toolkit 1.20.2, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 드라이버 595.99.02 |
| 컨테이너 | Ubuntu 24.04.5 LTS, Isaac Lab `3.0.0`, Isaac Sim `6.1.0-rc.26+release.49347.2d230af4.gl` |
| 웹·학습용 Python | `.venvs/lerobot/bin/python`, Python 3.12.14, PyTorch `2.10.0+cu128`, OpenCV 5.1.0 |
| 실행 계정 | 이미지 사용자 `isaaclab`, UID·GID `1000:1000`, `HOME=/root`. 같은 UID의 `ubuntu`로 표시될 수 있습니다. |
| 실행 위치 | 기본 `/workspace/isaaclab`, 프로젝트 `/workspace/isaaclab/ust_ws/telepix` |
| 장치와 네트워크 | `--gpus all`, `/dev/dri`, `--network host`, `--ipc host` |

새 장비에는 Docker Engine, NVIDIA 드라이버, Docker에 연결된 NVIDIA Container Toolkit과 작업공간을 준비합니다. 호스트에서 `docker version`, `nvidia-smi`, `nvidia-ctk --version` 및 `id`를 확인합니다. 컨테이너 UID가 실험 폴더와 캐시를 읽고 쓸 수 있어야 합니다. 새 환경에서는 `telepix/runs/` 경로를 먼저 준비합니다. 다른 계정으로 이전할 때는 디렉터리별 권한을 점검합니다.

### 이미지 외에 복원할 항목

작업공간 기준 경로는 컨테이너의 `/workspace/isaaclab/ust_ws`입니다. 아래 표의 `W`는 그 안의 `3humanoid/UBTech_walker_S2`입니다. 이미지에는 호스트에 보관된 가상환경, 모델 및 실험 산출물이 포함되지 않습니다. 가중치와 제3자 소프트웨어는 각각의 배포·사용 조건과 접근 권한을 확인한 뒤 준비하세요. 복원할 때 숨김 디렉터리와 심볼릭 링크를 유지합니다.

| 기능 | 확인할 경로 |
|---|---|
| 웹·공통 실행 | `telepix/`의 현행 코드와 정적 파일, `.venvs/lerobot/`, `telepix/.venv/lib/python3.12/site-packages/` |
| 장면과 결과 | `telepix/assets/`, `telepix/runs/isaac_probe/assets/`, 기존 결과를 재검산할 때만 현재 조립·검사의 `telepix/runs/` 원본과 검산 기록 |
| Isaac Lab 렌더링 | `W/simulation/python.sh`, `.venvs/isaaclab3/`, `.runtime/isaaclab3/native/`, 컨테이너의 `/isaac-sim/setup_python_env.sh`와 `/workspace/isaaclab/` |
| π0.5 | `W/models/pi05_base/`, `W/models/paligemma_tokenizer/`, `W/runtime/release_20261117/python_packages/`, `W/runtime/python_packages/`, `W/GlobalHumanoidRobotChallenge_2026_Baseline/` |
| GR00T N1.7 | `W/models/groot_n17/`의 `GR00T-N1.7-3B` 및 `nvidia/Cosmos-Reason2-2B`, `W/runtime/groot17_python.sh`, `W/runtime/groot17/`, `W/external/isaac_groot_n17/` |
| 브라우저 검증·보고서 | `.runtime/isaaclab3/native/`의 `node/` 및 `browser/`, `W/correction_lab/static/fonts/NotoSansKR-wght.ttf` |

가상환경은 컨테이너의 `/root/.local/share/uv/python/` 및 `/isaac-sim/kit/python/`을 참조합니다. 이 환경의 `uv` 실행 파일은 `/root/.local/bin/uv`입니다. 컨테이너에서 `/root/.local/bin/codex login status`가 성공하는 경우 수집 화면에서 Codex 인증을 선택할 수도 있습니다. 새 PC의 기본 방식은 작업별 API 키 입력입니다. 로그인 정보는 작업공간이나 이미지에 담지 않습니다.

### 기능별 사전 점검

`tools/doctor.py`는 Python 표준 라이브러리로 시작하며, 설치된 학습용 Python이 있으면 별도 프로세스에서 모듈과 GPU 접근을 검사합니다. 실험을 시작하거나 패키지를 설치하지 않습니다. 아래 첫 명령은 `tools/lab.sh`용 가상환경이 없어도 기존 이미지에 포함된 Isaac Sim의 Python으로 실행할 수 있습니다.

```bash
docker exec -w /workspace/isaaclab/ust_ws/telepix ust /isaac-sim/kit/python/bin/python3 -IBS tools/doctor.py
docker exec -w /workspace/isaaclab/ust_ws/telepix ust /isaac-sim/kit/python/bin/python3 -IBS tools/doctor.py --help
```

`.venvs/lerobot/bin/python`과 `tools/lab.sh`가 준비된 뒤에는 아래 명령으로 필요한 기능만 좁혀서 확인할 수 있습니다.

```bash
cd "$HOME/ust_ws/telepix"
bash tools/lab.sh tools/doctor.py --feature web
bash tools/lab.sh tools/doctor.py --feature agent --feature pi05
```

| 선택값 | 확인 범위와 조치 |
|---|---|
| `web` | 공통 Python, 서버 모듈과 정적 파일, `runs/` 쓰기 권한을 확인합니다. 끊어진 Python 심볼릭 링크와 작업공간의 UID·GID를 점검하세요. |
| `render` | NVIDIA 장치 조회, 렌더러가 선택한 Python 3.12와 Isaac 모듈 탐색, FFmpeg, 렌더링용 USD·장면 파일과 텍스처를 확인합니다. 드라이버 및 `--gpus all` 설정과 `runs/isaac_probe/assets/`를 점검하세요. |
| `agent` | `render` 점검과 HTTPS 모듈, TLS 인증서 경로 및 선택적 Codex 로그인 상태를 확인합니다. 실제 API 인증은 웹 수집을 시작할 때 진행합니다. |
| `policy` | ACT·Diffusion Policy용 PyTorch의 CUDA 인식 여부를 확인합니다. |
| `pi05`, `groot` | 해당 모델용 실행 환경, 사전학습 가중치와 토크나이저 파일, CUDA 접근을 각각 확인합니다. 사용 권한이 있는 모델 원본을 위 표의 위치에 배치하세요. |
| `report` | 브라우저 검증과 PDF 생성에 사용할 Node.js, Playwright, Chromium과 글꼴 경로를 확인합니다. |
| `saved` | 기존 한영 기준 실험 원장, 입력, 체크포인트와 선행 자료의 해시를 확인합니다. 원본을 보유한 장비에서만 전체 검산이 가능합니다. |

기본값은 전체 점검이며 모든 선택에 `web`이 포함됩니다. 선택 범위의 모든 점검이 통과하면 종료 코드는 `0`, 누락이나 실행 실패가 있으면 `1`입니다. 파일 존재 및 접근 검사로는 실제 모델 적재, RTX 렌더링, 인증, 원본 데이터의 무결성까지 확인할 수 없습니다. 기존 실험 원본 전체를 복원한 경우 `bash tools/lab.sh -m inspection5.verify_saved`로 별도 검산합니다.

컨테이너 작업 디렉터리를 찾지 못하면 `docker inspect`의 마운트 출력부터 확인하세요. 호스트 경로는 바꿀 수 있지만 프로젝트 폴더 이름은 `telepix`, 컨테이너 쪽 목적지는 `/workspace/isaaclab/ust_ws`로 유지합니다. 예를 들어 호스트에서 `$HOME/ust_ws/telepix`에 소스가 있다면 새 컨테이너의 바인드 마운트 인수는 `--mount "type=bind,src=$HOME/ust_ws,dst=/workspace/isaaclab/ust_ws"`입니다. 폴더 하나만 연결하면 형제 디렉터리의 모델과 가상환경을 찾지 못합니다.

## 3. 승인 후 새 장비에 구성하는 예시

**아래 생성 절차는 실행 검증하지 않았습니다.** 기존 실험 장비에서 사용 중인 `ust`는 그대로 유지합니다. 관리자가 새 장비에 작업공간을 복원하고 새 컨테이너 생성을 승인한 경우에만 사용합니다. 동일한 이름이 있으면 생성하지 않습니다.

전체 작업공간이 있는 경우에도 공식 기반 이미지와 검토한 자산으로 위에서 만든 실행 이미지를 사용합니다. 이 절의 생성 방식은 복원한 작업공간으로 이미지의 작업공간을 덮어 가리므로 숨김 폴더를 포함한 전체 자료가 있어야 합니다. 소스만 받은 경우 맨 위의 GPU Compose 절차를 사용합니다.

```bash
image='telepix-runtime:inspection5'
docker image inspect "$image" --format '{{.Id}} {{.Os}}/{{.Architecture}}'
```

다음은 같은 Bash 세션에서 실행하는 예시입니다. 호스트에서 `ws`와 `cache`를 실제 경로로 조정합니다. GUI는 현재 로그인 세션의 `DISPLAY`와 읽을 수 있는 `XAUTHORITY` 파일이 모두 있을 때 연결합니다. 기존 컨테이너의 기본값 `:1`은 로그인 세션의 화면 번호와 다를 수 있습니다. 브라우저에서 실험실에 접속하는 데는 X11 연결이 필요하지 않습니다.

```bash
(
    set -euo pipefail
    ws="$HOME/ust_ws"
    cache="$HOME/docker/isaac-sim"
    docker image inspect "$image" >/dev/null
    if docker container inspect ust >/dev/null 2>&1; then
        echo '기존 ust 컨테이너를 확인하세요.'
        exit 1
    fi
    test -f "$ws/telepix/tools/lab.sh"
    test -d "$ws/.venvs/lerobot"
    mkdir -p "$cache"/{cache/{kit,ov,pip,glcache,computecache},logs,data,documents}
    gui=(-e DISPLAY=)
    if [[ -n "${DISPLAY:-}" && -f "${XAUTHORITY:-}" && -r "${XAUTHORITY:-}" ]]; then
        gui=(-e DISPLAY -e XAUTHORITY=/root/.Xauthority
             --mount type=bind,src=/tmp/.X11-unix,dst=/tmp/.X11-unix,readonly
             --mount "type=bind,src=$XAUTHORITY,dst=/root/.Xauthority,readonly")
    fi
    docker create -it --name ust --user isaaclab --workdir /workspace/isaaclab \
        --entrypoint /bin/bash --gpus all --network host --ipc host \
        --device /dev/dri:/dev/dri -e NVIDIA_DRIVER_CAPABILITIES=all \
        -e ACCEPT_EULA -e PRIVACY_CONSENT "${gui[@]}" \
        --mount "type=bind,src=$ws,dst=/workspace/isaaclab/ust_ws" \
        --mount "type=bind,src=$cache/cache/kit,dst=/isaac-sim/kit/cache" \
        --mount "type=bind,src=$cache/cache/ov,dst=/root/.cache/ov" \
        --mount "type=bind,src=$cache/cache/pip,dst=/root/.cache/pip" \
        --mount "type=bind,src=$cache/cache/glcache,dst=/root/.cache/nvidia/GLCache" \
        --mount "type=bind,src=$cache/cache/computecache,dst=/root/.nv/ComputeCache" \
        --mount "type=bind,src=$cache/logs,dst=/root/.nvidia-omniverse/logs" \
        --mount "type=bind,src=$cache/data,dst=/root/.local/share/ov/data" \
        --mount "type=bind,src=$cache/documents,dst=/root/Documents" \
        "$image"
    docker start ust
)
```

기존 장비는 `--privileged`, `--security-opt label=disable` 및 `/dev/bus/usb`와 `/dev/shm`의 직접 마운트도 사용합니다. 생성 예시에서는 권한 범위를 줄이기 위해 이 설정을 생략했습니다. 새 장비에서는 `/dev/dri` 접근 권한과 GPU 인식 여부를 먼저 확인합니다. 이어서 1절의 실행 확인과 2절의 사전 점검을 진행하고 웹에서 실제 장면을 렌더링하여 확인합니다. 원본 자료가 로컬에 있으면 NAS 연결은 필요하지 않습니다.
