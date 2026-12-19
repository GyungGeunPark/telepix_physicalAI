# TelePIX 조립·검사 실험실

[한국어 실험실](http://127.0.0.1:8770/lab?lang=ko) · [영어 실험실](http://127.0.0.1:8770/lab?lang=en) · [한영 비교](http://127.0.0.1:8770/lab#languages) · [Docker 설치·생성 가이드](docs/docker.md)

현재 실행 대상은 `inspection5` 한 버전입니다. 상단에서 한국어와 영어 지시문을 전환합니다. 두 언어의 시범, 체크포인트와 평가 원장은 별도로 관리합니다.

| 작업 | 코드 | 확인 항목 |
|---|---|---|
| 부품 끼우기 | `fit` | 삽입부 정렬과 안착 |
| 부품 포개기 | `stack` | 받침 위 정렬과 놓기 |
| 큐브샛 패널 장착 | `panel` | 패널 방향과 장착부 결합 |
| 카메라 앞 검사 | `inspect` | 앞면 표식 노출, 정지와 파지 유지 |
| 검사 대상 회전 | `rotate` | 왼쪽·정면·오른쪽 순서로 표식 노출, 정지와 파지 유지 |

## 저장소와 Clean 데이터 받기

[Git LFS](https://git-lfs.com/)를 설치한 후 다음 명령을 실행합니다. 소스와 함께 약 3.14 GiB의 실험 자료를 받습니다. GitHub의 소스 ZIP을 받는 경우 LFS 원본이 빠질 수 있습니다.

```bash
git lfs install
git clone https://github.com/GyungGeunPark/telepix_physicalAI.git
cd telepix_physicalAI
git lfs pull
git lfs fsck
```

화면과 코드만 확인하려면 복제 명령 앞에 `GIT_LFS_SKIP_SMUDGE=1`을 붙이고 LFS 다운로드와 검사를 생략합니다. 필요한 경우 나중에 `git lfs pull`을 실행할 수 있습니다.

| 공개 자료 | 한국어 | 영어 | 합계 |
|---|---:|---:|---:|
| Clean 학습 시범 | 250 | 250 | 500 |
| Clean 검증 시범 | 25 | 25 | 50 |
| 기본 시범 영상 | 275 | 275 | 550 |
| 검사 카메라 추가 영상 | 110 | 110 | 220 |
| ACT, Diffusion Policy, π0.5, GR00T N1.7 학습 결과 | 4 | 4 | 8 |

`release/clean-v1/`에는 언어별로 `data`, `video`, `models` 세 묶음과 SHA-256 색인이 있습니다. 수집·학습 당시의 코드 사본, 학습·검증 분할, 지시문과 모델별 학습 기록은 입력을 대조하는 데 사용합니다. 코드 사본은 실행용 파일과 별도로 보관합니다. 평가 시도 원본, 수동 실험, 과거 보고서, 비공개 실행 환경과 사전학습 모델은 별도로 관리합니다.

**시범 수를 해석할 때** 한영 실험은 같은 물리 궤적에 각 언어의 지시문을 연결합니다. 언어별로 275개씩 저장한 550개 기록에서 서로 다른 궤적은 275개입니다. 동일한 궤적이 학습과 검증에 나뉘어 들어가지 않도록 두 언어에서 같은 학습·검증 분할을 사용합니다.

## 처음 실행하는 PC

호스트에 Python 가상환경을 만들 필요가 없습니다. 저장소를 내려받고 `compose.yaml`이 있는 폴더에서 Docker Compose를 사용합니다. 사용 목적에 따라 아래에서 한 가지 방법을 선택합니다.

| 사용 목적 | 준비물 | 실행 방법 |
|---|---|---|
| 한영 화면과 실험 설정 확인 | Docker와 Compose | `docker compose up -d` |
| 실제 시뮬레이션·학습·평가 | Linux x86-64, NVIDIA GPU와 드라이버, Container Toolkit, 전용 런타임 이미지 | [Docker 가이드](docs/docker.md)의 다른 PC에서 GPU 실험 실행 절차 |

### Docker로 웹 화면 확인

```bash
docker compose version
docker compose up -d
docker compose ps
```

[웹 실험실](http://127.0.0.1:8770/lab)에서 **읽기 전용 미리보기** 표시를 확인합니다. 언어와 작업을 선택하고 수집 환경, 모델별 학습 파라미터, 평가 조건을 살펴볼 수 있습니다. 이 모드는 `python:3.12-slim`과 Python 표준 라이브러리를 사용합니다. 시뮬레이터와 모델이 없으므로 실행 요청은 차단하며 예시 점수나 영상을 생성하지 않습니다.

- 이미 8770 포트를 쓰고 있다면 `TELEPIX_PORT=18770 docker compose up -d`로 실행하고 [18770 포트](http://127.0.0.1:18770/lab)를 엽니다.
- 문제가 생기면 `docker compose logs preview`로 확인합니다. 미리보기 종료 명령은 `docker compose down`입니다.

### 다른 PC에서 GPU 실험 실행

GPU 실험의 기반은 [NVIDIA Isaac Lab 3.0.0](https://isaac-sim.github.io/IsaacLab/main/source/isaaclab/installation.html)의 `nvcr.io/nvidia/isaac-lab:3.0.0`입니다. 이 이미지에는 시뮬레이터가 들어 있습니다. 웹 실험실과 정책 학습에는 프로젝트의 Python 가상환경, 로봇 자산, 영상 처리 도구도 필요합니다.

1. Linux x86-64에서 NVIDIA 드라이버, NVIDIA Container Toolkit과 Docker Compose를 준비합니다.
2. [GPU 설치 가이드](docs/docker.md)에서 NVIDIA 이용 조건과 환경 변수 설정을 확인합니다. 전용 런타임 파일을 받아 `telepix-runtime:inspection5`를 빌드하거나 준비된 이미지를 로드합니다. 공식 기반 이미지에 별도 런타임을 더해 만드는 로컬 태그입니다. 공개 소스만으로는 GPU 실험을 실행할 수 없습니다.
3. 미리보기를 실행 중이면 `docker compose down`으로 종료합니다. 모델 폴더를 준비한 뒤 아래 명령을 실행합니다. ACT와 Diffusion Policy는 빈 모델 폴더로 시작할 수 있습니다. 두 VLA에는 사전학습 가중치와 토크나이저가 필요합니다.

```bash
mkdir -p models
docker image inspect telepix-runtime:inspection5 --format '{{.Id}}'
docker compose -f compose.gpu.yaml config --quiet
docker compose -f compose.gpu.yaml up -d
docker compose -f compose.gpu.yaml ps
bash tools/lab.sh tools/doctor.py --feature web --feature render --feature policy --feature agent
```

[웹 실험실](http://127.0.0.1:8770/lab)에서 언어와 작업을 선택합니다. 빈 실행 볼륨에서 GPU 서버를 시작하면 다운로드한 두 언어의 Clean 자료가 자동으로 설치됩니다. **수동 실험 → 모델 학습 → 기준 시범**에서 데이터가 표시되는지, **정책 평가**에서 언어별 기준 모델이 4개인지 확인합니다. 시범은 **기준 실험**의 재생 화면에서 볼 수 있습니다. 새 실험을 직접 수집하려면 **수동 실험 → 에이전틱 수집**을 사용합니다. 에이전틱 수집은 아래 안내에 따라 작업을 시작할 때 본인의 OpenAI API 키를 입력합니다. 실행 원장과 보고서는 Docker 볼륨에 보관합니다.

- 접속에 실패하면 `docker compose -f compose.gpu.yaml logs --tail=40 lab`으로 시작 로그를 확인합니다.
- 실험을 마치면 `docker compose -f compose.gpu.yaml stop`으로 종료하고 `docker compose -f compose.gpu.yaml start`로 재시작합니다. 기록을 유지하려면 볼륨을 삭제하지 마세요.
- 아래의 실험 및 검사 명령은 GPU 모드에서 저장소 최상위 폴더를 기준으로 실행합니다.

### 나중에 LFS 자료를 설치하는 경우

서버가 시작된 후 자료를 받았다면 아래 명령으로 확인하고 설치합니다. 이미 실행 기록이 있는 언어 폴더에는 덮어쓰지 않습니다.

```bash
git lfs pull
bash tools/lab.sh tools/clean_release.py verify
bash tools/lab.sh tools/clean_release.py install
```

공개된 Clean 자료만으로 수동 학습과 새 정책평가를 시작할 수 있습니다. 전용 런타임과 모델별 외부 의존성은 [Docker 실행 가이드](docs/docker.md)에 정리했습니다. 기존 8,000회 평가의 원장을 대조하는 아래 명령은 그 원본을 별도로 복원한 경우에만 사용합니다.

## 기존 결과를 변경하지 않고 확인하기

원본 데이터와 체크포인트, 소스 사본, 평가 원장 및 언어별 검산 기록이 있는 경우에만 사용합니다. 새 PC에서 직접 수집하거나 학습하기 전에 이 명령을 실행할 필요는 없습니다.

```bash
bash tools/lab.sh -m inspection5.verify_saved
# 한 언어만 확인할 경우
bash tools/lab.sh -m inspection5.verify_saved --language ko
```

원본 소스와 CAD 해시, 학습·검증 분할, 모델 4종, 두 평가 조건의 영상과 궤적을 확인합니다. 양쪽을 함께 검사하면 임시 폴더에서 대응 시드 4,000쌍의 CSV를 재생성해 발행본과 대조합니다. 기존 한영 발행본을 보관소로 옮긴 뒤에는 등록한 두 평가 원장과 CSV의 SHA-256이 모두 일치해야 합니다. 일부만 복원한 자료는 검산을 통과할 수 없습니다. 기존 원장·보고서에 쓰지 않습니다. 경로를 정리하면서 변경된 검산기 해시는 따로 표시하며, 판정과 통계는 저장된 값과 모두 일치해야 합니다.

## 수동 실험에서 수집하기

1. 이 PC에서 [수동 실험 → 에이전틱 수집](http://127.0.0.1:8770/lab?lang=ko#manual-collect)을 열고 원하는 작업을 선택합니다. **OpenAI API 키**를 선택해 입력란에 본인의 [프로젝트 API 키](https://platform.openai.com/api-keys)를 입력합니다. 이 PC에서 이미 로그인한 Codex가 있으면 해당 방식도 직접 선택할 수 있습니다.
2. 에피소드마다 바꿀 환경 항목을 선택합니다. **Clean 기본값**으로 물체와 목표 배치만 바꾸는 조건을 복원할 수 있습니다.
3. 작업별 시도 수와 한 회차의 최대 시도 수를 각각 1~55로 설정하고 **수집 시작**을 누릅니다. 성공 개수와 시도 개수를 구분합니다.
4. 첫 수집 계획을 요청할 때 인증과 모델 접근 권한을 확인합니다. 허용된 후보 안에서 요청한 수만큼 중복 없이 시드가 도착하면 시뮬레이션을 시작합니다. 인증 오류나 한도 초과가 발생하면 해당 작업이 중단됩니다.
5. 실행 기록에서 선택 항목과 실제 배치값, 성공·실패 영상 및 계획 이력을 확인합니다. 이전 설정을 불러와도 새 실행은 별도 폴더에 기록합니다.

**키 사용 범위**  입력란은 제출 직후 비워집니다. 키는 이번 수집 프로세스의 메모리에서만 사용하고 파일, 브라우저 저장소, 모델 설정, 실행 이력에 저장하지 않습니다. 여러 회차로 나누면 각 회차마다 API 요금이 발생할 수 있습니다. 키는 로컬 서버에서 [OpenAI Responses API](https://developers.openai.com/api/docs/quickstart)로만 보냅니다. 이 실험실을 외부에 공개하거나 키를 저장소에 올리지 마세요. API 키를 잃어버리거나 노출했다면 [키 관리 화면](https://platform.openai.com/api-keys)에서 폐기합니다.

**첫 실행 확인**  수집만 점검하려면 부품 끼우기 1회로 시작합니다. 이 영상은 재생할 수 있습니다. 학습까지 이어가려면 Clean 기본값에서 다섯 작업을 모두 선택하고 작업별 55개씩 성공한 하나의 수집 기록이 필요합니다. 모델 학습과 정책평가에는 GPT 인증이 필요하지 않습니다. 공개 저장소에는 로그인이나 API 키가 들어 있지 않습니다.

| 환경 선택 | 켰을 때 바뀌는 값 |
|---|---|
| 물체 배치 | 집을 물체의 시작 XY |
| 목표·기준 배치 | 삽입부, 포개기 받침, 패널 장착부 또는 검사 기준점의 XY |
| 조명 변화 | 화이트밸런스, 광량, 입사·반사각 |
| 상판 높이 | 기준 대비 최대 ±30 mm. 전문가의 손 높이도 함께 보정합니다. |
| 배경 질감 | 작업면의 재질과 무늬 |
| 방해물 | 배치와 개수, 크기 |

모든 항목을 끄면 기준 장면이 고정됩니다. GPT-6.3 Astra는 시드와 순서를 고르고 Isaac Lab의 전문가가 동작을 실행합니다. 양쪽 고정 카메라와 손목 카메라로 촬영합니다.

## 수동 실험에서 모델 학습하기

**수동 실험 → 모델 학습**에서 기준 데이터 또는 작업별 Clean 성공 시범을 55개씩 갖춘 수동 수집 기록을 선택합니다. 맞춤 환경의 시범은 재생과 비교에 사용할 수 있습니다. 한 번에 한 모델씩 학습합니다.

| 모델 | 학습량 | 배치 | LoRA rank / alpha | 학습률 |
|---|---:|---:|---:|---|
| ACT, Diffusion Policy | 140 epochs | 256 | 8 / 16 | 기본 0.0018, LoRA 0.0008 |
| π0.5 | 900 steps | 32 | 16 / 32 | LoRA 0.00015, 헤드 0.001 |
| GR00T N1.7 | 900 steps | 32 | 16 / 32 | LoRA 0.0001, 헤드 0.0015 |

## 수동 실험에서 정책 평가하기

1. 상단에서 언어를 고른 뒤 **수동 실험 → 정책 평가**를 엽니다. [한국어 바로가기](http://127.0.0.1:8770/lab?lang=ko#manual-evaluate)와 [영어 바로가기](http://127.0.0.1:8770/lab?lang=en#manual-evaluate)를 이용해도 됩니다.
2. 정책 모델과 체크포인트를 선택합니다. ACT, Diffusion Policy, π0.5, GR00T N1.7 중 학습을 마치고 해시가 확인된 기준 모델이나 수동 학습 모델을 사용할 수 있습니다.
3. 평가할 작업과 작업별 시행 수(1~100회)를 정하고 **Easy 또는 Hard 한 가지**를 선택합니다. 5개 작업을 100회씩 선택하면 한 번에 500회를 실행합니다. 두 모드를 비교하려면 같은 모델·작업·횟수로 각각 실행하세요.
4. Hard에서는 에피소드마다 바꿀 환경을 선택합니다. **Hard 기본값 복원**을 누르면 여섯 항목이 모두 켜집니다. 화면의 총 시행 수를 확인하고 **정책 평가 시작**을 누릅니다.
5. 종료 후 검증 상태, 성공·실패 수, 과제 완수율(SR), 진행도 점수(PS), 성공 시 평균 완료 시간을 확인합니다. 실패도 분모에 포함합니다. 평가 기록에서 선택한 환경과 시드별 실제 배치, 판정 사유, 녹화 영상을 확인할 수 있습니다. 검사 작업은 검사 카메라 영상도 제공합니다.

| 모드 | 에피소드별 환경 변화 | 지시문 |
|---|---|---|
| Easy (기본 선택) | 물체와 목표·기준 위치만 변경 | 학습에 사용한 기본 문구 |
| Hard | 물체 배치, 목표·기준 배치, 조명, 상판 높이, 배경 질감, 방해물을 각각 선택 | 학습에 없던 문구 |

Hard에서 조명은 화이트밸런스·광량·입사 및 반사각을 함께 바꿉니다. 상판 높이는 기준 200 mm에서 최대 ±30 mm 변하고, 방해물은 1~3개 배치합니다. 방해물을 끄면 0개입니다. 물체나 목표를 고정하면 해당 작업의 첫 평가 시드 위치를 사용합니다. 한쪽만 고정하면 로봇이 접근할 수 있는 범위에서 다른 쪽을 다시 배치하므로 같은 시드의 기본 환경과 좌표가 달라질 수 있습니다. 여섯 항목을 모두 끄면 작업별 물리 장면은 고정되고 Hard 지시문은 계속 바뀝니다. 이 경우 반복 시행을 서로 다른 물리 배치로 해석하지 마세요.

평가에는 학습과 분리된 작업별 시드를 앞에서부터 사용합니다. Easy와 기본 Hard는 같은 시드의 기준 관측이 있을 때 해당 입력을 재사용합니다. Hard의 기본 선택을 변경하면 설정에 맞춰 초기 카메라 관측을 새로 렌더링합니다. Diffusion Policy는 추론 배치 크기에 따라 난수 순서가 달라질 수 있습니다. ACT와 Diffusion Policy는 작업 번호를, 두 VLA는 지시문을 사용합니다. 수동 평가 기록은 기준 보고서와 분리합니다. 기존에 두 조건을 함께 실행한 기록은 같은 시드의 Easy·Hard 영상을 계속 비교할 수 있습니다.

평가 API는 `/api/lab/eval/inspection5_ko`와 `/api/lab/eval/inspection5_en`입니다. GET으로 현황을 확인합니다. POST에 `mode`를 `easy` 또는 `hard`로 지정하고, 환경 설정은 Hard에만 전달합니다. 새 요청에서 모드를 생략하면 Easy만 실행합니다. 예를 들어 다음 요청은 목표 위치를 고정하고 검사 대상 회전을 두 번 평가합니다.

```json
{
  "model": "act", "source": "baseline", "tasks": ["rotate"], "per_task": 2,
  "mode": "hard",
  "environment": {
    "object": true, "target": false, "lighting": true,
    "height": true, "texture": true, "clutter": true
  }
}
```

## 한영 기준 실험 실행

기준 실험은 언어별로 작업당 학습 50개와 검증 5개, 총 275개 시범을 사용합니다. 평가에는 학습과 겹치지 않는 작업별 100개 시드를 씁니다. 각 언어에서 네 모델이 Easy 500회와 Hard 500회씩 수행합니다. ACT와 Diffusion은 작업 번호를, 두 VLA는 언어별 지시문을 입력받습니다. 첫 관측으로 20 Hz 명령 144개를 계획합니다.

아래 명령은 실험을 이어서 실행하거나 보고서를 발행할 때 사용합니다. 단계에 따라 상태, 로그, 원장과 보고서를 기록합니다. 특히 `report`, `all`, `compare`는 기존 PDF·Markdown·CSV·ZIP과 보고서 메타데이터를 같은 이름으로 다시 발행할 수 있습니다. 기존 결과 확인에는 `verify_saved`를 사용합니다.

```bash
# 호스트에서 한국어 한 조건만 실행하는 예시
TELEPIX_LANG=ko bash tools/lab.sh -m inspection5 evaluate --variant hard
# 호스트에서 각 단계를 영어와 한국어 순으로 실행하고 보고서를 발행합니다.
docker compose -f compose.gpu.yaml exec -T lab bash tools/run_inspection_pair.sh collect train evaluate report
docker compose -f compose.gpu.yaml exec -T lab bash tools/publish_inspection_pair.sh
```

기준 실험의 `collect`, `train`, `evaluate`, `verify`, `report`, `compare`는 웹에서도 실행할 수 있습니다. 두 언어의 보고서가 준비되면 **한영 비교 보고서 및 검사 분석**을 선택합니다. 시드 대조표와 정지 판정 분석을 별도 발행합니다.

## 기준 실험 결과

아래 표는 한영 기준 실험에서 측정한 결과입니다. 원본이 연결된 실험실에서는 **기준 실험**에서 언어별 보고서와 한영 비교 PDF, 대응 시드 및 검사 명령 CSV를 열 수 있습니다. 공개 Clean 자료에는 과거 정책평가 보고서와 평가 영상이 포함되지 않습니다.

| 정책 | 영어 Easy | 한국어 Easy | 영어 Hard | 한국어 Hard |
|---|---:|---:|---:|---:|
| ACT | 95.8 | 95.8 | 64.8 | 64.8 |
| Diffusion Policy | 95.6 | 95.6 | 63.0 | 63.0 |
| π0.5 | 95.2 | 95.2 | 29.0 | 17.6 |
| GR00T N1.7 | 95.4 | 95.2 | 33.0 | 25.6 |

표는 칸마다 500회의 SR(%)입니다. 총 8,000회 중 성공 5,623회와 실패 2,377회를 모두 반영했습니다. 가장 어려웠던 조건은 Hard 회전 검사로 226/800회 성공했습니다. 상판 높이와 파지·회전 명령을 구분한 분석은 통합 보고서 8~10쪽에 있습니다. 3,200건의 검사 중 정지 판단에 자세 차분을 사용하면 274건의 판정이 달라졌습니다. 본평가에는 원래 각속도 기준을 적용했습니다.

양 언어에서 물리 배치는 같지만 Hard 최초 영상 500장 중 150장은 서로 달랐습니다. 지시문을 번역한 효과와 별도 수집·학습으로 생긴 변동을 구분하려면 동일 모델과 입력 영상을 고정한 추가 실험이 필요합니다. 화면에서 **언어 선택 → 기준 실험 → 실험 실행**으로 들어가면 언어별 상세 보고서, 시행별 수치, 영상 묶음을 받을 수 있습니다.

## 폴더와 저장 위치

| 경로 | 용도 |
|---|---|
| `tools/lab.sh`, `lab_core/server.py` | Docker 실행기와 웹 서버 |
| `lab_core/`, `lab_eval/`, `static/` | 에이전틱 수집·환경 선택, 수동 평가·재생, 웹 화면 |
| `inspection5/` | 현행 작업 정의, 시뮬레이션, 모델, 원장 검증과 보고서 |
| `src/`, `bench_gr/` | 공용 로봇·카메라·렌더링·모델 코드 및 GR00T 어댑터 |
| `assets/`, `runs/isaac_probe/assets/` | 로봇과 장면 자산 및 공용 USD |
| `runs/isaac_20261219_inspection5_{en,ko}/` | 각 언어의 기준 실험 |
| `clean/data/`, `clean/video/demo/`, `clean/models/` | 기준 실험 안의 시범·영상·모델 |
| `easy/`, `hard/` | 조건별 `eval/`에 판정과 궤적, `video/`에 영상, `video/inspection/`에 추가 검사 영상 |
| `runs/isaac_20261219_inspection5_{en,ko}_manual/job_*/` | 수동 수집·학습, 요청과 시드 계획 |
| `runs/isaac_20261219_inspection5_{en,ko}_manual_eval/job_*/` | 수동 평가별 체크포인트 사본·영상·결과 |
| `reports/`, `history/` | 새로 발행한 보고서와 선택적으로 복원한 선행 증빙 |
| `tools/`, `tests/`, `docs/` | 일괄 실행, 테스트, Docker 안내 |

`src/hard5`, `src/ko5`, `src/dynamic5`는 현행 실험이 불러오는 공용 코드의 기존 모듈명입니다. 이전 실험실을 실행하는 화면과 진입점은 제거했습니다. 실험의 `source/`, `audit.json`과 `report_summary.json`은 검증에 필요합니다. 이전 연구 문서 8개는 보관 시점의 해시로 대조하며 복원 시 8개를 모두 확인합니다. 기존 해시 목록은 변경하지 않으며 새 작업은 실행한 소스의 사본과 해시를 저장합니다.

## 테스트 및 복원 안내

```bash
bash tools/lab.sh -m unittest discover -s tests -t .
# API 키 없이 수집 화면과 인증 정보 전달 방식을 모의 검사합니다.
docker compose -f compose.gpu.yaml exec -T lab ../.runtime/isaaclab3/native/node/bin/node tests/lab_agent_auth.mjs
# 다음 검사는 한영 기준 영상과 원장을 보유한 장비에서 실행합니다. 보고서까지 복원했다면 끝에 final을 붙입니다.
docker compose -f compose.gpu.yaml exec -T lab ../.runtime/isaaclab3/native/node/bin/node tests/lab_inspection.mjs http://127.0.0.1:8770
```

공개용 ZIP은 소스와 테스트, 실행 문서만 포함합니다. 원본 데이터, 가상환경, 모델 가중치, 보고서는 별도로 보관합니다. 공개 전에는 파일 목록과 각 자료의 배포 권한을 확인하세요.

## 모델 사용 조건

- **Built on NVIDIA Cosmos**. GR00T N1.7 학습 결과에 대한 [NVIDIA Open Model License](release/clean-v1/NVIDIA-LICENSE.txt)와 [배포 고지](release/clean-v1/NOTICE)를 확인하세요.
- π0.5는 [lerobot/pi05_base](https://huggingface.co/lerobot/pi05_base)에 맞춰 학습한 파라미터를 제공합니다. Gemma 관련 구성 요소를 사용하거나 재배포할 때는 [Gemma 이용 조건](release/clean-v1/Gemma-Terms.txt) 3.2절과 [사용 제한](https://gemma.ai/resources/prohibited-use/)이 적용됩니다.
- 두 VLA 체크포인트는 이 프로젝트가 추가 학습한 LoRA 파라미터와 출력 헤드 등을 담고 있습니다. 추론에는 해당 기반 모델과 토크나이저도 필요합니다.
