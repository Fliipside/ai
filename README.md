# Flipside ai

플립사이드 AI 추론 서비스입니다. backend가 `AI_SERVICE_URL`로 호출하며, 음성 인식·화자 분리 등 모델 호출과 결과 조합을 담당합니다. 인증과 데이터 저장은 backend가 담당하고, 이 서비스는 저장소를 갖지 않습니다.

## 코드 경계

```text
app/
├── main.py              # 앱 생성, 공통 오류 처리, 상태 확인
├── api/v1/              # 기능별 HTTP 라우터
├── schemas/             # 요청·응답과 기능 간 데이터 계약
├── features/            # 기능별 처리 흐름 (기능 하나당 폴더 하나)
│   ├── voice/
│   │   ├── pipeline.py      # STT + 화자 분리 + "나" 식별 + 합치기
│   │   ├── merge.py         # STT 문장과 화자 구간을 시간 기준으로 합치기
│   │   └── speaker_id.py    # 사용자 목소리와 비교해 나/고객 라벨링
│   └── memory/
│       ├── chunking.py      # 대화록을 검색 단위(청크)로 묶기
│       ├── service.py       # 청크·임베딩, 질문 임베딩, 재정렬
│       ├── extraction.py    # LLM으로 핵심 정보·사람 추출, 기억에 반영
│       ├── answering.py     # 저장된 기억으로 질문에 답하기
│       ├── prompt_files.py  # 지시문 파일의 $자리를 코드에서 채우기
│       └── relations.py     # 남은 약속 조회, 관계도
├── providers/           # 교체할 수 있는 모델·외부 API (base.py = 인터페이스)
│   ├── stt/                 # groq.py
│   ├── diarization/         # pyannote.py, sherpa_onnx.py
│   ├── speaker_embedding/   # pyannote.py, sherpa_onnx.py
│   ├── text_embedding/      # sentence_transformers.py (bge-m3 등)
│   ├── rerank/              # cross_encoder.py (bge-reranker-v2-m3)
│   └── llm/                 # gateway.py (OpenAI 호환 LLM: 기본 대회 게이트웨이의 gpt-6-luna, OpenAI 직접 연결도 가능)
├── core/                # 환경 설정과 공통 오류
└── utils/               # 오디오 변환 등 공통 도구
scripts/                 # 벤치마크·평가 스크립트
fixtures/
└── sales/               # 가상 영업 대화 시나리오와 정답셋 (검색·추출 평가용)
tests/
```

요청은 `api/v1/` → `features/<기능>/` → `providers/<종류>/` 순서로 흐릅니다. 새 AI 기능은 `features/`, `api/v1/`, `schemas/`에 기능 이름으로 추가하고, 같은 역할의 엔진이 여러 개면 `providers/<종류>/`에 구현체를 나란히 둡니다.

## 음성 분석 구성

```text
녹음 파일 (최대 60분)
  ① Groq Whisper API (large-v3) ──▶ 문장 + 시작/끝 시간
  ② 화자 분리 (pyannote 또는 sherpa-onnx, CPU)
         + 사용자 목소리 비교 ──▶ 화자 구간 (me / A / B …)
                    ↓ 시간 기준으로 합치기
               화자별 대화록
```

분석 결과는 사람별로 나눕니다. 사용자 목소리와 가장 비슷한 화자(유사도가 `VOICE_MATCH_THRESHOLD` 이상)는 `me`, 나머지는 대화록에서 처음 말한 순서대로 `A`, `B`, `C`…(26명 넘으면 `AA`, `AB`…)입니다. 목소리 정보가 없거나 기준을 넘는 화자가 없으면 `me` 없이 모두 `A`, `B`…이고 역할은 `unknown`입니다. 역할(`role`)은 `me` / `customer` / `unknown`이고, `speakers`에 사람별 역할과 발화 시간(초)이 들어갑니다. 화자 수는 정하지 않고 엔진이 추정합니다.

`speakers[].voiceprint`는 그 화자의 이번 녹음 목소리 임베딩(`{engine, vector}`, 등록 목소리와 같은 형식)입니다. 등록 목소리가 없어도 항상 들어가고, 목소리 구간을 임베딩할 수 없던 화자는 `null`입니다. 다른 대화의 같은 고객을 목소리로 찾을 때 씁니다. 목소리 임베딩은 생체정보이므로 저장하려면 동의와 삭제 절차가 필요합니다.

pyannote는 겹쳐 말하기와 무음을 제외한 화자별 음성에서 목소리 값을 만듭니다. 최소 3초의 음성이 있어야 하며, 떨어진 구간의 값이 서로 불안정하면 `voiceprint`를 주지 않습니다. 목소리 값 생성에는 최대 30초만 사용합니다. 이전 형식처럼 안전 구간을 제공하지 않는 엔진은 같은 모델의 기존 임베딩을 재사용하거나 최장 구간 최대 60초로 만듭니다.

처리 규칙:

- 두 채널이 독립적인 발화인지 먼저 검사합니다. 독립 채널로 판단되면 채널마다 받아쓰고 목소리를 비교합니다. 일반 스테레오·모노는 STT 후 화자 분리를 합니다. 이 경로에서는 Groq 한도(429)에 걸리면 화자 분리 전에 실패하고 `Retry-After`를 전달합니다. 한 사람으로 합쳐진 결과에서 서로 다른 안정적인 목소리 묶음이 확인될 때만 최소 화자 수를 보강해 한 번 다시 분리합니다.
- 분석은 한 번에 하나만 합니다. 분석 중에 다시 요청하면 503 `VOICE_BUSY`와 `Retry-After`(`VOICE_BUSY_RETRY_SECONDS`, 기본 60초)를 돌려줍니다. 목소리 등록은 별도 lock을 써서 분석 중에도 바로 처리됩니다.
- 녹음은 `VOICE_MAX_AUDIO_SECONDS`(기본 3600초)까지 받습니다. 넘으면 모델을 돌리기 전에 400 `AUDIO_TOO_LONG`입니다. 분석과 목소리 등록 모두 같은 상한을 씁니다. 등록 음성은 `VOICE_ENROLL_MIN_SECONDS`(기본 5초) 이상이어야 합니다.
- 서버 시작 시 모델을 미리 불러오려면 `VOICE_PRELOAD_MODELS=true`로 둡니다(운영 권장).

화자 분리 엔진은 `DIARIZATION_ENGINE`(`pyannote` | `sherpa_onnx`)으로 고릅니다. 사용자 목소리 임베딩은 같은 엔진·같은 모델로 만든 것끼리만 비교할 수 있어, 등록 결과의 `engine`에 모델 정보도 들어갑니다. 값이 다르면 분석이 `VOICEPRINT_ENGINE_MISMATCH`로 거절되므로 다시 등록해야 합니다.

- pyannote: 기본 모델(community-1)은 `pyannote`, `PYANNOTE_MODEL`을 바꾸면 `pyannote:<모델>`
- sherpa-onnx: `sherpa_onnx:<모델 파일명>:<파일 해시 앞 8자리>` (예: `sherpa_onnx:wespeaker_en_voxceleb_resnet34_LM:1a2b3c4d`). 폴더만 다른 같은 이름의 파일도 구분합니다.

sherpa-onnx 모델은 [k2-fsa/sherpa-onnx releases](https://github.com/k2-fsa/sherpa-onnx/releases)에서 받아 `SHERPA_SEGMENTATION_MODEL`(`speaker-segmentation-models`의 `sherpa-onnx-pyannote-segmentation-3-0/model.onnx`)과 `SHERPA_EMBEDDING_MODEL`(`speaker-recongition-models`의 `.onnx`)에 경로를 적습니다. 화자 수를 모를 때는 `SHERPA_CLUSTER_THRESHOLD`로 화자를 묶습니다.

### 엔진 비교

```bash
python scripts/voice_benchmark.py data/voice/*.m4a \
    --engines pyannote sherpa_onnx \
    --sherpa-embedding <임베딩 모델.onnx> ... \
    --num-speakers auto 2 --enroll <내 목소리.wav> --out result.json
```

정답 라벨 없이 속도(실시간 대비 배율), 찾은 화자 수, 엔진 간 구간 일치율, 등록 목소리와의 유사도를 출력합니다. 유사도는 가장 긴 구간을 다시 임베딩한 값(`sim`)과 화자 분리 임베딩을 그대로 쓴 값(`reused`, pyannote만)을 같이 보여 줍니다.

### 저장된 고객 목소리와 다시 비교하는 시험

backend 없이 실제 목소리를 시험하려면 `scripts/voice_matching_eval.py`를 씁니다. `/voice/analyze`와 같은 화자 분리·목소리 추출 경로(#24)를 실행하고, 저장된 사람을 흉내 낸 기억에 새 `/extract` 사람 연결 코드를 적용합니다. 받아쓰기·LLM·운영 서버 호출은 하지 않습니다. 첫 녹음은 저장된 기준 목소리, 다른 녹음은 비교 대상으로 쓰며 같은 음성 파일을 양쪽에 재사용하지 않습니다.

시험 파일 목록 예시(`data/voice_matching/my/manifest.json`, 음성 파일 경로는 목록 파일 기준):

```json
{
  "references": [
    {"person": "p01", "file": "first-recording.m4a"}
  ],
  "queries": [
    {"id": "same-person", "person": "p01", "file": "another-recording.m4a"},
    {"id": "new-person", "person": "p02", "file": "someone-else.m4a"}
  ]
}
```

각 파일은 해당 사람 혼자 말한 녹음입니다. `person`은 시험 정답 표시이며 사람 비교 코드에 이름이나 정답으로 전달하지 않습니다. 여러 사람이 말한 파일은 `person` 대신 `segments: [{"person": "p01", "start": 0, "end": 10}, ...]`로 정답 구간을 적습니다. 이는 시험 채점용이고 실제 서비스에는 입력하지 않습니다.

```bash
python scripts/voice_matching_eval.py data/voice_matching/my/manifest.json --step 0.5 --out data/voice_matching/my/result.json
```

공개 실제 음성 [LibriSpeech test-clean](https://www.openslr.org/12)에서 10명의 서로 다른 발췌문으로 기준 8명·신규 2명 시험 자료도 준비했습니다. `scripts/prepare_voice_matching_data.py`가 자료를 만들고 `data/voice_matching/public/manifest.json`으로 반복 실행할 수 있습니다. 화자별 혼자 말한 녹음 10개와 여러 화자를 이어 붙인 회의 3개입니다. 같은 사람의 기준·개별 시험·회의용 발췌문은 각각 다릅니다. 영어 낭독이며 녹음 날짜는 미상입니다. 한국어 영업 대화·서로 다른 날·잡음·겹쳐 말하기의 정확도를 보장하지 않습니다.

2026-12-09 실제 실행 결과(기준 목소리 8명, 비교 시 사람 등장 20건, 유사도 0.5·후보 차이 0.1 고정):

| 화자 분리 간격 | 혼자 말한 녹음 | 이어 붙인 여러 사람 녹음 | 합계 |
| ---- | ---- | ---- | ---- |
| 0.5 (현재 기본값) | 10/10 | 3/10 | 13/20 |
| 0.25 | 10/10 | 8/10 | 18/20 |
| 0.1 | 10/10 | 8/10 | 18/20 |

기준 8명을 다른 발췌문에서 다시 찾고 기준에 없는 2명을 새 사람으로 두는 동작은 확인했습니다. 여러 사람이 말할 때의 실패는 화자 분리가 서로 다른 사람을 한 화자로 묶은 경우였습니다. 0.25·0.1에서도 남은 한 혼합 화자가 기존 고객으로 연결되어, 신규 사람의 발언까지 기존 고객에게 붙을 위험이 있습니다. 이번 표본만으로 운영 정확도를 판단하거나 설정을 자동 변경하지 않습니다. 결과 상세는 로컬 `data/voice_matching/public/results-step05.json`, `results-step025.json`, `results-step01.json`에 있습니다. 결과 파일에는 비교 점수와 채점만 적고 목소리 벡터는 별도 로컬 캐시에 둡니다.

#### 한국어 실제 통화 15개 시험 (2026-12-09)

사용자가 받은 AI Hub [감정이 태깅된 자유대화(성인)](https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=71631&currMenu=115&topMenu=100) 샘플에서 실내 13개·실외 2개를 시험했습니다. 처음 고른 45개 안에서 15개로 줄였고, 파일 선택은 예측 결과를 보기 전에 고정했습니다. 원본은 약 148분이며, 별도 기준 목소리를 만드는 앞부분과 비교 구간이 겹치지 않도록 제외한 실제 분석 구간은 약 132분입니다. 정답의 발화자 고유 ID 기준 16명이 녹음마다 반복 등장해 채점 대상은 30건입니다. 다른 날 녹음인지는 확인하지 않았습니다.

**개선 전 기준 결과**입니다. 당시 서비스와 같은 화자 분리·보이스프린트 추출 경로로, 두 채널을 모노로 합쳐 `step=0.25`에서 분석했습니다. 비교 기준은 유사도 0.5·후보 차이 0.1로 고정했습니다. JSON에 적힌 샘플링 주파수보다 실제 WAV 헤더를 따랐습니다. 실제 파일 끝을 넘어간 정답 발화 10개는 제외했고 끝에 걸친 발화는 실제 길이로 잘라 채점했습니다. 원본 음성과 정답 파일은 수정하지 않았습니다.

두 조건을 구분해 검사했습니다.

| 조건 | 결과 |
| ---- | ---- |
| 깨끗한 기준 목소리 11명을 먼저 저장해 둔 비교 | 30건 중 14건 정확, 16건은 분리 실패·혼합. 다른 파일의 동일 ID 재인식은 9건 중 6건 |
| 첫 녹음 분석 결과부터 그대로 저장하고 다음 녹음에 다시 보내는 실제 저장 흐름 | 첫 등장 16건 중 7건, 재등장 14건 중 4건 정확 |

첫 조건의 기준 음성만 정답 채널의 겹치지 않는 발화에서 확보했고, 비교 녹음에는 정답 화자·채널 정보를 주지 않았습니다. 두 번째 조건은 기억을 비운 채 시작해 실제 `/extract`가 돌려준 사람과 목소리를 그대로 저장·재전송했습니다. 정답 ID는 결정 후 채점에만 사용합니다. 정보 추출 LLM 대신 고정된 시험 응답을 주어 목소리 연결만 검사했습니다.

실제 저장 흐름의 실패는 분리 실패·혼합 16건, 이미 여러 사람이 섞여 있는 기존 기록으로 연결 2건, 기존 사람을 새 사람으로 생성 1건입니다. 최초 저장부터 혼합된 목소리 프로필이 8개였습니다. **이 표본에서는 `0.25`만으로 안전하게 사람을 이어 주기에 부족했습니다.** 생성된 사람 기록은 16개로 실제 화자 ID 수와 같았지만, 기록의 내용이 올바르다는 뜻은 아닙니다.

깨끗한 기준이 주어진 조건에서도, 등록된 사람의 정답 발화 시간 중 올바른 연결은 77.73%, 다른 사람 기록에 붙은 시간은 14.02%였습니다. 미등록 사람 발화가 기존 사람에게 붙은 시간은 13.99%였습니다. 겹쳐 말한 정답 발화는 사람별로 각각 세므로 일반적인 녹음 시간 비율과 다릅니다. 사람 수를 맞추는 지표와 발언별 귀속 오류를 구분해야 합니다. 한국어 회의 전체·내용 추출·관계도의 종합 정확도를 이 결과로 단정하지 않습니다.

벡터 비교 자체는 저장된 11명과 현재 화자 2명을 100회 비교한 중앙값이 약 0.7ms였습니다. 오래 걸리는 부분은 화자 분리·목소리 추출입니다. `0.25`는 이번 로컬 시험에 사용한 값이며 화자 분리 코드의 기본값은 `0.5`입니다.

로컬 결과·재현 도구:

- `data/voice_matching/aihub_15/selection.json`: 선택한 15개 원본 파일과 비교 범위
- `data/voice_matching/aihub_15/summary-step025.json`: 깨끗한 기준 목소리를 가진 조건의 집계
- `data/voice_matching/aihub_15/replay-step025.json`: 실제 저장·재전송 순서의 결과
- `data/voice_matching/aihub_15/input-quality-check.json`: WAV 헤더와 정답 시간 점검
- `scripts/prepare_aihub_voice_eval.py`: 파일 선택·정답 시간 변환·기준 음성 준비
- `scripts/summarize_voice_matching.py`, `scripts/replay_voice_memory_eval.py`: 두 조건의 결과 집계

개선 전 보고서는 당시 유사도 0.5의 결과로 보존했습니다. 현재 코드는 0.75를 쓰므로 같은 캐시를 다시 채점하면 당시 결과와 달라질 수 있습니다.

#### 같은 15개로 개선 후 재검증

원본 채널을 보존하고, 음성 활동·채널 간 상관·음량 누설·목소리 일관성을 확인해 독립 채널인 경우만 채널별로 처리했습니다. 이 15개는 모두 해당 경로로 처리됐습니다. 정답 이름·화자 수·채널 소유자는 알고리즘에 전달하지 않았습니다. 채널 소유자 정답은 결정이 끝난 후 채점에만 사용했습니다. 두 채널이라는 이유만으로 두 사람이라고 고정하지 않으며, 일반 스테레오·모노는 기존 화자 분리를 사용합니다.

목소리는 최소 3초의 깨끗한 발화가 있을 때만 저장합니다. 떨어진 구간에서 최대 6개의 짧은 표본을 비교하고, 안정적인 표본으로 목소리 값을 만듭니다. 저장된 사람과의 연결 기준은 유사도 0.75 이상·후보 차이 0.1 이상으로 올렸습니다. 이 값은 이번 개발 표본에서 확인한 기준이며 모든 환경에서 검증된 수치는 아닙니다.

| 빈 기억에서 저장·재전송하는 조건 | 개선 전 | 개선 후 |
| ---- | ---- | ---- |
| 첫 등장 사람을 올바르게 분리 | 7/16 | 16/16 |
| 재등장한 사람을 기존 기록에 연결 | 4/14 | 11/14 |
| 처음부터 섞인 목소리 프로필 | 8개 | 0개 |

개선 후 다른 사람끼리 잘못 합쳐진 기록은 0개였습니다. 남은 재등장 3건은 새 사람으로 남아 총 19개 기록이 생겼습니다. 2건은 전체 길이 6.144초 녹음에서 쓸 만한 목소리가 부족했고, 1건은 앞선 통화에서 기준 목소리를 확보하지 못한 경우입니다. 짧은 음성으로 억지로 연결하지 않았습니다. 깨끗한 기준 11명을 미리 주는 별도 조건에서는 기존 사람 17/20건·새 사람 10/10건을 맞췄습니다.

이번 결과는 같은 자료로 수정하고 다시 검사한 개발 결과입니다. 독립 채널이 없는 회의 전체의 개선을 뜻하지 않습니다. 실패했던 파일 하나를 모노로 합친 추가 검사에서는 여전히 1명으로 나눴고, 불안정한 목소리 값은 반환하지 않았습니다. 실제 서로 다른 날 녹음·처음 보는 회의로 추가 검증해야 합니다.

이 시험은 실제 음성 모델과 사람 연결 코드를 실행했지만 STT·정보 추출 LLM은 호출하지 않았습니다. 독립 채널 경로의 STT는 채널마다 호출하므로 처리량·비용이 늘 수 있습니다. 발화 시간 지표는 겹친 구간을 중복 계산하지 않도록 고쳤으며 음성 활동의 귀속 지표입니다. 받아쓰기 문장·추출 정보·관계도 정확도나 API 전체 처리 시간의 측정값은 아닙니다.

개선 후 보고서는 `data/voice_matching/aihub_15_improved/`에 있습니다. 음성·목소리 벡터·상세 채점은 로컬에만 보관합니다.

```bash
python scripts/voice_matching_eval.py data/voice_matching/aihub_15_improved/manifest.json --improved --step 0.25 --gallery data/voice_matching/aihub_15_improved/gallery.json --cache-dir data/voice_matching/aihub_15_improved/voice-cache --cached-only --out data/voice_matching/aihub_15_improved/results-step025-final.json
python scripts/replay_voice_memory_eval.py data/voice_matching/aihub_15_improved/manifest.json data/voice_matching/aihub_15_improved/voice-cache --improved --out data/voice_matching/aihub_15_improved/replay-step025.json
```


#### 서버 별도 프로세스에서 실제 음성 통합 시험 (2026-12-09)

운영 서버 컨테이너의 별도 임시 폴더·별도 Python 프로세스에서 현재 미커밋 코드를 실행했습니다. 운영 HTTP 서비스와 분리된 내부 포트를 사용했고, 추가 `webrtcvad-wheels`도 임시 폴더에만 설치했습니다. `gpt-6-luna/low`, 화자 분리 간격 0.25를 시험 설정으로 사용했습니다.

위에서 선택한 15개 안에서, 처리량을 줄이기 위해 같은 두 사람이 나오는 짧은 녹음 두 개와 다른 두 사람이 나오는 녹음 한 개를 골랐습니다. 파일은 `call-ec9d51fd932c`, `call-f91e1e073378`, `call-c434fb256a42`이며 총 약 5분 58초입니다. 새 무작위·미사용 표본 정확도 시험은 아닙니다.

실제 HTTP로 `음성 업로드 → STT·화자별 지문 → 정보 추출 → JSON 저장·다시 읽기 → 다음 요청에 기억 전달 → 관계도·타임라인 조회`를 실행했습니다. 시험 API에는 정답 텍스트·화자 ID를 보내지 않았습니다. 채널 소유자와 같은 원본에서 미리 만든 지문은 응답 라벨을 채점할 때만 사용했습니다.

| 실제 녹음 | 결과 | 음성 분석 + 정보 추출 시간 |
| ---- | ---- | ---- |
| 첫 녹음, 약 1분 16초 | 새 사람 2명 분리 | 9.39초 |
| 같은 두 사람의 다른 녹음, 약 2분 21초 | 기존 사람 2명 모두 같은 id로 연결 | 12.38초 |
| 다른 두 사람의 녹음, 약 2분 21초 | 기존 사람과 합치지 않고 새 사람 2명 생성 | 13.51초 |

재등장자의 저장 지문과의 유사도는 0.9387·0.8215, 각자의 다른 후보는 0.3431·0.4542였습니다. API 요청 12건은 모두 200이었고, 관계도의 끊긴 연결선은 없었으며 타임라인 대화 수가 저장에 따라 1→2→3으로 유지됐습니다. STT 발화는 15·35·29개였습니다. 이 시간은 모델 시작 시간을 제외한 해당 요청의 측정값이며 일반 회의 처리 시간·받아쓰기 정확도를 보장하지 않습니다.

실제 자유대화 세 건에서 영업 핵심 정보는 0개가 추출됐습니다. 따라서 승인 관계·이름 보완까지 실제 음성으로 검증했다고 해석하면 안 됩니다. 별도의 **가상 영업 텍스트와 인공 지문** 네 건을 같은 서버 API에 보내 이름 미상 → 동일 사람 재등장 → 이름·직급 보완 → 언급된 승인 담당자 연결을 확인했습니다. 과거 발언에 보완된 이름이 표시되고, 승인 담당자가 참석자로 잘못 들어가지 않는 검사도 통과했습니다.

실제 backend DB·작업 큐·앱 화면은 이번 시험에 연결하지 않았습니다. 저장은 JSON 파일로 재현했으므로 실제 backend 연동 검증은 남아 있습니다. 서버 시험 종료 후 시험 프로세스·임시 패키지·업로드 녹음을 제거했고 운영 `/health` 200과 기존 API 형식 유지를 확인했습니다. 커밋·push·운영 배포는 하지 않았습니다.

- 실행 도구: `scripts/voice_server_flow_eval.py` (`--base`, `--plan`, `--out`)
- 로컬 실제 음성 결과: `data/server_voice_flow_20261209/artifacts/results/report.json`
- 로컬 가상 영업 대조 시험: `data/server_voice_flow_20261209/artifacts/control-results/report.json`
- 상세 결과에는 목소리 지문과 대화록이 들어 있으므로 기존 원본과 같이 Git에서 제외합니다.


#### 관계기억·관계도 품질 재검사 (2026-12-09)

목소리 연결 기준 0.75·후보 차이 0.1은 유지했습니다. 기존 가상 영업 자료 S201 이상에서 10개를 무작위로 골라 출력 전에 목록을 고정했습니다. 고객사 10곳·대화 40건·정답 정보 286개이며, 예전에 일부 사용한 자료도 있어 미사용 검증 자료로 부르지 않습니다. 같은 자료를 현재 코드·`gpt-6-luna/low`로 두 조건에서 처리했습니다.

- `text_only`: 텍스트만 입력. 현재 코드의 명시된 이름 기반 연결.
- `perfect_identity`: 정답 화자 ID로 만든 서로 직교하는 시험용 지문을 입력. 목소리가 완벽하게 구분됐다는 전제에서 사람 기록·관계기억이 쌓이는지를 분리해 검사합니다. 실제 음성 모델이나 목소리 비교 정확도의 측정값이 아닙니다. 정답 이름·직급·역할·정보는 LLM에 보내지 않습니다.

| 정답 목록 기준 항목 | 텍스트만 | 정확한 화자 연결 전제 |
| ---- | ---- | ---- |
| 반복 등장한 사람을 하나의 기록으로 유지 | 1/21 | 21/21 |
| 다른 사람끼리 합쳐진 기록 | 1개 | 0개 |
| 같은 정보 종류·근거 발화로 매칭된 정답 | 250/286 (87.41%) | 245/286 (85.66%) |
| 매칭된 정보의 발화자 일치 | 225/250 (90.00%) | 226/245 (92.24%) |
| 매칭된 약속의 완료 상태 일치 | 96/99 (96.97%) | 94/98 (95.92%) |
| 매칭된 약속 중 날짜가 있는 정답의 기한 일치 | 79/92 (85.87%) | 79/91 (86.81%) |
| 변경된 정보의 이전 정보 연결 | 31/54 (57.41%) | 34/54 (62.96%) |
| 남은 약속 목록 전체가 일치한 질문 | 8/15 | 6/15 |

두 조건 모두 관계도의 중복 노드·끊긴 선·잘못된 근거 ID·대화 타임라인 누락은 없었습니다. 이는 관계도 구조 검사이며 관계 의미의 정확도 100%를 뜻하지 않습니다. 역할 정답도 실제 발화와 충돌하는 사례가 있어 자동 역할 점수를 그대로 의미 오류로 해석하지 않습니다. 예를 들어 구매팀이라고 소개한 화자에 대한 `procurement` 응답을 정답 목록은 `influencer`와 다르다고 셉니다.

사람 연결이 좋아져도 핵심 정보 추출이 자동으로 좋아지지는 않았습니다. 보상 매입 60만 원과 첫 석 달 렌탈료 차감 같은 명시 정보가 누락됐고, 이번 달 안에를 실제 말일과 다른 날짜로 처리한 사례도 있습니다. 변경 연결과 남은 약속 목록은 추가 개선이 필요합니다.

정보 점수는 종류·근거 발화의 매칭이며 독립적인 의미 채점이 아닙니다. 정확한 화자 연결 조건에서 매칭된 정보 20개를 고정 난수로 추출해 원문과 직접 대조한 결과, 내용은 원문에서 확인할 수 있었습니다. 다만 상대 날짜 표현이 남거나 대명사의 앞 발화가 근거 목록에서 빠진 사례가 있었습니다. 이 표본 확인을 전체 의미 정확도 100%로 확대하지 않습니다.

최초 실행에서는 화자 연결 조건의 S225-I4 한 건이 JSON 형식 오류로 두 번의 시도 후 실패했습니다. 같은 입력 재실행은 1회 호출로 성공했습니다. 원래 실패 응답 원문을 확보하지 못해 원인을 확정하거나 파서 수정으로 해결됐다고 판단하지 않았습니다. 최초 실패 결과를 보존하고, 새 성공 응답을 정확한 요청 키로 캐시한 뒤 전체를 다시 재생해 최종 표를 만들었습니다.

- 실행·재현: `scripts/memory_accuracy_eval.py --out data/memory/relationship-review-20261209 --count 10 --workers 3`
- 선택·최종 결과: 위 폴더의 `selection.json`, `summary.json`
- 최초 실행 기록: `initial-run-summary.json`, `initial-S225-failure.json`
- 원문 대조: `manual-audit.json`; 시나리오별 기억·관계도·타임라인·채점은 조건별 하위 폴더
- 이번 검사는 로컬 AI 처리와 JSON 저장·재전송을 검사했으며 backend DB·앱 화면 시험이나 새로운 실제 음성 시험이 아닙니다.


#### 변경 정보·미완료 약속 처리 개선 (2026-12-09)

아래는 위 품질 재검사 이후의 수정입니다. 목소리 기준은 0.75로 유지했습니다. 기존 채점 방식과 정답 파일은 바꾸지 않았습니다.

| 동일 개발 자료 10개·대화 40건 | 수정 전 | 최종 수정 후 |
| ---- | ---- | ---- |
| 정보 찾기 | 245/286 (85.66%) | 261/286 (91.26%) |
| 변경된 정보를 이전 정보에 연결 | 34/54 (62.96%) | 42/54 (77.78%) |
| 남은 약속 목록 전체 일치(기한 포함) | 6/15 (40.00%) | 11/15 (73.33%) |
| 기한 일치 | 79/91 (86.81%) | 86/91 (94.51%) |
| 재등장 사람 연결 / 다른 사람 합침 | 21/21 / 0건 | 21/21 / 0건 |

수정 내용:

- 가격 제시·할인·차감·매입 조건도 정보로 기록하고, 수량·범위·일정 변경은 이전 현재 정보와 대조하도록 했습니다. 단순 준비 절차를 독립 약속으로 늘리지 않도록 구분했습니다.
- 이전 약속 각각의 상태와 근거 발화를 구조적으로 받습니다. 이미 끝난 행동을 새 미완료 약속으로 만드는 것을 막고, 근거 없는 완료는 반영하지 않습니다. 과거 응답의 완료 id 목록도 호환합니다.
- 하나로 묶인 이전 기록에서 여러 조건이 바뀌면 새 정보 각각이 그 이전 기록을 가리킬 수 있게 했습니다. 기존에는 첫 번째 교체만 연결되고 이후 연결이 버려질 수 있었습니다. 역방향 `superseded_by`는 대표 후속 정보 하나를 유지하고, 각 새 정보의 `supersedes`와 관계도 연결선으로 모든 후속 경로를 보존합니다.
- 월 단위 기한은 `due_dates.py`에서 대화 날짜로 월말을 계산합니다. 원래 `due_text`는 보존하며 월말을 마감 상한으로 사용합니다. 불분명한 표현에는 임의의 날짜를 추가하지 않습니다.
- 선택적인 기억 확인 단계를 추가했습니다(`MEMORY_REVIEW_ENABLED`, 기본 true). 정보 추출 뒤 같은 고객사의 현재 정보·약속과 이번 원문만 보고 버전 연결과 완료 근거를 확인합니다. 사람·목소리 판단, 내용 재작성, 정보 종류 변경은 적용하지 않습니다. 불확실한 답이 기존 연결이나 완료 상태를 지우지 않도록 했고, 실패하면 추출 결과를 보존합니다. 목소리 값은 이 호출에도 보내지 않고 코드가 확정한 사람 id만 표시합니다.

정보 추출은 `gpt-6-luna/low` 1회이고, 확인할 정보·약속이 있으면 기억 확인에 최대 1회를 추가합니다. 사람 확인을 위해 LLM을 다시 부르는 것은 아닙니다. 지시문만 늘리거나 한 응답 안에서 재확인하는 안은 효과가 부족해 채택하지 않았습니다. 별도 확인 호출은 최대 90초, 재시도 합계 120초·출력 16,384토큰으로 제한합니다. 추출의 600초 상한과 합쳐 최대 720초이므로 backend `/extract` 요청은 여유를 두어 750초 이상 또는 작업 큐로 처리해야 합니다. 확인 기능을 끄면 추가 호출을 하지 않습니다.

별도로 고른 가상 고객사 10곳·대화 40건(정답 277개)의 검증에서는 정보 찾기 262/277 (94.58%), 변경 연결 39/55 (70.91%), 남은 약속 목록 전체 일치 6/13 (46.15%)였습니다. **개발 자료의 개선은 확인됐지만, 별도 자료의 약속 목록 정확도는 아직 운영 완료를 선언하기에 부족합니다.** 인물 연결은 이 조건에서도 21/21, 잘못 합침은 0건이었습니다. 모두 시험용 지문을 쓴 관계기억 검사이며 새 실제 음성 인식 정확도 검사는 아닙니다.

채점 해석도 분리해 기록했습니다. 한 정답 문장이 여러 추출 정보로 나뉜 경우 기존 1:1 채점은 올바른 연결을 놓칠 수 있습니다. 같은 종류·근거 발화의 연결 경로를 따로 확인하면 개발 자료에서 37/54→51/54였습니다. 이는 보조적인 근거 경로 검사이며 기존 34/54→42/54를 대체하거나 의미 정확도 94%로 주장하지 않습니다. 정답 자체의 상태와 목록이 충돌하는 S219-Q07도 원본 그대로 보존했습니다. 그 외 잔여 실패에는 준비 절차가 남은 약속으로 유지된 경우, 자막 제작 기한과 과정 오픈일을 혼동한 경우, 중순 표현의 날짜 기준 차이가 포함됩니다.

서버의 별도 임시 프로세스에서 가상 영업 대화 네 건을 실제 HTTP로 처리했습니다. 이름·직급 보완, 과거 발언의 이름 표시, 언급된 승인자 분리, 근거 있는 승인선 검사가 통과했습니다. 기억 확인 호출은 필요한 세 대화에서 실제 3회 실행·성공했습니다. 모델 캐시를 쓰지 않은 짧은 대화의 요청 시간은 6.32·9.17·10.63·11.72초였습니다. 실제 backend DB·화면·새 실제 음성 자료의 검증은 아니며, 운영 서비스는 변경하지 않았고 임시 프로세스·파일은 제거했습니다.

- 최종 비교: `data/memory/relationship-improvement-20261209/comparison.json`
- 개발 자료: `final-development-v5/summary.json`, 별도 자료: `final-validation-v5/summary.json`
- 보조 진단: 각 폴더의 `diagnostics.json`; 결과 원문과 목소리 값은 로컬에만 보관
- 재현: `python scripts/memory_accuracy_eval.py --out <결과 폴더> --modes perfect_identity --review`
- 후검사 오류 시 원래 결과 보존, 단일 이전 기록의 여러 후속 연결, 월말·윤년 기한, 완료 약속의 타임라인 중복 방지 등을 회귀 테스트에 추가했습니다.

## 대화 기억 검색 구성

```text
화자별 대화록 ──▶ 청크 (발화 여러 개를 약 500자로 묶고 앞 청크와 발화 1개 겹침, 시작/끝 시간 유지)
                    ↓ 텍스트 임베딩 (기본 BAAI/bge-m3, 1024차원, 정규화)
                 pgvector 저장 (backend)
질문 ──▶ 임베딩 ──▶ 고객사·권한 필터 후 코사인 유사도 상위 10개 ──▶ 재정렬 ──▶ 근거 발화와 시점
```

임베딩 모델은 `TEXT_EMBEDDING_MODEL`, 재정렬 모델은 `RERANK_MODEL`(기본 `BAAI/bge-reranker-v2-m3`)로 바꿀 수 있으며, 서로 다른 모델로 만든 벡터는 비교할 수 없습니다. 벡터 저장과 SQL 검색은 backend가 담당하고, 이 서비스는 청크 생성·임베딩·재정렬을 맡습니다. `MEMORY_PRELOAD_MODELS=true`(운영 설정)이면 서버가 시작할 때 두 모델을 뒤에서 미리 불러옵니다. 아니면 첫 요청 때 불러오므로 첫 응답이 10초 안팎(모델을 처음 받는 서버는 약 4.6GB를 받느라 몇 분) 걸립니다. 동시에 여러 요청이 와도 모델은 한 번만 불러옵니다. 글은 1024토큰(약 1,500자)까지만 읽고 넘는 부분은 잘라서 계산합니다(청크는 보통 500자 안팎이라 영향 없음).

### 대화 기억 API

| 경로 | 요청 | 응답 `data` |
| ---- | ---- | ---- |
| `POST /api/v1/memory/chunks` | `utterances[]`(대화 1건, `id`·`start`·`end`·`speaker`·`role`·`text`), `context`(선택: `company`, `kind` meeting\|call, `occurred_at`, `title`) | `model`, `chunks[]`: `text`, `embed_text`, `start`, `end`, `utterance_ids`, `vector` |
| `POST /api/v1/memory/embed-query` | `text` (1~1000자) | `model`, `vector` |
| `POST /api/v1/memory/rerank` | `query`, `candidates[]`(`id`, `text`, 최대 50개), `top_k`(선택) | `model`, `results[]`: `id`, `score` (높은 순) |

backend 흐름:

1. 대화가 저장되면 `/chunks`를 호출해 받은 청크의 `utterance_ids`, 시간, `vector`, `model`만 pgvector에 저장합니다. 글(`text`, `embed_text`)은 저장하지 않습니다. 대화 원문은 음성 분석 결과에 이미 있으므로 두 번 저장하지 않고, 필요할 때 `utterance_ids`로 꺼냅니다. `context`를 보내면 청크마다 `회사 | 날짜 미팅/통화 | 제목` 머리말을 붙여 임베딩하며, 검색 정확도가 올라가므로 보내는 것을 권장합니다. 날짜는 한국 날짜입니다. `occurred_at`을 UTC 등 어떤 시간대로 보내도 한국 시간으로 바꿔 날짜를 정하고, 시간대가 없으면 한국 시간으로 봅니다(예: `2026-11-19T23:30:00Z`는 2026-11-20).
2. 질문이 오면 `/embed-query`로 벡터를 받아, 고객사·권한으로 거른 뒤 같은 `model`의 청크 중 코사인 거리(`<=>`) 상위 10개를 고릅니다.
3. 그 10개의 글을 원문에서 다시 만들어 `/rerank`에 보내 다시 정렬하고 상위 결과를 사용합니다. 임베딩할 때와 같은 모양이어야 하며, `/chunks` 응답의 `embed_text`와 같습니다.

```text
{company} | {occurred_at의 한국 날짜(YYYY-MM-DD)} {미팅|통화} | {title}
[고객] 첫 발화 text
[나] 다음 발화 text
```

발화 한 줄은 `[역할] text`이고 역할은 `me` → 나, `customer` → 고객, `unknown` → 미확인입니다. `utterance_ids` 순서대로 줄바꿈으로 잇습니다.

정답셋 1,467개 질문(시나리오 100개, 바꿔 말한 질문 978개 포함) 기준으로 1위 정답률은 벡터 검색만 80.9%, 재정렬 후 87.5%입니다. 권한 위반과 다른 고객사 결과는 0건입니다. 로컬 CPU(Apple Silicon)에서 모델을 불러온 뒤 응답 시간은 `/embed-query` 약 50ms, `/rerank`(후보 10개) 약 300ms, `/chunks`(대화 1건) 약 140ms입니다.

### 검색 품질 평가

```bash
python scripts/retrieval_eval.py --model BAAI/bge-m3 --k 5 --max-chars 500 --overlap 1 \
    --out data/eval/result.json
```

`fixtures/sales/`의 대화를 청크로 나누고 임베딩한 뒤, 정답 질문마다 pgvector 검색과 같은 방식(고객사·권한 필터 → 코사인 유사도 순)으로 상위 k개를 골라 hit@k, recall@k, MRR, 권한 위반 건수를 출력합니다. 청크 앞에는 고객사·날짜·대화 제목 머리말을 붙여 임베딩합니다(`--no-context`로 끔). `--rerank BAAI/bge-reranker-v2-m3`는 벡터 검색 상위 `--pool`개를 재정렬 모델로 다시 정렬하고, `--no-company-filter`는 사용자가 볼 수 있는 모든 고객사에서 검색합니다.

### 임베딩 모델·청킹 비교

```bash
python scripts/compare_embeddings.py models                             # 후보 모델 7개 (500자, 겹침 1)
python scripts/compare_embeddings.py chunking --model BAAI/bge-m3         # 크기·겹침·머리말 24가지
```

같은 정답셋으로 hit@1·hit@3·recall@3·MRR과 질문 1개 임베딩 시간을 비교합니다. `open@1`은 고객사·권한 필터 없이 전체 청크에서 찾은 점수로, 모델 간 차이를 더 크게 드러냅니다. 청크가 클수록 후보 수가 줄어 무작위로 골라도 맞힐 확률(`random@1`)이 올라가므로, 청크 크기는 `hit@1 - random@1`과 `open@1`로 비교합니다. 작을수록 정확한 위치를 찾고 클수록 상위 3개에 근거가 빠짐없이 들어가며, 상위 결과를 LLM에 넘기는 구조라 기본값을 500자로 둡니다.

### pgvector 스키마 `memory`

대화 기억 검색 데이터는 DB의 별도 스키마 `memory`에 둡니다. backend의 `public` 테이블과 섞이지 않으며, 최종 구조는 backend와 합의한 뒤 마이그레이션으로 옮깁니다.

| 파일 | 하는 일 |
| ---- | ---- |
| `scripts/sql/00_check.sql` | 서버 확인 (읽기만 함): 버전, pgvector, 기존 테이블, 권한 |
| `scripts/sql/01_memory_schema.sql` | 스키마 `memory`와 테이블·인덱스 생성 (다시 실행해도 안전) |
| `scripts/load_memory_fixtures.py` | `fixtures/sales`를 청크·임베딩해 적재 SQL 파일 생성. 실행하면 더미 데이터 행만 지우고 다시 넣음 |
| `scripts/sql/02_inspect.sql` | 적재 결과, 고객별 타임라인, 미완료 약속, 벡터 유사도 조회 |
| `scripts/sql/03_clear.sql` | 테이블 구조는 두고 `memory`의 데이터만 모두 비움 |

```bash
python -m pip install -e ".[memory]"
python scripts/load_memory_fixtures.py --out data/memory/load_fixtures.sql
```

만든 SQL 파일은 DBeaver에서 열어 스크립트 전체 실행(`⌥ + X`)하거나, 서버의 DB 컨테이너 안에서 `psql`로 실행합니다. 적재에는 DB 비밀번호가 필요 없습니다. SQL 검색 평가(`retrieval_eval.py --backend pg`)만 SSH 터널과 `.env`의 `MEMORY_DB_URL`이 필요합니다(`python -m pip install -e ".[memory-db]"`).

## 핵심 정보 추출·관계 기억 구성

```text
고객사의 대화들 (날짜 순)
   ↓ 대화 1건마다 LLM 1번 호출: 대화 + 지금까지의 기억(알려진 사람, 남은 약속, 기존 정보)
추출 결과: 사람(이름·성·직함·역할), 핵심 정보 6종(요구사항·가격 반응·약속·구매 시기·구매 신호·결정),
          지켜진 약속, 바뀐 정보(이전 정보를 대체)
   ↓ 근거 발화·화자가 실제로 있는지 검사하고 기억에 반영
고객사 기억: 사람, 정보(근거 발화, 약속 상태·기한), 변경 연결 → 관계도(노드·연결선)
```

| 파일 | 하는 일 |
| ---- | ---- |
| `app/features/memory/extraction.py`, `prompts/extraction_system.txt`, `voice_matching.py` | 대화의 사실 추출 1회(기한 계산용 날짜표 제공), 코드로 목소리 비교·사람 연결, 기억 반영 |
| `app/features/memory/prompt_files.py` | 지시문 파일 읽기. 코드가 정하는 말(응답 칸 이름·고르는 값, 짧은 id 모양, 기록에 붙는 제목·표시)은 지시문에 직접 쓰지 않고 `$이름` 자리로 두어 응답 형식과 코드에서 채웁니다. 채울 값이 없는 자리가 있으면 서버가 시작할 때 오류가 납니다 |
| `app/features/memory/relations.py` | 남은 약속 조회, 관계도 노드·연결선, 관계 타임라인(대화별 사건·남은 약속), 볼 수 있는 대화만 남기기 |
| `app/providers/llm/gateway.py` | OpenAI 호환 LLM(OpenAI, 대회 게이트웨이) 호출, 결과 형식 검사(JSON 앞뒤에 붙은 문장은 무시), 빈 응답·형식 오류·일시 오류 1회 재요청(질문 답변은 전체 240초, 정보 추출은 600초 안), 토큰 사용량 집계 |
| `app/features/memory/service.py` (`ExtractionService`), `app/api/v1/memory.py` (`/extract`) | 정보 추출 API: 저장된 기억 + 새 대화 1건 → 새로 생기거나 바뀐 사람·정보 |
| `app/features/memory/answering.py`, `prompts/ask_system.txt`, `prompts/ask_more_system.txt` (`AskService`, `/ask`) | 질문 답변: 저장된 기억 + 검색된 원문 → 기록에 있는 사실만으로 답과 근거(초안 → 빠진 정보 덧붙이기, 기한 지남은 코드가 계산) |
| `scripts/memory_eval.py` | 더미 데이터로 추출 품질 평가, 고객사별 기억 JSON과 관계도 HTML 저장 |
| `scripts/ask_eval.py` | 위 기억으로 정답 질문에 답하고 LLM이 채점 (질문 답변 품질 평가) |

기본 모델은 대회 게이트웨이의 `gpt-6-luna`입니다. 정보 추출은 사고량 `low`(`LLM_EXTRACTION_REASONING_EFFORT`), 질문 답변은 `medium`(`LLM_REASONING_EFFORT`)을 기본으로 씁니다. 정보 추출은 입력에 명시된 사실을 분류하며, 사람의 동일성은 코드가 목소리로 비교합니다. 직함·역할도 직접 확인되지 않으면 미상으로 둡니다. `LLM_MODEL`, `LLM_BASE_URL`로 모델·주소를 설정하며, OpenAI에 직접 연결하려면 주소를 `https://api.openai.com/v1`로 설정합니다. 이전 지시문·사고량으로 잰 정확도와 시간은 이 변경의 성능을 보장하지 않습니다. `LLM_API_KEY`는 `.env`에만 넣고 커밋하지 않습니다.

2026-12-08 소규모 재측정(개발용 S051~S055·새 S201~S205, 총 35개 대화, 정답 종류·근거 발화 기준):

| 항목 | 변경 전 저장 결과 | 이번 변경 (`low`) |
| ---- | ---- | ---- |
| 개발용 5개 정보 찾기 | 79.7% | 77.2% |
| 새 5개 정보 찾기 | 85.1% | 89.4% |
| 바뀐 정보와 이전 정보 연결 | 18/28 | 15/28 |
| 틀린 고객 이름 | 8건 | 0건 |

새 설정의 짧은 대화 처리 시간은 평균 약 13~18초였습니다. 작은 표본이며, 정보 찾기는 시나리오에 따라 오르거나 내려갔고 변경 정보 연결은 낮아졌습니다. 이 자료에는 목소리가 없어 목소리 비교 정확도를 잴 수 없습니다. 목소리 없는 자료에서 반복 고객 연결이 줄어드는 것은 문맥 추정 연결을 제거한 영향이며, 실제 목소리의 연결 성능과 구분해야 합니다.

```bash
python -m pip install -e ".[llm]"
python scripts/memory_eval.py --gold          # LLM 없이 정답으로 기억·관계도 만들기 (채점 확인용)
python scripts/memory_eval.py                 # 전체 평가 (대화 310건, gpt-6-luna 약 700원)
python scripts/memory_eval.py fixtures/sales/s01*.json   # 일부만 평가
```

LLM 답은 `data/memory/extractions/`에 저장해 같은 요청(모델, 게이트웨이 주소, 지시문, 대화, 응답 형식이 모두 같음)은 다시 호출하지 않으며, 실행이 끝나면 토큰 수와 예상 비용을 출력합니다. 시나리오 번호 끝자리 8·9·0은 지시문 개선에 쓰지 않는 확인용으로 따로 채점합니다.

기억 처리 규칙:

- 대화 시각(`occurred_at`)에 시간대가 없으면 한국 시간(UTC+9)으로 읽습니다. 대화를 날짜순으로 처리하기 위해서입니다.
- 볼 수 없는 대화에서 완료되거나 바뀐 약속은 조회 경로에 따라 다르게 보입니다. 관계도·타임라인 API(`/graph`, `/timeline`)는 받은 대화만으로 판단하므로 그 약속을 남은 약속으로 보여 줍니다. 평가 스크립트가 쓰는 남은 약속 조회(`open_promises`)는 고객사 기억 전체의 상태를 따르고 볼 수 없는 대화에서 나온 약속만 가리므로, 그 약속이 목록에서 빠집니다.

LLM에는 실제 id 대신 짧은 별칭(사람 `P1`, 정보 `F1`, 발화 `U1`)을 보여 주고, 답을 받은 뒤 코드에서 실제 id로 되돌립니다. 실제 발화 id는 `분석작업id-순번`처럼 길어서, 그대로 베껴 쓰게 하면 토큰이 늘고 한 글자만 틀려도 그 정보가 버려지기 때문입니다.

### 정보 추출 API

| 경로 | 요청 | 응답 `data` |
| ---- | ---- | ---- |
| `POST /api/v1/memory/extract` | `company`, `conversation`(`id`, `kind` meeting\|call, `occurred_at`, `title`, `voices`(선택: 화자 라벨 → `{engine, vector}` 또는 `null`), `utterances[]` 1~5000개, 발화 `id`는 대화 안에서 중복 없음), `memory`(선택: 지금까지 저장한 `conversations[]`(발화 없이 `id`·`kind`·`occurred_at`·`title`), `people[]`, `facts[]`) | `model`, `people[]`, `facts[]`: 새로 생기거나 이번 대화로 바뀐 것만 |

ai는 기억을 저장하지 않습니다. backend 흐름:

1. 음성 분석(`/voice/analyze`)의 `speakers[].voiceprint`를 화자 라벨로 묶어 `conversation.voices`에 넣습니다(파일 경로가 아닌 `{engine, vector}` 값). 음성 분석이 끝나 대화를 저장하면, 같은 고객사의 저장된 기억(대화 목록, 사람, 정보)을 `memory`에 담아 `/extract`를 호출합니다. 고객사의 첫 대화면 `memory`를 비웁니다.
2. 응답의 `people[]`, `facts[]`를 `id` 기준으로 덮어쓰거나 추가합니다(upsert). 사람의 `voiceprint`, `anonymous_label`, `identity_sources`, `mentioned_in`과 정보의 `approver_id`도 함께 저장하고 다음 요청의 `memory.people[]`에 그대로 넣습니다. 다시 나온 사람(`appearances` 추가), 완료된 약속(`status: done`, `resolved_in`), 새 정보로 대체된 정보(`superseded_by`)도 이 목록에 들어 있습니다.
3. 대화 자체(`id`, `kind`, `occurred_at`, `title`)도 저장해 다음 호출의 `memory.conversations`에 넣습니다.

- id는 대화 id로 시작합니다. 새 사람은 `대화id-P1`, 정보는 `대화id-F01` 형식이고, 이미 저장된 id와 같으면 다음 번호(`대화id-P2`, `대화id-F02`…)를 씁니다.
- `occurred_at`은 UTC로 보내도 됩니다. 프롬프트의 대화 날짜("내일까지" 같은 기한 계산의 기준), 관계도·타임라인의 날짜는 모두 한국 날짜이고, 타임라인 응답의 `occurred_at`은 `+09:00`으로 돌려줍니다.
- 대화·사람·정보 id는 종류가 달라도 서로 겹치면 안 되고, `company`, `me`는 쓸 수 없습니다(관계도의 고정 점 이름). 어기면 `422 INVALID_REQUEST`입니다. 대화 id로 UUID를 쓰면 걱정할 필요가 없습니다.
- 이미 `memory.conversations`에 있는 대화를 다시 보내면 `409 CONVERSATION_ALREADY_EXTRACTED`입니다. 같은 정보가 두 번 쌓이는 것을 막습니다.
- 정보·사람의 표시 정보는 LLM 1회로 추출합니다. `MEMORY_REVIEW_ENABLED=true`(기본)이면 변경 연결·약속 상태 확인에 최대 1회 추가 호출합니다. 사람 확인을 위한 추가 LLM 호출은 없습니다. 입력의 사실·근거만 옮기며 사람의 숨은 의도나 역할을 추측하지 않습니다. 정보 추출 사고량의 기본값은 `low`입니다.
- 사람 연결은 코드가 현재 화자의 `conversation.voices`와 저장된 `memory.people[].voiceprint`를 비교합니다. 같은 엔진·차원의 값만 비교하며, 유사도 0.75 이상이고 다른 사람·화자 후보보다 0.1 이상 높을 때만 1:1로 연결합니다. 이 기준은 초기값이며 실제 녹음으로 정확도를 확인해야 합니다. 불확실하거나 목소리가 없는 화자는 새 사람으로 둡니다. `voices`가 비어 있는 기존 요청은 대화에 명시된 이름 또는 성+직함이 이전 사람 1명과만 맞을 때 연결하고, 문맥만으로는 연결하지 않습니다.
- 최초의 유효한 목소리를 사람의 `voiceprint`로 반환하며 이후 자동 평균·교체하지 않습니다. 부분적으로 목소리가 빠졌거나 엔진·차원이 바뀌면 이름만으로 목소리 불일치를 덮어쓰지 않습니다. 기존 사람에게 저장된 목소리가 없으면 첫 음성 요청에서 새 사람으로 분리될 수 있습니다. 단, 이전에 언급만 됐고 참석·목소리 기록이 없는 사람은 이번에 이름 또는 성+직함이 명시적으로 유일하게 맞을 때 첫 목소리를 붙일 수 있습니다. 저장된 다른 목소리를 이름만으로 덮어쓰지는 않습니다. backend가 목소리를 저장·재전송해야 다음 녹음과 이어집니다.

- 긴 대화도 처리할 수 있도록 호출당 최대 420초, 재시도 포함 전체 최대 600초, 출력 한도 32,000토큰의 안전 상한을 둡니다. 이는 많이 생각하도록 요구하는 설정이 아닙니다. 사고량은 별도의 `low` 설정으로 제한하고, 출력 상한은 많은 사실을 담은 응답이 잘리는 것을 방지합니다. 전체 시간이 다 되면 진행 중인 호출도 끊습니다. 기억 확인이 켜져 있으면 추가 120초 상한을 고려해 backend 요청 제한은 여유를 두어 750초 이상으로 맞추고 작업 큐에서 처리합니다. 가상 대화들을 합친 발화 389개 시험에서는 `low`로 정보 159개를 약 141초에 추출했습니다. 출력 15,014토큰 중 실제 응답은 14,542토큰, 생각 토큰은 472개였습니다. 이 시험은 긴 응답 처리 확인용이며 실제 녹음의 정확도 측정은 아닙니다.
- 다시 시도: 빈 응답, 형식이 맞지 않는 답, 일시적인 게이트웨이 오류(시간 초과·연결 끊김·429·5xx)는 남은 시간 안에서 1번 더 요청합니다.
- 사람, 남은 약속, 현재 정보(대체되지 않은 정보)는 매번 LLM에 모두 들어갑니다. 합계가 600개를 넘으면 `413 MEMORY_TOO_LARGE`로 거절합니다. 한 고객사와 대화 20건이면 약 200개입니다.
- 같은 고객사의 대화는 날짜 순서대로 하나씩 처리해야 합니다. 동시에 보내면 서로의 결과를 모른 채 추출해 약속 완료·정보 변경을 놓칩니다. 실패한 대화를 나중에 다시 보내는 것처럼 이미 저장된 대화보다 이른 대화를 보내도 추출은 합니다. 그 대화의 정보가 나중 대화의 정보와 같은 내용이면 나중 정보가 현재 정보로 남고(이른 정보는 나중 정보로 바뀐 것으로 연결), 나중 대화의 약속을 완료로 바꾸지도 않습니다. 다만 그 대화에서 한 약속을 나중 대화에서 이미 지켰어도 알 수 없어 남은 약속으로 남습니다. 그래서 실패한 대화는 같은 고객사의 다음 대화보다 먼저 다시 처리하는 것이 좋습니다.
- 오류: LLM 키 없음·`openai` 미설치 `503 LLM_NOT_CONFIGURED`, 게이트웨이 오류·시간 초과 `502 LLM_UNAVAILABLE`, 빈 응답·형식이 맞지 않는 답(1번 재요청 후) `502 LLM_BAD_RESPONSE`, 기억이 너무 큼 `413 MEMORY_TOO_LARGE`, 요청 형식 오류(id 중복 포함) `422 INVALID_REQUEST`.

#### 이름을 몰라도 이어지는 사람 기록

- 첫 미팅: 음성 분석의 화자별 텍스트와 `voiceprint`를 함께 보냅니다. 이름이 없어도 별도 사람 `id`를 만들고, 서로 구분되는 `anonymous_label`(예: 담당자 1·2)을 저장합니다. 역할이 미상이어도 목소리 입력이 있는 화자는 LLM 응답에서 빠졌다는 이유로 버리지 않습니다. 등록된 영업 담당자(`me`)는 고객 기록에서 제외합니다.
- 다음 미팅: 화자 라벨 A·B는 녹음마다 바뀌어도 됩니다. 목소리가 확실히 일치하면 기존 사람 `id`에 새 `appearances`와 정보를 붙입니다. 이름을 다시 말할 필요가 없으며 목소리 값은 LLM에 보내지 않습니다.
- 이름·직급 확인: 음성이 포함된 요청에서 새 표시 정보를 반영하려면 이번 대화의 실제 근거 발화가 필요합니다. `identity_sources`는 `(대화 id, 발화 id)` 쌍입니다. 기존 이름을 문맥으로 복사하거나 근거 없는 직급으로 교체하지 않습니다. 정보의 `said_by`는 고정 사람 `id`이므로 관계도·타임라인을 다시 조회하면 과거 발언도 보완된 이름으로 표시됩니다. 과거 원문이나 정보 문장을 자동으로 바꾸지는 않습니다.
- 승인 관계: 누가 최종 승인·결재·결정하는지 명시한 `decision` 정보에만 `approver_id`를 붙입니다. 언급만 된 승인자는 `mentioned_in`에 기록하고, 참석(`appearances`)이나 목소리를 만들어 넣지 않습니다. 직급만으로 승인권·상하 관계를 추정하지 않습니다. 이후 실제로 참석하고 유일한 이름 또는 성+직함이 확인되면 그 기록에 첫 목소리를 붙일 수 있습니다.
- 관계도: `말한 사람 → 결정 정보 → 최종 승인 담당자`로 연결합니다. 승인선의 `type`은 `approval_by`, `evidence_fact_id`는 근거 정보 id입니다. 이를 통해 승인 경로를 말한 사람과 승인자를 구분하며, 근거 대화가 조회 범위에서 빠지면 그 승인선도 사라집니다. 변경으로 대체된 결정 정보에는 현재 승인선을 그리지 않습니다.

추가 저장 필드는 모두 기본값을 두어 예전 요청도 받을 수 있습니다. 다만 backend가 새 필드를 저장하지 않으면 이후 요청에서 근거·승인 연결·미상 표시가 유지되지 않습니다. 이 저장소는 AI API이며 실제 DB 저장·음성 분석 결과 전달·화면 재조회는 backend와 연결해야 합니다. 텍스트 청크에는 사람 이름 대신 변경되지 않는 사람 id 또는 `(대화 id, 화자)` 연결을 보관하고, 현재 이름은 사람 기록에서 조회해야 이전 대화 화면도 일관되게 표시할 수 있습니다.

검증: `tests/test_voice_identity_lifecycle.py`는 네 번의 미팅을 API에 보내고 응답을 저장·재전송해 이름 없는 사람의 재인식, 이름·직급 보완, 과거 정보의 동일 id 유지, 언급된 승인자와 참석자 구분, 조회 범위에 따른 승인선 숨김을 검사합니다. 실제 `gpt-6-luna/low`로도 가상 대화 네 건을 순서대로 처리해 동일 흐름을 확인했습니다(추출 호출 4회). 이 LLM 검사는 가상 텍스트·시험용 목소리 벡터를 사용했으며 실제 음성 인식 정확도 검사는 앞의 한국어 음성 시험과 구분합니다.


### 관계도·관계 타임라인 API

저장된 기억을 받아 화면에 그릴 데이터를 돌려줍니다. LLM을 쓰지 않아 바로 응답하고 비용이 없습니다.

| 경로 | 요청 | 응답 `data` |
| ---- | ---- | ---- |
| `POST /api/v1/memory/graph` | `company`, `memory`(`/extract`와 같은 `conversations[]`·`people[]`·`facts[]`), `as_of`(선택, `YYYY-MM-DD`) | `nodes[]`: `id`, `type`(company·me·person·conversation·fact), `group`, `label`, `title`, `role_in_deal`, `inferred_in`, `fact_type`, `status`, `due_at` / `edges[]`: `from`, `to`, `type`, `label`, `dashes`, `evidence_fact_id`(승인선 근거) |
| `POST /api/v1/memory/timeline` | 위와 같음 | `entries[]`(오래된 대화부터): 대화 `conversation_id`·`occurred_at`·`kind`·`title`, `participants[]`(`first_seen`: 처음 나온 사람, `inferred`: 이 대화에서 추정으로 이음), `events[]`(`type`: fact·promise·changed·promise_done, `content`, `said_by`, `previous_content` 등) / `upcoming[]`: 남은 약속(기한 빠른 순, 기한 없는 것은 뒤), `overdue` |

- 관계도는 vis-network 모양(`from`/`to`, `group`, `label`)이라 그대로 그릴 수 있고, 직접 그리는 화면은 `type`과 나머지 필드를 쓰면 됩니다. `group`은 사람이면 역할, 정보면 종류이고, 대체된 정보는 `superseded`, 남은 약속은 `open_promise`, 기한이 지난 약속은 `overdue`입니다.
- `inferred_in`·`inferred`는 과거 문맥 추정으로 연결된 기록의 호환용 표시입니다. 새 추출은 목소리 또는 명시된 이름으로만 연결하며 문맥 추정 기록을 새로 만들지 않습니다.
- `as_of`보다 기한이 이른 남은 약속을 기한 지남으로 표시합니다. 비우면 오늘(한국 날짜)입니다.
- 권한: backend는 사용자가 볼 수 있는 대화만 `memory.conversations`에 넣습니다. 사람·정보는 그대로 보내도 되고, 빠진 대화의 정보·참석 기록과 그 대화로 이어지는 완료·변경 연결은 ai가 지웁니다.

### 질문 답변 API

고객 상세 화면의 질문창("예산이 바뀌었나요?", "누가 결정하나요?")에 답합니다. 저장된 기억에 있는 사실만으로 답하고, 추천·조언(다음 행동 추천)은 하지 않습니다.

| 경로 | 요청 | 응답 `data` |
| ---- | ---- | ---- |
| `POST /api/v1/memory/ask` | `company`, `question`(1~1000자), `memory`(`/graph`와 같음), `passages[]`(선택, 최대 10개: `id`, `text`), `as_of`(선택) | `model`, `answer`, `answerable`, `fact_ids[]`, `passage_ids[]` |

1. 질문이 오면 지금처럼 `/embed-query` → pgvector 상위 10개 → `/rerank`로 원문 청크를 고르고, 위 몇 개의 글을 `passages`로 보냅니다. 글은 `/rerank`에 보낸 것과 같이 원문에서 다시 만든 것입니다(정리된 정보에 빠진 말투·조건을 보충). 보내지 않아도 저장된 정보만으로 답합니다.
2. `memory`에는 그 사용자가 볼 수 있는 대화와 그 고객사의 사람·정보 전부(바뀌기 전 정보 포함)를 넣습니다. 바뀐 정보는 지금 값과 이전 값을 함께, 약속은 할 사람·기한·완료 여부를 `as_of` 기준으로 답합니다.
3. `fact_ids`·`passage_ids`는 답의 근거입니다. 화면에서 "근거 보기"로 정보의 `source_utterance_ids`(원문)나 청크로 이동할 수 있습니다.
4. `answerable`이 `false`면 기록에 답이 없다는 뜻입니다(근거를 하나도 가리키지 못한 답도 `false`). 화면에서 "기록 없음"으로 구분해 보여 주세요.

- LLM 2번 호출: 1) 관련 기록을 한 문장씩 쓴 초안, 2) 초안 근거와 같은 대화에서 나온 다른 정보를 보여 주고 빠진 것을 덧붙이기(2번째가 실패하면 초안으로 답). 기한이 지났는지는 코드가 `as_of`로 계산해 기록에 표시합니다. gpt-6-luna(사고량 medium) 기준 보통 15~25초, 질문 1개 약 2원(정가 기준).
- 정보가 1000개를 넘으면 `413 MEMORY_TOO_LARGE`. 그 밖의 오류는 `/extract`와 같습니다(`502`, `503`, `422`).

품질 평가: `python scripts/ask_eval.py`는 `memory_eval.py`가 만든 기억으로 시나리오의 정답 질문에 `/ask`와 같은 방식(볼 수 있는 대화만, 검색 상위 3개 발췌)으로 답한 뒤 LLM이 정답과 비교해 채점합니다. 시나리오 20개(5번째마다), 질문 131개에서 맞음 122개(93.1%), 일부 9개, 틀림 0개, 조언 섞임 0개였고, 근거에 정답 발화가 들어간 비율은 96/96, 볼 수 없는 대화를 묻는 질문 5개는 모두 "기록에서 찾을 수 없습니다"로 답했습니다. "일부"는 대부분 추출 단계에서 빠진 세부 정보 때문입니다. 여기까지는 `claude-sonnet-5-5`로 잰 값이고, 지금 기본인 `gpt-6-luna`는 처음 보는 시나리오(질문 약 200개씩)에서 채점 모델 2개(`claude-sonnet-5-5`, `gpt-6.2-sol`) 평균 약 73~78%였습니다(같은 설정을 다시 돌려도 ±4점). 차이는 주로 "지킨 약속은?" 같은 목록형 질문에서 일부를 빠뜨리는 것입니다.

## 로컬 실행

Python **3.11.x 고정**입니다 (3.12 이상은 지원하지 않습니다).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
# 화자 분리 엔진 (필요한 것만)
python -m pip install -e ".[voice-pyannote]"
python -m pip install -e ".[voice-sherpa]"
# 대화 기억 검색 (텍스트 임베딩)
python -m pip install -e ".[memory]"
uvicorn app.main:app --reload
```

`.env.example`을 참고해 `.env`를 만듭니다. `.env`는 실행 위치에서 상위 폴더 방향으로 찾으므로, 저장소 루트에 두면 그 아래 모든 worktree가 함께 씁니다. pyannote는 Hugging Face에서 `pyannote/speaker-diarization-community-1` 약관에 동의한 뒤 `HF_TOKEN`을 설정해야 합니다. 모델은 처음 실행할 때 Hugging Face 캐시(`HF_HUB_CACHE`)에 받으며, 받은 뒤에는 토큰 없이도 로드됩니다. pyannote의 사용 통계 전송은 기본으로 끕니다(`PYANNOTE_METRICS_ENABLED=false`). 분석 창(10초)을 옮기는 간격 `PYANNOTE_SEGMENTATION_STEP`은 기본 0.5입니다. pyannote 기본값 0.1보다 약 5배 빠르고, 실제 회의 녹음에서 결과가 98% 같았습니다. 오디오 변환에는 `ffmpeg`가 필요합니다.

## 배포

`.github/workflows/publish-image.yml`이 브랜치에 따라 다음을 합니다.

| 시점 | 테스트 (pytest) | 이미지 빌드 + import 확인 | Docker Hub 게시 | 서버 배포 |
| ---- | ---- | ---- | ---- | ---- |
| `develop`·`main` 대상 PR | O | O | - | - |
| `develop`에 머지(push) | O | O | - | - |
| `main`에 머지(push) | O | O | O | O |

`develop`에서는 ARM64 이미지가 빌드되고 그 안에서 torch·torchaudio·torchcodec·pyannote가 import되는지까지만 확인하며, 아무것도 게시하지 않습니다. `main`에 합쳐지면 같은 확인을 거친 뒤 이미지를 Docker Hub 비공개 저장소에 `yjs0120/spring-boot-app:flipside-ai`로 올리고, 서버에 SSH로 접속해 새 이미지로 교체합니다. 앞 단계가 실패하면 뒤 단계는 실행되지 않습니다. 이 저장소는 backend 이미지(`flipside-backend` 태그)와 함께 쓰며, ai는 `flipside-ai` 태그 하나만 매번 덮어써 최신 버전만 남깁니다. 서버는 backend 배포에 쓰는 기존 Docker Hub 로그인으로 이미지를 받습니다.

저장소 시크릿 (Settings → Secrets and variables → Actions):

| 시크릿 | 내용 |
| ---- | ---- |
| `SSH_HOST`, `SSH_USER`, `SSH_PRIVATE_KEY` | 서버 접속 정보 (backend 저장소와 같은 값) |
| `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN` | Docker Hub 로그인 정보 (backend 저장소와 같은 값) |
| `SSH_KNOWN_HOSTS` | 서버의 **공개** 호스트 키(`known_hosts` 형식 한 줄 이상). 배포는 이 키와 일치하는 서버에만 접속합니다 |
| `ENV_FILE` | 서버의 `ai.env`가 될 내용. `GROQ_API_KEY=...`, `HF_TOKEN=...` 두 줄 |
| `LLM_API_KEY` | LLM API 키(값만, 기본 설정은 대회 게이트웨이 키). 배포할 때 `ai.env` 끝에 `LLM_API_KEY=...` 줄로 붙고, `ENV_FILE`에 같은 줄이 있어도 이 값이 쓰입니다. 비어 있으면 배포가 멈춥니다 |

`SSH_KNOWN_HOSTS` 값은 `ssh-keyscan -t ed25519 <SSH_HOST>`의 출력입니다. 넣기 전에 서버에서 `ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub`로 본 지문과, 받은 줄을 `ssh-keygen -lf -`에 넣어 본 지문이 같은지 확인합니다. 서버의 개인 키(`.pub`이 없는 파일)는 어디에도 올리지 않습니다. 서버를 다시 만들어 호스트 키가 바뀌면 이 값도 바꿔야 합니다.

이미지에는 ffmpeg와 pyannote 엔진, 대화 기억 의존성(`.[voice-pyannote,memory,llm]`)이 들어 있습니다. 서버에 GPU가 없어 torch·torchaudio·torchcodec은 CPU 전용 빌드(`https://download.pytorch.org/whl/cpu`)로 설치합니다. PyPI의 리눅스 ARM64용 torchaudio 2.11.1은 CUDA 라이브러리를 요구해 CPU torch에서 import가 실패하므로, 같은 인덱스의 2.11.0을 씁니다. 모델과 비밀값은 이미지에 넣지 않습니다.

### 서버 실행

ai는 backend compose(`~/flipside`)와 따로, 전용 compose 파일 [deploy/docker-compose.yml](deploy/docker-compose.yml)로 띄웁니다. 로그 확인과 재시작, 이미지 교체를 backend와 독립적으로 하기 위해서입니다.

배포 작업(`deploy` job)이 하는 일:

1. 서버에 `~/flipside-ai`를 만들고 `deploy/docker-compose.yml`과 `ai.env`(시크릿 `ENV_FILE` 뒤에 `LLM_API_KEY` 한 줄, 권한 600)를 복사합니다.
2. [deploy/deploy.sh](deploy/deploy.sh)를 서버에서 실행합니다. `flipside-backend` 컨테이너가 붙어 있는 Docker 네트워크를 찾아 `~/flipside-ai/.env`의 `BACKEND_NETWORK`에 적고(다른 줄은 그대로 둡니다), 이번 실행이 올린 이미지를 digest(`yjs0120/spring-boot-app@sha256:...`)로 `docker pull`한 뒤 서버 안에서 `yjs0120/spring-boot-app:flipside-ai` 태그를 붙여 `docker compose up -d`를 합니다. Docker Hub의 태그는 다른 실행이 덮어쓸 수 있어 digest로 받고, 로컬 태그를 붙여 `docker ps`에 이미지 ID 대신 이름이 보이게 합니다.
3. 컨테이너가 healthy가 될 때까지 최대 5분 기다립니다. healthy가 안 되거나 로그에 `Failed to preload voice models`가 있으면 로그 50줄을 출력하고 배포를 실패로 끝냅니다.

`main`에 더 새로운 커밋이 이미 있으면 그 실행은 게시와 배포를 건너뜁니다(테스트가 늦게 끝난 이전 커밋이 새 버전을 덮어쓰지 않게 함). 사람이 다시 실행한 경우(Re-run)는 건너뛰지 않습니다.

서버에 미리 해 둘 일은 없습니다. backend 컨테이너(`flipside-backend`)가 떠 있어야 하고, 폴더·파일·모델은 첫 배포 때 만들어집니다.

서버에서 직접 볼 때:

```bash
cd ~/flipside-ai
docker logs -f --tail 100 flipside-ai    # 로그
docker compose ps                        # 상태 (healthy 여부)
docker compose restart                   # 재시작
```

이전 버전으로 되돌리려면 GitHub Actions에서 그 버전을 배포했던 실행을 다시 실행(Re-run all jobs)합니다. 그 커밋으로 이미지를 다시 빌드해 `flipside-ai` 태그를 덮어쓰고 배포합니다. 이전 이미지는 태그로 남지 않으므로 다른 방법으로는 되돌릴 수 없습니다.

compose 프로젝트는 달라도 ai 컨테이너가 backend의 Docker 네트워크에 함께 붙으므로, backend는 그대로 `http://ai-service:8000/api/v1`로 호출합니다. 컨테이너 포트는 8000이며 호스트로는 공개하지 않습니다. backend compose를 `down`으로 내릴 때는 ai가 그 네트워크를 쓰고 있어 네트워크 삭제만 건너뜁니다(`up -d`, `pull`에는 영향 없음).

| 환경 변수 | 값 | 설명 |
| ---- | ---- | ---- |
| `GROQ_API_KEY` | (비밀값) | Groq Whisper STT. `env_file`로 주입 |
| `HF_TOKEN` | (비밀값) | pyannote 모델 다운로드. `pyannote/speaker-diarization-community-1` 약관에 동의한 계정의 토큰. `env_file`로 주입 |
| `LLM_API_KEY` | (비밀값) | 정보 추출·질문 답변(`/memory/extract`, `/memory/ask`)용 LLM 키(기본 설정은 대회 게이트웨이 키). 없으면 이 둘만 503. `env_file`로 주입 |
| `DIARIZATION_ENGINE` | `pyannote` | 이미지에 pyannote만 들어 있음 |
| `VOICE_PRELOAD_MODELS` | `true` (권장) | 시작할 때 음성 모델을 불러와 첫 요청이 기다리지 않게 함 |
| `MEMORY_PRELOAD_MODELS` | `true` (권장) | 시작할 때 대화 기억 검색 모델(임베딩·재정렬)을 뒤에서 불러옴. `/health`는 기다리지 않음 |

- 모델 캐시: 이미지가 `HF_HUB_CACHE=/models/huggingface`로 고정합니다. `/models`에 볼륨을 붙여 컨테이너를 다시 만들어도 모델을 유지합니다. 음성 모델은 약 32MB이고, 대화 기억의 임베딩·재정렬 모델(bge-m3, bge-reranker-v2-m3, 각 약 2.3GB)은 `MEMORY_PRELOAD_MODELS=true`이면 시작할 때 뒤에서, 아니면 `/chunks`·`/embed-query`·`/rerank`를 처음 부를 때 받습니다. `/extract`·`/graph`·`/timeline`은 이 모델이 필요 없습니다. `ENV_FILE`에는 `HF_HUB_CACHE`를 적지 않습니다(적으면 이미지 값을 덮어씁니다).
- 상태 확인: `GET /health`. `VOICE_PRELOAD_MODELS=true`이면 모델을 불러온 뒤에 응답하기 시작합니다. 다만 모델 로드에 실패해도 200을 돌려주므로(음성 요청이 503 `DIARIZATION_NOT_CONFIGURED`로 알림), 배포 스크립트가 로그의 `Failed to preload voice models`를 따로 확인합니다.
- 분석은 녹음 길이에 따라 몇 분 걸리므로 backend의 호출 timeout을 넉넉하게 둡니다.

로컬에서 같은 이미지를 확인할 때:

```bash
docker build -t flipside-ai:local .
docker run --rm -p 8000:8000 --env-file <GROQ_API_KEY, HF_TOKEN, LLM_API_KEY만 적은 파일> \
    -e DIARIZATION_ENGINE=pyannote -e VOICE_PRELOAD_MODELS=true \
    -v flipside-ai-models:/models flipside-ai:local
```

### 실측 (Mac ARM64 Docker, CPU 4개로 제한, 2026-11-12)

운영 서버(OCI A1, 4 OCPU)는 코어당 속도가 더 느리므로 시간은 참고값입니다. 서버에서 다시 재야 합니다.

| 항목 | 값 |
| ---- | ---- |
| 이미지 크기 | 2.68GB (`docker images` 기준. 이 중 torch·pyannote 레이어 1.47GB, ffmpeg 레이어 398MB) |
| 시작 → `/health` 200 (preload, 모델 다운로드 포함) | 약 19초 |
| 시작 → `/health` 200 (preload, 볼륨에 모델 있음) | 약 6초 |
| preload 없이 첫 요청의 모델 로드 | 목소리 등록 약 3초, 분석 약 2초 추가 |
| 목소리 등록 (30초 음성) | 0.5~0.7초 |
| 분석 (90초 녹음) | 약 12초 |
| 분석 (25분 39초 녹음, 화자 3명) | 약 156초 |
| 메모리 | 모델 로드 후 대기 약 0.6GB, 분석 중 최대 약 2.9GB (25분 녹음), 분석 후 약 2.4GB 유지 |

## 현재 API 상태

| 경로                         | 입력                  | 현재 동작 |
| ---------------------------- | --------------------- | --------- |
| `GET /health`                | 없음                  | 200       |
| `POST /api/v1/voice/analyze` | `file` 오디오 + 선택 `voiceprint`(JSON 문자열) | 200 (몇 분 걸림) |
| `POST /api/v1/voice/enroll`  | `file` 사용자 혼자 말한 오디오(5초 이상) | 200       |
| `POST /api/v1/memory/chunks` | 대화 1건의 발화 목록 | 200       |
| `POST /api/v1/memory/embed-query` | 질문 | 200       |
| `POST /api/v1/memory/rerank` | 질문과 후보 청크 | 200       |
| `POST /api/v1/memory/extract` | 대화 1건과 저장된 기억 | 200 (추출 1회, 재시도 포함 최대 600초) |
| `POST /api/v1/memory/graph` | 저장된 기억 | 200 |
| `POST /api/v1/memory/timeline` | 저장된 기억 | 200 |
| `POST /api/v1/memory/ask` | 질문과 저장된 기억 | 200 (5~20초) |

구현 상태:

| 부분 | 상태 |
| ---- | ---- |
| `utils/audio.py` (16kHz 모노 변환, 10분 단위 분할) | 구현 |
| `providers/stt/groq.py` (Groq Whisper) | 구현 |
| `features/voice/` (합치기, "나" 식별, 처리 흐름) | 구현 |
| `providers/diarization/pyannote.py`, `providers/speaker_embedding/pyannote.py` (community-1) | 구현 |
| `providers/diarization/sherpa_onnx.py`, `providers/speaker_embedding/sherpa_onnx.py` | 구현 |
| `scripts/voice_benchmark.py` (엔진 비교) | 구현 |
| `fixtures/sales/` (가상 영업 시나리오 100개와 정답셋, [형식](fixtures/sales/README.md), JSON은 git 제외) | 구현 |
| `features/memory/chunking.py`, `providers/text_embedding/` (청크 생성, 텍스트 임베딩) | 구현 |
| `scripts/retrieval_eval.py` (검색 품질 평가), `scripts/compare_embeddings.py` (모델·청킹 비교), `scripts/load_memory_fixtures.py`, `scripts/sql/` (스키마 `memory`) | 구현 |
| `api/v1/memory.py`, `features/memory/service.py`, `providers/rerank/` (대화 기억 API) | 구현 |
| `features/memory/extraction.py`, `relations.py`, `providers/llm/`, `scripts/memory_eval.py` (핵심 정보 추출·관계 기억·관계도) | 구현 (로컬 더미 데이터) |
| `api/v1/memory.py` `/extract` (정보 추출 API), `/graph`·`/timeline` (관계도·관계 타임라인 API) | 구현 |
| `api/v1/memory.py` `/ask` (질문 답변 API) | 구현 |
| pgvector 저장·검색 (backend) | 미구현 |

"나" 판정 기준값 `VOICE_MATCH_THRESHOLD`(코사인 유사도)는 기본 0.5입니다. 실제 회의 녹음에서 사용자는 약 0.84, 다른 사람은 약 0.2였습니다(녹음 2개, 한 사람 기준).


### 저장된 추출 결과 재사용

과거 회의가 추가돼 기억을 날짜순으로 재구성할 때, 이미 추출한 회의는 backend DB의 결과를 재사용합니다. 새 `/api/v1/memory/reconcile`은 기존 `/extract` 입력에 `extraction: {model, people, facts}`를 추가로 받습니다. 기존 사람과 정보의 id·내용·근거 발화를 유지하며, 정보 추출 LLM을 생성하거나 호출하지 않습니다. 필요할 때만 기존 검토 모델로 변경 정보·약속 완료 연결을 확인합니다. 검토가 필요 없는 경우 LLM을 호출하지 않습니다.

검토 실패는 오류로 반환해 backend가 미완성 관계를 완성본으로 교체하지 않도록 합니다. 재시도할 때도 저장된 추출 결과를 재사용하고 연결 검토만 다시 수행합니다. 이 경로의 검토 호출에는 비용이 발생할 수 있으며, 기존 회의의 정보 전체를 다시 추출하는 비용과 구분합니다. backend는 `stored_extraction` 캐시 마이그레이션과 새 API 지원 확인을 포함한 변경을 함께 배포해야 합니다.
