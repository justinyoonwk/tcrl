# TCRL 구현 노트: 무엇을 어떻게 만들었고, 무엇이 실패했고, 무엇이 통했나

이 문서는 README보다 자세한 작업 기록입니다. 구현 세부, 시행착오(실패한 시도와 그 원인 진단 과정), 최종 결과와 해석을
시간 순서대로 정리했습니다. 모든 수치는 실제 로그(`runs/*/log.jsonl`, `runs/*.log`)와 `results/eval.json`에서 옮겼습니다.

- 하드웨어: RTX 3090 24GB 1대, Windows 10 (WDDM 드라이버 572.61, CUDA 12.8까지 지원)
- 소프트웨어: Python 3.11.13(uv), torch 2.11.0+cu128, transformers 5.24.1, peft 0.22.0
- 모델: Qwen2.5-0.5B-Instruct + LoRA r=16 (q/k/v/o/gate/up/down)
- 단일 시드. 체크포인트·하이퍼파라미터 선택은 `val` suite(100개)로만 했고, 테스트 suite(`in_dist`, `ood_size`, `ood_topology`, 각 200개)는 보고에만 썼습니다.

---

## 1. 문제와 평가 설정

### 1.1 문제

텐서 네트워크(N개 텐서, 각 텐서는 인덱스 집합)를 pairwise로 축약하는 순서를 정합니다. 한 스텝 비용은 두 텐서가 가진 모든 인덱스
크기의 곱이고, 에피소드 비용은 그 합입니다. 인덱스 크기가 2의 거듭제곱이라 비용은 정수로 정확히 계산됩니다. 순서에 따라 비용이 수십~수백 배
달라지고, 최적 순서를 찾는 것은 NP-hard입니다. N ≤ 10이면 subset DP(O(3^N))로 최적해를 구할 수 있어서 optimality gap을 정확히 잴 수 있습니다.

### 1.2 지표

- **gap (bits)** = 평균 log2(C_agent / C_optimal). 0이면 항상 최적입니다. 1 bit = 최적해의 2배 비용입니다.
- **beats greedy % / worse than greedy %**: 인스턴스 단위로 greedy보다 싸거나 비싼 비율입니다.
- **valid %**: 모델이 끝까지 합법적인 행동을 낸 에피소드 비율입니다.

### 1.3 평가 규칙 (처음부터 끝까지 바꾸지 않음)

| 규칙 | 내용 |
|---|---|
| 벤치마크 | 시드 1001/1002/1003, suite당 200개, `data/bench_*_200.json`에 고정 |
| invalid 처리 | 파싱 실패/불법 행동 시 에피소드를 invalid로 표시하고, 나머지를 greedy로 완성해 비용을 매김 |
| 체크포인트 선택 | `val` suite(시드 999, 100개) greedy-decode gap이 가장 낮은 것 |
| best-of-K | temperature 1.0, K=8, 비용이 가장 낮은 valid 에피소드 선택 |
| 검증 | 모든 LLM 경로를 numpy로 실제 실행해 통짜 einsum과 수치 비교 (`verify.py`) |

invalid를 greedy로 완성하기 때문에, 형식을 전혀 못 맞추는 모델도 greedy 근처의 비용이 나옵니다. 그래서 모든 표는 `valid %`와 함께 읽어야 합니다.

---

## 2. 기본 구현

### 2.1 환경 (`env.py`)

- 인덱스 집합을 **비트마스크 정수**로 저장합니다. 축약 결과 = 두 마스크의 XOR(공유 인덱스는 합산되어 사라짐), 스텝 비용의 log2 = 두 마스크 OR의 log2 크기 합.
- 새 텐서는 SSA 방식으로 새 id를 받습니다(`T5`, `T6`, ...).
- 합법 행동 = 인덱스를 공유하는 쌍. 공유하는 쌍이 없으면(분리된 네트워크) 모든 쌍.
- `render()`는 상태를 짧은 텍스트로 바꿉니다. 상태가 Markov라 대화 히스토리 없이 매 스텝 현재 상태만 프롬프트로 줍니다.

### 2.2 정책 (`policy.py`)

- 시스템 프롬프트 + 렌더링된 상태 → 모델은 `i-j` 형식 문자열 하나만 출력합니다.
- `sample()`: no-grad 배치 샘플링. 프롬프트 길이로 정렬해 버킷팅하고, **왼쪽 패딩**으로 마지막 위치가 항상 실제 토큰이 되게 한 뒤
  KV cache로 최대 8토큰을 생성합니다. 생성한 행동의 log-prob(behaviour policy)를 기록합니다.
- `score()`: 주어진 (프롬프트, 행동 토큰)의 미분 가능한 log-prob과 토큰 엔트로피. **LM head를 행동 토큰 위치에만 적용**해서
  (batch × seq × vocab) logits를 만들지 않습니다. 0.5B 모델의 vocab이 15만이라 이것이 메모리의 핵심입니다.
- CUDA에서는 bf16 autocast, 가중치는 fp32 master.

### 2.3 롤아웃 (`rollout.py`)

- 여러 에피소드를 lock-step으로 진행해 매 스텝 LLM 호출을 배치로 묶습니다.
- 선택지가 하나뿐인 상태는 환경이 자동으로 진행합니다(모델에게 보여주지 않음).
- 보상 = log2(C_greedy) − log2(C_agent), ±4로 clip, invalid는 −4.

### 2.4 SFT (`sft.py`)

greedy(스텝 비용 최소, 동점은 결과 크기로) teacher를 behaviour cloning합니다. 3,000개 인스턴스에서 선택지가 2개 이상인 상태만 모아
13,396개 (상태, 행동) 쌍, batch 32, 600 step, lr 2e-4, cosine 스케줄입니다.

### 2.5 GRPO (`grpo.py`)

iteration마다 새 인스턴스 B=32개 × 롤아웃 G=8개.
- advantage = 보상 − 그룹 평균(critic 없음), 배치 전체 std로 정규화(`--adv-norm global`).
- 에피소드 안의 모든 결정이 같은 advantage를 공유(Monte-Carlo, γ=1).
- PPO-clip(0.2), 2 epoch, 기록한 behaviour log-prob으로 importance ratio.
- self-imitation(SIL): 그룹 최고 롤아웃이 greedy를 0.05 bit 이상 이기면 elite buffer에 넣고 CE loss로 재학습.
- 그룹 내 보상이 모두 같으면 advantage가 0이므로 학습 배치에서 제외.

---

## 3. 첫 번째 시도: 원래 설계 그대로 (실패)

### 3.1 환경 구성

| 단계 | 내용 | 문제와 해결 |
|---|---|---|
| venv | `uv venv --python 3.11` → 3.11.13 | - |
| torch | `--index-url https://download.pytorch.org/whl/cu128` | 다운로드 타임아웃 → `UV_HTTP_TIMEOUT=600`으로 재시도해 해결. 드라이버가 CUDA 12.8까지라 cu128 선택 |
| 설치 | `pip install -e .` | `torch.cuda.is_available()` = True 확인 |
| 테스트 | `pytest -q` | 11개 통과 |

### 3.2 SFT

| 설정 | val gap | valid | 비고 |
|---|---|---|---|
| 600 step (기본) | 0.682 | 100% | greedy는 0.587. greedy보다 나쁜 비율 18% |
| 1200 step | 0.738 | 100% | 오히려 나빠짐 → 600 step 어댑터를 val로 선택 |

형식은 완벽하게 배웠지만(valid 100%) greedy를 완전히 모방하지는 못했습니다. 이유는 나중에 밝혀집니다(5.1절).

### 3.3 첫 번째 버그: GPU 메모리 초과로 10배 느려짐

**증상.** RL probe(20 iteration)에서 iteration 하나가 27초였다가 iteration 7에서 255초가 됐습니다.

**진단.** 진단용 스크립트로 업데이트 단계의 메모리를 쟀습니다.
- `torch.cuda.max_memory_allocated()` 피크 26.7GB(3090은 24GB).
- 프로세스별 GPU 카운터에서 4.8GB가 공유 시스템 메모리로 넘어간 것을 확인.

원인: GRPO 업데이트가 미니배치 32개 PPO 그래프와 SIL 32개 그래프를 한꺼번에 forward해서 activation을 동시에 들고 있었습니다.
Linux라면 OOM으로 바로 죽었겠지만, **Windows WDDM 드라이버는 VRAM이 넘치면 OOM 대신 시스템 RAM으로 조용히 넘기는 "sysmem fallback"** 을 해서
에러 없이 PCIe 너머의 메모리를 쓰느라 느려진 것입니다.

**수정 (커밋 `cdac511`, 결과와 분리).** micro-batch gradient accumulation을 넣었습니다.

```python
for m in range(0, len(mb), args.micro_batch_size):        # 기본 8
    part = mb[m:m + args.micro_batch_size]
    w = len(part) / len(mb)                               # 미니배치 평균과 같아지도록 가중
    lp, ent = policy.score([b[0] for b in part], [b[1] for b in part], args.temperature)
    ...
    (w * (pg - args.ent_coef * ent.mean())).backward()    # activation을 바로 해제
for m in range(0, len(sb), args.micro_batch_size):        # SIL도 같은 방식
    ...
clip_grad_norm_(...); opt.step(); opt.zero_grad()
```

손실의 값과 gradient는 수학적으로 같고(가중 평균), 피크만 약 6GB로 줄었습니다. SFT에도 같은 방식을 넣었고, iteration마다
`gpu_peak_gb`를 로그에 남겨 이후에도 확인할 수 있게 했습니다.

**함께 확인한 것.** approx-KL이 크게 나와서 샘플링 때 기록한 log-prob과 `score()`가 다시 계산한 log-prob이 다른지(bf16, 패딩 방향 차이 등) 확인했습니다.
평균 |차이|가 0.005라 문제가 아니었고, KL이 큰 것은 실제 업데이트가 컸기 때문이었습니다.

### 3.4 RL 하이퍼파라미터 탐색

| 시도 | 관찰 | 조치 |
|---|---|---|
| lr 3e-5(기본), T 1.0, 20 iter probe | approx-KL이 iteration 10 이후 0.12~0.48, val 0.751 → 0.714 | lr 감소 |
| lr 1e-5, T 1.0 | iteration 30에 엔트로피 0.02, 학습 샘플 848 → 24개(그룹 내 롤아웃이 다 같아서 advantage 0), val 0.733 | 30 iter에서 중단, temperature 상향 |
| lr 1e-5, T 1.3 | KL 0.065 이상 지속, val 0.682 → 0.815 → 0.828 | 40 iter에서 중단, lr 재감소 |
| **lr 3e-6, T 1.3** | KL 중앙값 0.019, 300 iter 완주 | 최종 설정 |

중간에 생긴 사소한 버그: `run_all.sh`에 temperature 변수 이름을 `TEMP`로 지었더니 **Windows의 `TEMP` 환경변수(임시 폴더 경로)** 와 충돌해
`--temperature`에 경로가 들어갔습니다. `RL_TEMPERATURE`로 바꿔 해결했습니다.

### 3.5 첫 번째 시도의 결과

300 iteration × 3개 run(PPO+SIL, PPO, REINFORCE), 총 4.8시간.

| suite | greedy | SFT | RL (PPO+SIL) | SFT·RL beats / worse than greedy | valid |
|---|---|---|---|---|---|
| in_dist | **0.660** | 0.774 | 0.774 | 0.0% / 29.0% | 100% |
| ood_size | **1.224** | 1.408 | 1.408 | 3.5% / 40.5% | 100% |
| ood_topology | **0.762** | 0.952 | 0.952 | 1.0% / 30.5% | 100% |

| run | val 최고 (iteration) | 테스트 gap |
|---|---|---|
| PPO + SIL | 0.682 (0 = SFT) | SFT와 동일 |
| PPO | 0.676 (120) | 0.788 / 1.389 / 1.028 |
| REINFORCE | 0.682 (0 = SFT) | SFT와 동일 |

RL은 greedy를 넘지 못했고 SFT 시작점보다도 나아지지 않았습니다. 두 run은 val 최고가 iteration 0이라 저장된 best 어댑터가 SFT와 같았습니다.

### 3.6 첫 번째 시도의 원인 분석

1. **학습이 샘플링 실수를 줄이는 데 그침.** 샘플 보상은 −0.35 → −0.12 bit로 올랐지만 엔트로피도 0.10 → 0.03으로 떨어졌습니다.
   greedy를 이긴 롤아웃은 내내 1~3%였습니다. 분포를 뾰족하게 만들어 "temperature 때문에 생기는 실수"를 없앤 것이지, 더 좋은 계획을 배운 것이 아닙니다.
2. **업데이트 코드는 정상.** 고정된 32개 인스턴스만 반복 학습시키자 greedy-decode 보상이 3 iteration 만에 −0.27 → +0.11 bit로
   greedy를 넘었습니다. 업데이트 후 Σ A·Δlogp > 0도 매번 확인했습니다. 즉 버그가 아니라, 새 인스턴스에서 드물게 나오는 좋은 롤아웃으로부터
   일반화되는 규칙을 배우지 못한 것입니다.
3. **SFT가 teacher를 모방하지 못한 원인 추정.** val에서 greedy 결정의 21%가 "최소 스텝 비용 동점"이었고, 인스턴스의 58%가 동점을 1개 이상 포함했습니다.
   greedy는 동점을 결과 텐서 크기로 깨는데, 그 정보가 프롬프트에 없었습니다.

여기까지 결과를 README에 "실패"로 기록하고 커밋했습니다(`9e1aade`).

---

## 4. 두 번째 시도의 방향

첫 번째 분석에서 두 가지 가설이 나왔습니다.
- (가) SFT 모방 오류는 프롬프트에 정보가 빠져서다 → 정보를 넣으면 SFT ≈ greedy가 될 것.
- (나) RL이 안 되는 것은 좋은 계획이 탐색되지 않아서다 → 탐색을 바꾸면 신호가 생길 것.

규칙: 평가 설정은 건드리지 않고, 모든 판단은 val과 학습 로그로만 합니다.

---

## 5. 두 번째 시도: 구현과 시행착오

### 5.1 프롬프트에 결과 텐서 크기 추가 (커밋 `84e595d`)

`render()`의 `pairs` 줄을 바꿨습니다.

```python
# 변경 전:  pairs 0-1:10 0-2:12 ...
# 변경 후:  pairs 0-1:10>4 0-2:12>10 ...   (c = log2 스텝 비용, r = log2 결과 텐서 크기)
lines.append("pairs " + " ".join(
    f"{i}-{j}:{c}>{self.log2w(self.live[i] ^ self.live[j])}"
    for i, j, c in self.legal_actions()))
```

시스템 프롬프트에도 `i-j:c>r` 형식 설명을 추가했고, 렌더링 단위 테스트의 기댓값을 갱신했습니다.

결과 텐서 크기는 상태에서 바로 계산되는 정보이고 greedy-size 휴리스틱도 쓰는 값입니다. 평가 방법이 아니라 모델 입력(관측)을 바꾼 것입니다.

**SFT 재학습 (설정 동일, 600 step, 7분):**

| | val gap | greedy보다 나쁜 비율 |
|---|---|---|
| greedy | 0.587 | - |
| SFT (기존 프롬프트) | 0.682 | 18% |
| **SFT v2 (새 프롬프트)** | **0.597** | **3%** |

가설 (가)가 맞았습니다. 다만 SFT 최종 loss가 0.0014로, 정책이 거의 결정론적이 됐습니다. 이것이 다음 단계의 문제가 됩니다.

### 5.2 시행착오: 샘플링 기반 expert iteration (1 round 만에 중단)

GRPO가 실패한 이유를 "양의 신호가 희소해서"로 보고, 찾은 좋은 계획을 직접 증류하는 방법을 먼저 시도했습니다.
- 인스턴스 256개 × temperature 1.0 샘플 16개
- 인스턴스마다 가장 싼 계획을 고르고(greedy 계획도 후보에 포함), 그 결정들을 CE로 학습

**round 1 결과:** best-of-16이 greedy를 이긴 인스턴스는 **1%**, val은 0.597 → 0.626으로 나빠졌습니다.
정책이 거의 결정론적이라 16개를 샘플해도 같은 계획만 나왔습니다. 증류할 "더 좋은 계획"이 애초에 탐색되지 않았습니다.

### 5.3 진단: 오프라인으로 탐색 방식 비교

GPU를 쓰지 않고 CPU에서 빠르게 확인했습니다. LLM 대신 greedy 휴리스틱을 "기본 정책"으로 놓고,
학습 분포의 새 인스턴스 300개에서 각 탐색 방식이 기본 정책보다 나은 계획을 찾는 비율을 쟀습니다.

| 탐색 방식 | 기본 정책보다 나은 인스턴스 | 평균 개선 |
|---|---|---|
| softmin 샘플링 T=0.5, best-of-16 | 28% | 0.18 bit |
| softmin 샘플링 T=1.0, best-of-16 | 41% | 0.30 bit |
| softmin 샘플링 T=2.0, best-of-16 | 48% | 0.41 bit |
| **결정 1개만 다른 수로 분기 + 나머지는 기본 정책으로 완주** | **54%** | **0.43 bit** |

분기 탐색이 결정론적이고(같은 계획을 반복하지 않음), 탐색량이 결정 수 × 선택지 수로 정해지며, 개선 폭도 가장 컸습니다.
이것은 Bertsekas의 **rollout 알고리즘**, 즉 기본 정책에 대한 policy improvement 한 단계입니다. 이론적으로 기본 정책보다 나빠지지 않는 것이 보장됩니다.

### 5.4 구현: approximate policy iteration (`expit.py`, 커밋 `9c95d27`)

**롤아웃 확장.** `run_episodes`가 에피소드 중간 상태에서 시작할 수 있도록 `envs` 인자를 추가했습니다(입력 env는 복사해서 쓰고,
반환되는 에피소드의 비용과 경로에는 분기 전 prefix가 포함됨).

```python
def run_episodes(policy, nets, temperature=1.0, greedy=False, batch_size=64, envs=None):
    envs = [ContractionEnv(n) for n in nets] if envs is None else [e.clone() for e in envs]
    ...
```

**후보 수집 (round마다):**

```python
def collect_candidates(policy, nets, args):
    base = run_episodes(policy, nets, greedy=True)           # 1. 정책 자신의 계획
    starts, owner = [], []
    for b, (net, e) in enumerate(zip(nets, base)):
        env = ContractionEnv(net)
        for i, j in e.path:                                  # 2. 계획의 각 결정에서
            legal = env.legal_actions()
            if len(legal) > 1:
                for a, c, _ in legal:
                    if (a, c) != (i, j):                     #    다른 합법 행동으로 분기
                        br = env.clone(); br.step(a, c)
                        starts.append(br); owner.append(b)
            env.step(i, j)
    branch = run_episodes(policy, [nets[b] for b in owner],  # 3. 분기 이후는 정책이 greedy decode로 완주
                          greedy=True, envs=starts)
    return base + branch, list(range(len(nets))) + owner
```

**선택과 증류:**
- 인스턴스마다 후보 중 **환경 비용이 가장 낮은 valid 계획**을 고릅니다. 기본 계획이 후보에 있으므로 고른 계획은 정책보다 나쁠 수 없습니다.
- 그 계획을 처음부터 다시 재생하면서 선택지가 2개 이상인 결정마다 (프롬프트, 행동 토큰)을 만들고 CE loss로 학습합니다.
- `--keep-unimproved`: 개선이 없었던 인스턴스의 계획(= 정책 자신의 계획)도 학습 데이터에 넣어 정책이 엉뚱하게 흘러가지 않도록 고정점 역할을 하게 했습니다.
- 최근 3 round의 데이터를 replay pool로 섞고, 이번 round 데이터 크기의 2배(2 epoch)만큼 step을 돌립니다. lr 1e-4, batch 32, micro-batch 8.
- round마다 `val`로 평가하고 최고 round를 `best`로 저장합니다.

**greedy 휴리스틱의 역할.** 이 단계에서는 후보로도 학습 목표로도 쓰지 않고, 로그에 비교용 보상을 기록하는 데만 씁니다.
5.2의 시도에서는 greedy 계획을 후보에 넣었는데, 이번에는 뺐습니다. 그래서 greedy를 넘는 개선은 모두 정책 자신의 탐색과 환경 비용에서 나온 것입니다.

**스모크 테스트** (인스턴스 16개, 1 round): 후보 266개, 62%의 인스턴스에서 정책보다 나은 계획(평균 +1.25 bit). 정상 동작을 확인하고 본 실행으로 넘어갔습니다.

### 5.5 본 실행과 연장

설정: 인스턴스 256개/round, 25 round, lr 1e-4, 2 epoch, `--keep-unimproved`. round당 후보 약 4,200개, 약 130초.

| round | val gap | val beats / worse than greedy | 탐색이 개선한 인스턴스 | 정책 greedy-decode 학습 보상 |
|---|---|---|---|---|
| 0 (SFT v2) | 0.597 | 0% / 3% | - | - |
| 1 | 0.432 | 25% / 10% | 57% | 0.00 |
| 3 | 0.318 | 33% / 13% | 52% | +0.16 |
| 8 | 0.291 | 44% / 11% | 52% | +0.23 |
| 12 | 0.229 | 45% / 11% | 45% | +0.31 |
| 19 | 0.190 | 47% / 13% | - | - |
| 25 | 0.170 | 46% / 16% | 39% | +0.18 |

round 1부터 val에서 greedy(0.587)를 넘었습니다. round 25가 그때까지의 최고여서 아직 개선 중이라고 보고 **25 round를 더 연장**했습니다
(`--init runs/expit/last --seed 1`: 같은 인스턴스를 다시 뽑지 않도록 시드를 바꾸고, optimizer와 replay는 새로 시작).
연장 run의 val은 0.143~0.307 사이를 오갔고, **round 47(연장 22번째)에서 0.143**으로 최고였습니다. 이것을 최종 체크포인트로 썼습니다.

### 5.6 Ablation 두 개

효과가 "분기 탐색" 때문인지 "증류 업데이트" 때문인지 분리하려고 같은 SFT v2에서 두 run을 더 돌렸습니다.

- **A. 샘플링 탐색 + 같은 증류** (`--no-branch --k 16 --temperature 1.0`, 10 round): val 0.597 → 최고 0.580(round 8), 0.58~0.78 사이에서 흔들림.
  탐색이 정책보다 나은 계획을 찾은 인스턴스는 round 1에 0.4%, 10 round 동안 최대 17%였습니다(분기 탐색은 39~57%).
- **B. GRPO (PPO+SIL)**, 첫 번째 시도의 최종 설정(lr 3e-6, T 1.3, 300 iter): val 최고가 iteration 0(= SFT), 이후 0.62~0.72로 나빠짐.
  iteration당 학습 샘플이 중앙값 172개(0~560)로 신호가 거의 없었고, greedy를 이긴 롤아웃은 초반 50 iteration 평균 1.6%, 마지막 50 iteration 11%였습니다.
  elite buffer는 최종 3,541 스텝까지 커졌고, val이 나빠진 것은 주로 그 후반부였습니다.

### 5.7 실행 중 문제와 처리

**GPU 공유 구간.** 메인 run을 연장하면서 실행 순서를 바꾸는 과정에서, 이전 순서로 예약돼 있던 ablation run이 종료되지 않고 남았습니다.
그 결과 약 25분 동안 샘플링 ablation과 GRPO v2가 메인 연장 run과 같은 GPU에서 함께 돌았습니다(round당 130초 → 280초).
두 run은 종료하고 출력 디렉터리를 지운 뒤 처음부터 다시 실행했습니다. 메인 연장 run은 그동안 느려졌을 뿐 계산은 동일합니다.

**학습 곡선 색 버그.** 여러 run을 한 그림에 그릴 때, 어떤 run에 없는 지표(policy iteration에는 엔트로피가 없음)가 있으면 matplotlib의
색 순환이 축마다 밀려서 다른 run이 같은 색으로 그려졌습니다. run마다 색을 `C{n}`으로 고정했습니다. 같은 커밋에서 연장 run을
`runs/expit+runs/expit_cont`처럼 이어 붙이는 기능과, 방법 간 비교를 위해 x축을 학습 시간으로 바꾸는 `--x time` 옵션을 추가했습니다(`958f3ea`).

---

## 6. 최종 결과

### 6.1 요약 (greedy decode, 테스트 suite, 각 200개)

| suite | optimal | greedy (teacher) | SFT v2 | **RL: policy iteration** | RL beats / worse than greedy | RL valid | GRPO v2 |
|---|---|---|---|---|---|---|---|
| in_dist (N=5–8) | 0 | 0.660 | 0.661 | **0.201** | 50.5% / 16.0% | 100% | 0.661 (= SFT) |
| ood_size (N=9–10) | 0 | 1.224 | 1.248 | **0.372** | 72.0% / 17.0% | 100% | 1.248 (= SFT) |
| ood_topology (ladder) | 0 | 0.762 | 0.794 | **0.446** | 56.0% / 18.5% | 100% | 0.794 (= SFT) |

비용 배수로 보면(최적해 대비 기하평균) in_dist는 greedy 1.58배 → RL 1.15배, ood_size는 2.34배 → 1.29배, ood_topology는 1.70배 → 1.36배입니다.
최적해를 그대로 찾는 비율은 in_dist 30.5% → 51.0%, ood_size 12.0% → 32.0%, ood_topology 18.5% → 32.5%입니다.

### 6.2 best-of-8 (같은 K의 random best-of-8과 비교)

| suite | random best-of-8 | SFT best-of-8 | 샘플링 ablation best-of-8 | **RL best-of-8** | RL best-of-8 최적 비율 |
|---|---|---|---|---|---|
| in_dist | 1.009 | 0.658 | 0.552 | **0.062** | 75.5% |
| ood_size | 1.893 | 1.231 | 0.928 | **0.133** | 47.5% |
| ood_topology | 2.532 | 0.780 | 0.596 | **0.151** | 50.5% |

best-of-8에서 샘플된 에피소드의 valid 비율은 RL 정책이 97~99%로 SFT(99.6% 이상)보다 약간 낮습니다. 선택된 결과는 모두 valid입니다.

### 6.3 base 모델 주의

튜닝 전 base 모델은 세 suite 모두 valid 0%입니다. `base best-of-8`이 0.591 / 1.055 / 0.565로 greedy보다 좋아 보이지만,
이것은 8개 모두 invalid인 에피소드("무작위에 가까운 앞부분 몇 수 + greedy 완성") 중 가장 싼 것을 고른 결과입니다.
base의 계획 능력이 아니라 greedy fallback에 탐색을 얹은 효과이므로 결과로 인정하면 안 됩니다.

### 6.4 Ablation 요약

| run | 탐색 | 업데이트 | val 최고 | 테스트 greedy-decode gap | 학습 시간 |
|---|---|---|---|---|---|
| **policy iteration** | 결정마다 분기 + 정책 완주 | CE 증류 | **0.143** | **0.201 / 0.372 / 0.446** | 2.2 h (50 round) |
| 샘플링 + 증류 | T=1.0 샘플 16개 | CE 증류 | 0.580 | 0.668 / 1.305 / 0.824 | 0.5 h (10 round) |
| GRPO (PPO+SIL) | T=1.3 샘플 8개 | PPO-clip + SIL | 0.597 (= SFT) | 0.661 / 1.248 / 0.794 | 2.2 h (300 iter) |

### 6.5 학습 곡선

`results/curves.png` (x축 = 학습 시간). policy iteration의 val gap은 첫 0.5시간에 0.6 → 0.3으로 빠르게 내려간 뒤 0.15~0.3에서 천천히 내려갑니다.
GRPO와 샘플링 ablation은 시작점 근처나 그보다 위에서 머뭅니다.

---

## 7. 해석

### 7.1 병목은 업데이트 알고리즘이 아니라 탐색이었다

증류(CE)라는 같은 업데이트를 써도 탐색을 샘플링으로 바꾸면 greedy를 넘지 못했습니다(ablation A). 반대로 GRPO의 업데이트 자체는
고정 인스턴스에서 잘 작동했습니다(3.6절). 두 결과를 합치면, 학습 신호가 될 "더 좋은 계획"을 얼마나 자주 찾느냐가 결정적이었습니다.

SFT가 teacher를 잘 모방할수록 정책은 결정론적이 되고(loss 0.0014), temperature 샘플링은 같은 계획만 반복합니다.
temperature를 올리면 다양성은 생기지만 대부분 나쁜 쪽으로 흩어집니다. 분기 탐색은 이 문제를 구조적으로 피합니다:
- 한 결정만 바꾸고 나머지는 현재 정책의 최선을 따르므로, 후보가 "정책 근처의 의미 있는 변형"입니다.
- 같은 후보가 반복되지 않고, 탐색량이 결정 수 × 선택지 수로 정해집니다.
- 기본 계획이 후보에 있으므로 학습 목표가 정책보다 나쁠 수 없습니다(policy improvement 보장).

### 7.2 정책은 무엇을 배웠나

학습 인스턴스에서 분기 탐색이 정책보다 나은 계획을 찾는 비율은 57% → 약 40%로 줄었습니다. 탐색으로 찾던 개선을 정책이
greedy decode만으로 내기 시작했다는 뜻이고, 학습 인스턴스에서 정책의 greedy-decode 보상은 0 → +0.3~0.4 bit가 되었습니다.
테스트에서 이 개선이 그대로 나타났으므로 외운 것이 아니라 일반화된 것입니다.

**OOD 일반화.** 학습은 N=5–8, chain/ring/tree/sparse만 썼는데, 더 큰 네트워크(N=9–10)와 처음 보는 ladder 토폴로지에서도 greedy를 넘었습니다.
ood_size에서 greedy보다 나은 비율(72%)이 in_dist(50.5%)보다 높은데, 큰 네트워크일수록 greedy의 근시안적 선택이 누적되어
greedy 자체의 gap이 크기(1.224) 때문으로 보입니다(추정). greedy가 최적인 인스턴스 비율 자체가 낮아 개선 여지가 더 큽니다.

**남은 약점.** 인스턴스의 16~18.5%는 여전히 greedy보다 비쌉니다. SFT v2는 greedy보다 나쁜 비율이 0.5~4.5%였으므로, RL이
평균을 크게 올리는 대신 일부 인스턴스에서는 greedy가 하던 좋은 선택을 잃었습니다. best-of-8에서는 이 비율이 5.5~8%로 줄어,
정책의 상위 몇 개 후보 안에는 대부분 좋은 계획이 있습니다.

### 7.3 왜 GRPO는 이번에도 안 됐나

SFT v2에서 시작한 GRPO는 오히려 첫 번째 시도보다 신호가 적었습니다. SFT v2가 더 결정론적이라 그룹 8개 롤아웃이 대부분 같고,
advantage가 0인 그룹이 많아 iteration당 학습 샘플이 중앙값 172개였습니다. 후반에 greedy를 이긴 롤아웃이 11%까지 늘었지만
그때는 elite buffer(3,500 스텝 이상)의 self-imitation이 정책을 굳히면서 val이 나빠졌습니다. 에피소드 전체가 하나의 advantage를 공유해서,
차이를 만든 한 번의 결정이 나머지 결정에 묻히는 credit assignment 문제도 있습니다. 분기 탐색은 사실상 결정 단위 비교라 이 문제가 없습니다.

### 7.4 이 결과를 믿을 수 있는 이유와 한계

믿을 수 있는 이유:
- 평가 규칙(시드, 크기, invalid 처리, best-of-K 설정)을 바꾸지 않았고, 테스트 suite로 아무것도 고르지 않았습니다.
- 개선 폭(greedy 대비 0.32~0.85 bit)이 val의 round 간 흔들림보다 훨씬 큽니다.
- 세 suite 모두, 두 OOD 조건 포함해서 같은 방향입니다.
- 모든 경로가 numpy 실행으로 수치 검증됐고, valid 100%라 greedy fallback이 섞이지 않았습니다.

한계:
- 단일 시드입니다. val이 round마다 크게 흔들려(후반 0.143~0.307) "val 최고 round"를 고르는 것 자체에 낙관적 편향이 있습니다.
- 분기 탐색은 round당 약 4,200 에피소드로 GRPO(iteration당 256)보다 업데이트당 탐색 비용이 큽니다. ablation 비교는 같은 학습 시간(약 2.2시간) 기준입니다.
- 샘플링 ablation은 10 round만 돌렸습니다(main은 50). 같은 10 round 시점의 main val은 0.312였습니다.
- 비용은 FLOP 모델이고 실제 하드웨어 실행 시간이 아닙니다.

---

## 8. 커밋과 학습 시간

| 커밋 | 내용 | 종류 |
|---|---|---|
| `cdac511` | GPU 메모리 초과 수정 (gradient accumulation) | 버그 수정 |
| `9e1aade` | 첫 번째 시도 결과 (실패 기록) | 결과 |
| `84e595d` | 프롬프트에 결과 텐서 크기 추가 | 코드 |
| `9c95d27` | approximate policy iteration (`expit.py`), 롤아웃 시작 상태 옵션 | 코드 |
| `958f3ea` | 파이프라인(`run_all.sh`) 재구성, plot 개선 | 코드 |
| `f4d6d0d` | 두 번째 시도 결과, README | 결과 |

| 단계 | 시간 |
|---|---|
| 첫 번째 시도 RL 3종 (PPO+SIL, PPO, REINFORCE, 각 300 iter) | 4.8시간 |
| SFT v2 | 7분 |
| 메인 policy iteration (25 + 25 round) | 2.2시간 (약 25분은 다른 run과 GPU 공유로 느려짐) |
| 샘플링 ablation | 0.5시간 |
| GRPO v2 ablation | 2.2시간 |
| 벤치마크 (5개 정책 × 3 suite × greedy/best-of-8) | 22분 |

## 9. 재현

```bash
uv venv --python 3.11 && source .venv/Scripts/activate        # Windows Git Bash
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install -e .
pytest -q
bash scripts/run_all.sh     # SFT v2 -> policy iteration 25+25 -> ablation 2개 -> 벤치마크 -> 곡선
```

## 10. 다음에 해볼 것

- 다중 시드와 더 큰 val(현재 100개)로 체크포인트 선택 노이즈 줄이기.
- 분기 깊이 2 이상, 또는 학습된 value로 분기 후보를 고르는 탐색(MCTS 계열).
- policy iteration으로 학습한 정책에서 GRPO를 이어 붙여, 탐색이 살아 있는 정책에서는 GRPO 신호가 생기는지 확인.
- greedy보다 나빠진 16~18.5% 인스턴스의 패턴 분석.
- 더 큰 N(oracle 없이 평가), 메모리 제약을 포함한 보상, 실제 실행 시간 기반 보상.
