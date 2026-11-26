# TCRL — 텐서 축약 계획 LLM 에이전트의 RL post-training

작은 LLM(Qwen2.5-0.5B + LoRA)을 **검증 가능한 보상(verifiable reward)** 으로 강화학습시켜,
텐서 네트워크의 축약 순서(contraction path)를 계획하는 multi-step 에이전트로 만드는 프로젝트입니다.

- **문제**: N개 텐서를 어떤 순서로 pairwise 축약할지 결정 (NP-hard, 순서에 따라 비용이 수십~수백 배 차이). 텐서 컴파일러/einsum 최적화의 핵심 하위 문제입니다.
- **핵심 질문**: 값싼 휴리스틱(greedy)을 SFT로 모방한 LLM이, oracle 없이 **실행 결과만으로** RL을 통해 teacher를 넘어설 수 있는가?
- **RL 구현**: TRL 등 라이브러리 없이 multi-step GRPO(PPO-clip surrogate, group baseline, self-imitation)를 직접 구현했습니다.

> **결론부터: 이번 실행에서 RL은 greedy teacher를 넘지 못했고, SFT 시작점보다도 나아지지 않았습니다.**
> RL 3종(PPO+SIL / PPO / REINFORCE) 중 두 개는 val 기준 최고 체크포인트가 RL 시작 시점(= SFT)이었습니다.
> 학습 중 샘플 정책의 보상은 올랐지만, 그 개선은 샘플링 실수를 줄이는 데 그쳤고 greedy decode 정책은 좋아지지 않았습니다.
> 아래 [결과](#결과)에 수치, 시도한 하이퍼파라미터, 원인 분석을 그대로 기록했습니다.

## 결과

RTX 3090 24GB(Windows 10, torch 2.11.0+cu128, transformers 5.24.1) 1대, 단일 시드입니다.
벤치마크는 suite당 200개 고정 인스턴스, 체크포인트 선택은 `val` suite(100개)로만 했습니다.
LLM이 낸 모든 경로는 `verify.py`로 수치 검증했고 모두 통과했습니다(`results/eval.json`의 `numerically_verified` = 1.0).

### 요약 (greedy decode)

| suite | greedy (teacher) gap | SFT gap | RL (PPO+SIL) gap | SFT·RL beats greedy % | SFT·RL worse than greedy % | valid % |
|---|---|---|---|---|---|---|
| `in_dist` | **0.660** | 0.774 | 0.774 | 0.0 | 29.0 | 100 |
| `ood_size` | **1.224** | 1.408 | 1.408 | 3.5 | 40.5 | 100 |
| `ood_topology` | **0.762** | 0.952 | 0.952 | 1.0 | 30.5 | 100 |

gap = 최적해(DP) 대비 평균 log2 비용 비율(bit, 낮을수록 좋음). RL(PPO+SIL)의 val 최고 체크포인트가 iteration 0이었기 때문에
`runs/rl/best`는 SFT 어댑터와 바이트 단위로 같고, 그래서 SFT와 RL 행이 똑같습니다.

### 전체 표 (`results/eval.md`)

읽는 법:
- **`valid %` 열과 함께 읽어야 합니다.** invalid 에피소드는 나머지를 greedy로 완성해 비용을 매기므로(guardrail), 형식을 못 맞추는 모델은
  비용이 greedy와 비슷하게 나옵니다. `base`(튜닝 전 Qwen2.5-0.5B-Instruct)는 세 suite 모두 **valid 0%** 이고, gap이 greedy와 비슷한 것은
  base가 계획을 잘해서가 아니라 greedy fallback의 비용입니다.
- `best-of-8`은 temperature 1.0으로 8개를 샘플링한 뒤 비용 모델(verifier)로 가장 싼 것을 고른 결과이고, 탐색량이 같은 `random best-of-8`과 비교해야 합니다.
- `rl`, `rl_reinforce`의 best 어댑터는 SFT와 같은 가중치입니다. 이 두 행과 `sft` 행의 best-of-8 차이(최대 0.03 bit)는 샘플링 노이즈의 크기로 보면 됩니다.

#### in_dist

| method | gap to optimal (bits) | cost / optimal | optimal % | beats greedy % | worse than greedy % | valid % |
|---|---|---|---|---|---|---|
| optimal (DP oracle) | 0.000 | 1.000x | 100.0 | 69.5 | 0.0 | 100.0 |
| greedy-cost (SFT teacher) | 0.660 | 1.580x | 30.5 | 0.0 | 0.0 | 100.0 |
| greedy-size | 0.788 | 1.727x | 25.0 | 42.0 | 50.0 | 100.0 |
| random | 3.151 | 8.881x | 2.0 | 8.5 | 88.5 | 100.0 |
| random best-of-8 | 1.009 | 2.013x | 16.5 | 30.0 | 56.0 | 100.0 |
| base (greedy decode) | 0.727 | 1.655x | 29.0 | 0.0 | 2.0 | 0.0 |
| base best-of-8 | 0.638 | 1.556x | 32.0 | 3.0 | 0.0 | 0.0 |
| sft (greedy decode) | 0.774 | 1.710x | 22.0 | 0.0 | 29.0 | 100.0 |
| sft best-of-8 | 0.635 | 1.553x | 29.0 | 5.0 | 7.0 | 100.0 |
| rl (greedy decode) | 0.774 | 1.710x | 22.0 | 0.0 | 29.0 | 100.0 |
| rl best-of-8 | 0.655 | 1.575x | 29.0 | 5.0 | 6.0 | 100.0 |
| rl_no_sil (greedy decode) | 0.788 | 1.727x | 23.0 | 2.0 | 30.5 | 100.0 |
| rl_no_sil best-of-8 | 0.740 | 1.670x | 24.0 | 2.5 | 25.5 | 100.0 |
| rl_reinforce (greedy decode) | 0.774 | 1.710x | 22.0 | 0.0 | 29.0 | 100.0 |
| rl_reinforce best-of-8 | 0.652 | 1.572x | 28.5 | 6.5 | 8.5 | 100.0 |

#### ood_size

| method | gap to optimal (bits) | cost / optimal | optimal % | beats greedy % | worse than greedy % | valid % |
|---|---|---|---|---|---|---|
| optimal (DP oracle) | 0.000 | 1.000x | 100.0 | 88.0 | 0.0 | 100.0 |
| greedy-cost (SFT teacher) | 1.224 | 2.336x | 12.0 | 0.0 | 0.0 | 100.0 |
| greedy-size | 1.030 | 2.042x | 6.0 | 55.5 | 44.5 | 100.0 |
| random | 4.604 | 24.327x | 0.0 | 12.0 | 88.0 | 100.0 |
| random best-of-8 | 1.893 | 3.713x | 1.0 | 35.0 | 65.0 | 100.0 |
| base (greedy decode) | 1.219 | 2.329x | 12.0 | 0.5 | 1.0 | 0.0 |
| base best-of-8 | 1.203 | 2.302x | 12.0 | 5.5 | 0.0 | 0.0 |
| sft (greedy decode) | 1.408 | 2.654x | 5.0 | 3.5 | 40.5 | 100.0 |
| sft best-of-8 | 1.165 | 2.242x | 9.0 | 12.0 | 13.0 | 100.0 |
| rl (greedy decode) | 1.408 | 2.654x | 5.0 | 3.5 | 40.5 | 100.0 |
| rl best-of-8 | 1.171 | 2.252x | 10.0 | 10.0 | 14.0 | 100.0 |
| rl_no_sil (greedy decode) | 1.389 | 2.620x | 4.0 | 5.0 | 45.5 | 100.0 |
| rl_no_sil best-of-8 | 1.273 | 2.416x | 6.0 | 7.5 | 37.0 | 100.0 |
| rl_reinforce (greedy decode) | 1.408 | 2.654x | 5.0 | 3.5 | 40.5 | 100.0 |
| rl_reinforce best-of-8 | 1.179 | 2.264x | 9.5 | 7.5 | 12.5 | 100.0 |

#### ood_topology

| method | gap to optimal (bits) | cost / optimal | optimal % | beats greedy % | worse than greedy % | valid % |
|---|---|---|---|---|---|---|
| optimal (DP oracle) | 0.000 | 1.000x | 100.0 | 81.5 | 0.0 | 100.0 |
| greedy-cost (SFT teacher) | 0.762 | 1.695x | 18.5 | 0.0 | 0.0 | 100.0 |
| greedy-size | 1.386 | 2.614x | 10.0 | 37.5 | 60.5 | 100.0 |
| random | 5.847 | 57.560x | 0.5 | 3.0 | 96.5 | 100.0 |
| random best-of-8 | 2.532 | 5.784x | 2.5 | 18.0 | 81.0 | 100.0 |
| base (greedy decode) | 0.764 | 1.699x | 18.5 | 0.0 | 0.5 | 0.0 |
| base best-of-8 | 0.719 | 1.646x | 18.5 | 6.0 | 0.0 | 0.0 |
| sft (greedy decode) | 0.952 | 1.935x | 11.5 | 1.0 | 30.5 | 100.0 |
| sft best-of-8 | 0.788 | 1.727x | 16.0 | 7.5 | 7.0 | 100.0 |
| rl (greedy decode) | 0.952 | 1.935x | 11.5 | 1.0 | 30.5 | 100.0 |
| rl best-of-8 | 0.755 | 1.688x | 18.0 | 7.0 | 7.0 | 100.0 |
| rl_no_sil (greedy decode) | 1.028 | 2.039x | 14.0 | 4.0 | 32.5 | 100.0 |
| rl_no_sil best-of-8 | 0.855 | 1.808x | 14.5 | 6.5 | 22.5 | 100.0 |
| rl_reinforce (greedy decode) | 0.952 | 1.935x | 11.5 | 1.0 | 30.5 | 100.0 |
| rl_reinforce best-of-8 | 0.789 | 1.728x | 17.5 | 6.0 | 8.0 | 100.0 |

### 학습 곡선

![training curves](results/curves.png)

왼쪽부터 val gap(greedy decode), 샘플 보상(greedy 대비 절약 bit, temperature 1.3), greedy를 이긴 롤아웃 비율, 행동 토큰 엔트로피.

### 해석

1. **SFT가 teacher를 완전히 모방하지 못했습니다.** valid는 100%이지만 greedy decode gap이 teacher보다 0.11~0.19 bit 나쁘고,
   인스턴스의 29~41%에서 greedy보다 비쌉니다. val 인스턴스에서 greedy 결정의 21%가 "최소 스텝 비용 동점"이었고(인스턴스의 58%가 동점을 1개 이상 포함),
   greedy는 이 동점을 프롬프트에 없는 결과 텐서 크기로 깹니다. 모방 오류가 주로 여기서 나온다고 추정합니다(검증하지는 않았습니다).
   SFT를 1200 step으로 늘려도 val gap이 0.682 → 0.738로 나아지지 않았습니다.
2. **RL은 greedy decode 정책을 개선하지 못했습니다.** 샘플 보상은 −0.35 → 약 −0.12 bit로 올랐지만(곡선 2번째 패널), 같은 기간 엔트로피가 0.10 → 0.03으로 떨어졌습니다.
   즉 RL이 학습한 것은 "temperature 샘플링에서 나오는 실수를 줄이기"(분포를 뾰족하게)였고, greedy를 이기는 롤아웃은 내내 1~3%에 머물렀습니다.
   val gap은 PPO+SIL에서 0.682 → 0.72 근처로 나빠진 채 유지됐고, PPO와 REINFORCE는 0.68~0.76 사이를 오가며 시작점을 의미 있게 넘지 못했습니다.
3. **버그가 아니라 신호/일반화 문제로 판단한 근거.** 같은 업데이트 코드로 **고정된 32개 인스턴스만** 반복 학습시키면 greedy decode 보상이
   −0.27 → +0.11 bit로 3 iteration 만에 greedy를 넘었습니다(업데이트 후 Σ A·Δlogp > 0도 매 iteration 확인). 업데이트는 맞게 작동하고,
   매 iteration 새로 뽑는 인스턴스에서 greedy를 이기는 드문 롤아웃(1~3%)으로부터 일반화되는 규칙을 배우지 못한 것입니다.
4. **verifier 기반 탐색(best-of-8)은 효과가 있지만, 그 효과는 RL이 아니라 SFT에서 옵니다.** 같은 K=8에서 SFT best-of-8은 `random best-of-8`보다
   크게 낫습니다(in_dist 0.635 vs 1.009, ood_size 1.165 vs 1.893, ood_topology 0.788 vs 2.532). in_dist·ood_size에서는 평균 gap이 greedy보다
   조금 낮지만(0.635 vs 0.660, 1.165 vs 1.224), 인스턴스 단위로는 이기는 비율(5%, 12%)과 지는 비율(7%, 13%)이 비슷하고, ood_topology에서는 greedy보다 나쁩니다(0.788 vs 0.762).
   RL 어댑터의 best-of-8은 SFT보다 좋지 않고, 특히 `rl_no_sil`은 엔트로피가 줄어 샘플 다양성이 떨어지면서 best-of-8이 SFT보다 0.07~0.11 bit 나빠졌습니다.

### Ablation (PPO+SIL vs PPO vs REINFORCE)

세 run 모두 같은 SFT 어댑터, lr 3e-6, temperature 1.3, 300 iteration입니다.

| run | val 최고 (iteration) | val 마지막 (300) | 테스트 greedy decode gap (in_dist / ood_size / ood_topology) | 학습 시간 |
|---|---|---|---|---|
| PPO + SIL (`rl`) | 0.682 (0, = SFT) | 0.724 | 0.774 / 1.408 / 0.952 (= SFT) | 2.1 h |
| PPO (`rl_no_sil`) | 0.676 (120) | 0.696 | 0.788 / 1.389 / 1.028 | 1.6 h |
| REINFORCE (`rl_reinforce`) | 0.682 (0, = SFT) | 0.706 | 0.774 / 1.408 / 0.952 (= SFT) | 1.1 h |

- 셋 다 SFT를 넘지 못했으므로 알고리즘 간 우열을 주장할 근거는 없습니다. val 최고가 시작점과 다른 것은 PPO뿐인데, 그 차이(0.006 bit)는 val 노이즈(±0.02 bit,
  같은 어댑터를 배치 크기만 바꿔 평가했을 때 0.738 vs 0.751)보다 작고, 테스트에서는 ood_size만 SFT보다 0.02 bit 낫고 in_dist·ood_topology는 더 나쁩니다.
- PPO+SIL은 elite buffer가 커질수록(최종 799 스텝) val이 시작점보다 나쁜 0.72 근처에 머물렀고 엔트로피가 가장 낮았습니다. SIL이 탐색으로 찾은 해를
  증류하기보다 정책을 더 빨리 굳힌 것으로 보입니다(추정).
- REINFORCE(1 epoch, clip 없음)는 업데이트가 가장 작아(kl 중앙값 0.001, 상위 10% 0.008; PPO는 0.011, PPO+SIL은 0.019) val 변동도 가장 작았습니다.

### 실행 기록: 고친 버그와 바꾼 하이퍼파라미터

**고친 버그 (별도 커밋 `8d4c8d0`)**
- **GPU 메모리 초과로 RL이 10배 느려짐.** GRPO 업데이트가 미니배치 32개의 PPO 그래프와 SIL 32개의 그래프를 동시에 들고 backward해서
  CUDA 할당 피크가 26.7GB였습니다. Linux라면 OOM이 나지만 Windows 드라이버는 초과분(4.8GB)을 시스템 RAM으로 조용히 넘겨, iteration 하나가
  27초 → 255초가 됐습니다. `--micro-batch-size`(기본 8) gradient accumulation을 넣어 손실·업데이트는 그대로 두고 피크를 약 6GB로 낮췄습니다(SFT에도 동일 적용).
  iteration별 GPU 피크 메모리를 로그에 남기도록 했습니다.

**바꾼 하이퍼파라미터 (모두 `val`과 학습 로그만 보고 결정, `scripts/run_all.sh`에 반영)**

| 시도 | 설정 | 관찰 | 조치 |
|---|---|---|---|
| SFT | `--steps 600` (기본) | val gap 0.682 (greedy 0.587), valid 100% | greedy 수준이 아니어서 step 증가 시도 |
| SFT | `--steps 1200` | val gap 0.738 (악화) | 600 step 어댑터를 val로 선택 |
| RL probe | lr 3e-5 (기본), T 1.0, 20 iter | approx-KL이 iteration 10 이후 0.12~0.48 | README 규칙(kl ≥ 0.05 지속 → lr 감소) |
| RL | lr 1e-5, T 1.0 | iteration 30에 엔트로피 0.02, 학습 샘플 848 → 24개(그룹 내 롤아웃이 모두 같아 advantage 0), val 0.733 | 30 iter에서 중단, README 규칙(best-of-G 0 근처 고정 → temperature 상향) |
| RL | lr 1e-5, T 1.3 | kl 0.065 이상 지속, val 0.815 → 0.828 | 40 iter에서 중단, lr 재감소 |
| **최종** | **lr 3e-6, T 1.3** | PPO+SIL kl 중앙값 0.019(iteration의 16%만 0.05 초과), 300 iter 완주 | ablation 2개에도 동일 적용 |

평가 설정(벤치마크 시드·크기, invalid 처리, best-of-K temperature 1.0, val 기반 체크포인트 선택)은 바꾸지 않았습니다. 중단한 run의 로그는 저장소에 없고(`runs/`는 gitignore),
위 수치는 그 로그에서 옮긴 것입니다.

**소요 시간 (RTX 3090, GPU 86°C에서 열 스로틀링으로 클럭 약 10% 하락 상태)**: SFT 7분(600 step), 최종 RL 3종 4.8시간(2.1 + 1.6 + 1.1h,
뒤로 갈수록 그룹 내 롤아웃이 같아져 학습 샘플이 줄며 빨라짐), 벤치마크 20분. 환경 구성부터 결과 정리까지 시행착오 포함 약 7시간.

### 다음에 시도할 것

- **동점 정보를 프롬프트에 노출**: greedy의 tie-break 기준(결과 텐서 크기)을 `pairs`에 함께 주면 SFT 모방 오류의 주원인으로 추정되는 부분을 제거할 수 있습니다.
- **iteration당 인스턴스 수 증가(B=32 → 128 이상)**: greedy를 이기는 롤아웃이 1~3%뿐이라 iteration당 양의 신호가 거의 없습니다. 고정 인스턴스에서는 학습이 되므로, 신호 대 잡음비가 병목이라고 봅니다.
- **step-level credit assignment**: 에피소드 전체가 같은 advantage를 공유해, 차이를 만든 한 번의 결정이 다른 결정들에 묻힙니다. 분기 지점만 학습하거나 reward-to-go/value baseline을 쓰는 방법.
- **엔트로피 유지**: 세 run 모두 엔트로피가 0.10 → 0.03으로 떨어졌습니다. `--ent-coef`를 올리거나 KL-to-SFT 정규화를 넣어 탐색을 유지하는 방법.
- 다중 시드 반복(현재 단일 시드).

## 구조

```
src/tcrl/
  network.py   텐서 네트워크 인스턴스 + 생성기 (chain / ring / tree / sparse, held-out: ladder)
  env.py       결정적 MDP: 상태=live 텐서 집합, 행동=축약할 쌍, 비용=정확한 정수(FLOP 모델)
  solvers.py   베이스라인: random, greedy 2종, subset DP 최적해(oracle, O(3^n))
  verify.py    실행 기반 검증: 경로를 numpy로 실제 실행해 통짜 einsum과 수치 비교
  policy.py    LLM 정책: 배치 샘플링(행동 log-prob 기록) + 미분 가능한 scoring
  rollout.py   배치 multi-step 롤아웃, 잘못된 행동 처리(guardrail)
  sft.py       Stage 1: greedy teacher behaviour cloning
  grpo.py      Stage 2: GRPO / REINFORCE + self-imitation
  evaluate.py  벤치마크 하네스 (in-dist / OOD 크기 / OOD 토폴로지, optimality gap)
  plot.py      학습 곡선
```

## 설계

**환경 (MDP).** 각 인덱스는 1개(열린 다리) 또는 2개 텐서(본드)에 등장하고 크기는 2의 거듭제곱입니다.
한 스텝의 비용은 두 텐서가 가진 모든 인덱스 크기의 곱이고, 에피소드 비용은 그 합입니다(정수로 정확히 계산).
상태가 Markov이므로 대화 히스토리를 누적하지 않고 **매 스텝 현재 상태만 렌더링한 짧은 프롬프트**를 줍니다
(컨텍스트가 스텝 수에 따라 커지지 않음).

```
dims B:6 C:3 E:6 J:2 N:5 O:4 g:6 n:3 u:1 w:6      <- log2 인덱스 크기
T0 N
T1 Bgw
...
pairs 0-2:16 1-2:28 1-3:18 ...                     <- 합법적인 쌍과 log2 스텝 비용 (비용 모델 = tool)
```
모델은 `1-3` 같은 행동 문자열만 출력합니다. 파싱 실패/불법 행동은 에피소드를 invalid로 종료시키고 페널티를 줍니다.
선택지가 하나뿐인 상태는 환경이 자동 진행합니다.

**보상.** `r = log2(C_greedy) − log2(C_agent)` (±4로 clip, invalid는 −4). 최적해(oracle)를 쓰지 않고
값싼 레퍼런스 대비 개선량만 쓰므로, 최적해를 모르는 실제 문제에도 그대로 적용되는 형태입니다.

**Stage 1 — SFT.** greedy(스텝 비용 최소) teacher의 (상태, 행동) 쌍을 모방합니다. teacher는 일부러 약한 휴리스틱입니다:
`maxdim=6` 설정에서 greedy는 인스턴스의 40~80%에서 최적이 아니고 평균 0.2~0.85 bit(1.15~1.8배) 손해를 봅니다
(200개 인스턴스 × 패밀리별 측정). 이 격차가 RL이 메워야 할 headroom입니다.

**Stage 2 — GRPO.** 매 iteration마다 새 인스턴스 B개 × 롤아웃 G개:
- advantage = 보상 − 그룹 평균 (critic 없음). 기본은 배치 전체 std로 스케일(`--adv-norm global`)해서 그룹 간 개선 크기를 보존, `group`은 원 논문식 그룹별 std.
- 에피소드의 모든 결정이 같은 advantage를 공유 (Monte-Carlo, γ=1).
- PPO clipped surrogate: 샘플링 시 기록한 행동 log-prob으로 importance ratio 계산, 2 epoch.
- 그룹 내 보상이 모두 같으면 advantage가 0이므로 해당 샘플은 학습 배치에서 제외(연산 절약).
- **Self-imitation**: greedy를 margin 이상 이긴 그룹 내 최고 롤아웃을 elite buffer에 넣고 CE loss로 재학습 (탐색으로 찾은 해를 정책에 증류).
- 메모리 절약: LM head를 행동 토큰 위치에만 적용 → (batch × seq × vocab) logits를 만들지 않음.

**평가.** 고정 시드 벤치마크 3종, 모든 인스턴스에 DP 최적해가 있어 optimality gap을 정확히 측정합니다.

| suite | 텐서 수 | 토폴로지 | 목적 |
|---|---|---|---|
| `in_dist` | 5–8 | chain/ring/tree/sparse | 학습 분포 |
| `ood_size` | 9–10 | 동일 | 더 긴 horizon으로 일반화 |
| `ood_topology` | 6–10 | ladder (학습에 없음) | 처음 보는 구조로 일반화 |

비교 대상: optimal(DP), greedy-cost(teacher), greedy-size(opt_einsum 방식), random, **random best-of-K**(탐색량을 맞춘 대조군),
base LLM, SFT, RL(greedy decode / verifier 기반 best-of-K). 체크포인트 선택은 별도 `val` suite로만 합니다.
LLM이 낸 모든 경로는 `verify.py`로 수치 검증합니다.

주의: invalid 에피소드는 나머지를 greedy로 완성해 비용을 매깁니다(guardrail). 그래서 형식을 전혀 못 맞추는 모델은
비용이 greedy와 같게 나오므로, 반드시 `valid %` 열과 함께 읽어야 합니다.

## 실행 (RTX 3090)

```bash
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -e .            # CUDA용 torch는 환경에 맞게: https://pytorch.org/get-started/locally/
pytest -q                      # 환경/DP/검증기 단위 테스트
bash scripts/run_all.sh        # SFT -> RL(main + ablation 2개) -> 벤치마크 -> 곡선
```
개별 실행:
```bash
python -m tcrl.sft --out runs/sft
python -m tcrl.grpo --init runs/sft/adapter --out runs/rl --iters 300 --lr 3e-6 --temperature 1.3   # 결과에 쓴 설정
python -m tcrl.evaluate --policy sft=runs/sft/adapter --policy rl=runs/rl/best --k 8
python -m tcrl.plot --run main=runs/rl
```
CUDA에서는 bf16 autocast가 자동으로 켜집니다. VRAM이 부족하면 `--micro-batch-size`(gradient accumulation 단위, 업데이트에는 영향 없음)나 `--rollout-batch-size`를 줄이세요.

Windows: `pip install torch`는 CPU 빌드를 받으므로 CUDA 빌드를 먼저 설치하세요(예: `--index-url https://download.pytorch.org/whl/cu128`).
`run_all.sh`는 Git Bash에서 `source .venv/Scripts/activate` 후 실행합니다. Windows 드라이버는 VRAM이 넘치면 OOM 대신 시스템 RAM을 써서
조용히 느려지므로, 로그의 `mem` 값(iteration별 GPU 피크)을 확인하세요.

## 학습 로그에서 볼 것

| 지표 | 의미 | 이상 신호와 대응 |
|---|---|---|
| `R` / `best-of-G` | 샘플 정책·그룹 최고의 greedy 대비 개선(bit) | `best-of-G`가 0 근처에 고정 → 탐색 부족: `--temperature` 1.2~1.5, SFT `--steps` 축소 |
| `inv` | invalid 행동 비율 | SFT 후에도 높으면 SFT `--steps` 증가 |
| `H` | 행동 토큰 엔트로피 | 급락 → `--ent-coef` 증가, `--sil-coef` 감소 |
| `kl` | 업데이트 전후 근사 KL | 0.05 이상 지속 → `--lr` 감소 |
| `[val]` gap | greedy decode의 최적해 대비 gap | SFT 시작점(≈ greedy gap)보다 내려가야 성공 |

## 한계와 확장

- 0.5B 모델·N≤10 규모의 연구용 설정입니다. 비용은 FLOP 모델이며 실제 하드웨어 실행 시간이 아닙니다.
- 확장 아이디어: 메모리 제약(peak intermediate size)을 포함한 다목적 보상, step-level credit assignment(학습된 value/ reward-to-go),
  더 큰 N에서 oracle 없이 평가, 실제 실행 시간 측정 기반 보상, curriculum, 다중 시드 통계.
