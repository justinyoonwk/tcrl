# TCRL — 텐서 축약 계획 LLM 에이전트의 RL post-training

작은 LLM(Qwen2.5-0.5B + LoRA)을 **검증 가능한 보상(verifiable reward)** 으로 강화학습시켜,
텐서 네트워크의 축약 순서(contraction path)를 계획하는 multi-step 에이전트로 만드는 프로젝트입니다.

- **문제**: N개 텐서를 어떤 순서로 pairwise 축약할지 결정 (NP-hard, 순서에 따라 비용이 수십~수백 배 차이). 텐서 컴파일러/einsum 최적화의 핵심 하위 문제입니다.
- **핵심 질문**: 값싼 휴리스틱(greedy)을 SFT로 모방한 LLM이, oracle 없이 **실행 결과만으로** RL을 통해 teacher를 넘어설 수 있는가?
- **RL 구현**: TRL 등 라이브러리 없이 두 가지를 직접 구현했습니다. multi-step GRPO(PPO-clip surrogate, group baseline, self-imitation)와,
  정책 자신으로 분기 탐색한 뒤 verifier로 고른 계획을 증류하는 approximate policy iteration(`expit.py`)입니다. greedy를 넘은 것은 후자입니다.

> **결론부터: RL을 거친 정책이 greedy teacher를 세 test suite 모두에서 넘었습니다** (greedy decode, valid 100%, 체크포인트는 `val`로만 선택).
> 평균 gap 기준으로 in_dist 0.660 → **0.201** bit, ood_size 1.224 → **0.372**, ood_topology 0.762 → **0.446**입니다.
> 성공한 방법은 처음 계획한 GRPO가 아니라, 정책 자신으로 탐색하고 그 결과를 증류하는 **approximate policy iteration**(`tcrl.expit`)입니다.
> 같은 시작점에서 GRPO(PPO+SIL)는 이번에도 SFT를 넘지 못했습니다. 첫 번째 시도(GRPO만, 원래 프롬프트)가 실패한 기록과
> 그 원인 분석은 [첫 번째 시도](#첫-번째-시도-grpo-원래-프롬프트--실패)에 그대로 남겼습니다.

## 결과

RTX 3090 24GB(Windows 10, torch 2.11.0+cu128, transformers 5.24.1) 1대, 단일 시드입니다.
벤치마크는 suite당 200개 고정 인스턴스(시드·크기는 원래 설정 그대로)이고, 체크포인트 선택은 `val` suite(100개)로만 했습니다.
`in_dist`/`ood_*` suite는 하이퍼파라미터나 체크포인트를 고르는 데 쓰지 않았습니다.
LLM이 낸 모든 경로는 `verify.py`로 수치 검증했고 모두 통과했습니다(`results/eval.json`의 `numerically_verified` = 1.0).

### 요약 (greedy decode)

| suite | greedy (teacher) | SFT | **RL: policy iteration** | RL beats greedy % | RL worse than greedy % | RL valid % | GRPO (ablation) |
|---|---|---|---|---|---|---|---|
| `in_dist` | 0.660 | 0.661 | **0.201** | 50.5 | 16.0 | 100 | 0.661 (= SFT) |
| `ood_size` | 1.224 | 1.248 | **0.372** | 72.0 | 17.0 | 100 | 1.248 (= SFT) |
| `ood_topology` | 0.762 | 0.794 | **0.446** | 56.0 | 18.5 | 100 | 0.794 (= SFT) |

gap = 최적해(DP) 대비 평균 log2 비용 비율(bit, 낮을수록 좋음). 0.201 bit는 최적해 대비 평균 1.15배, greedy는 1.58배입니다.
RL 정책은 학습 분포보다 큰 네트워크(`ood_size`, 텐서 9–10개)와 학습에 없던 토폴로지(`ood_topology`, ladder)에서도 greedy를 넘었습니다.
다만 인스턴스 단위로는 16–18.5%에서 여전히 greedy보다 비쌉니다. 평균이 좋아졌다고 모든 인스턴스에서 greedy보다 나은 것은 아닙니다.
GRPO 행이 SFT와 같은 이유는 GRPO run의 val 최고 체크포인트가 iteration 0(= SFT)이었기 때문입니다.

### 전체 표 (`results/eval.md`)

읽는 법:
- **`valid %` 열과 함께 읽어야 합니다.** invalid 에피소드는 나머지를 greedy로 완성해 비용을 매기므로(guardrail), 형식을 못 맞추는 모델의 비용은
  사실상 "모델의 앞부분 몇 수 + greedy"의 비용입니다. `base`(튜닝 전 Qwen2.5-0.5B-Instruct)는 세 suite 모두 **valid 0%** 입니다.
  특히 `base best-of-8`(gap 0.591 / 1.055 / 0.565)은 greedy보다 좋아 보이지만, 8개 모두 invalid인 에피소드 중 greedy로 완성한 비용이 가장 싼 것을
  고른 결과입니다. 즉 "무작위에 가까운 앞부분 + greedy 완성"을 8번 시도한 탐색의 효과이지 base의 계획 능력이 아닙니다. 이 행은 결과로 인정하면 안 됩니다.
- `best-of-K`는 temperature 1.0으로 K=8개를 샘플링한 뒤 비용 모델(verifier)로 가장 싼 것을 고른 결과이고, 탐색량이 같은 `random best-of-8`과 비교해야 합니다.
- `grpo`의 best 어댑터는 SFT와 같은 가중치입니다. 이 행과 `sft` 행의 best-of-8 차이(최대 0.04 bit)는 샘플링 노이즈 크기로 보면 됩니다.

#### in_dist

| method | gap to optimal (bits) | cost / optimal | optimal % | beats greedy % | worse than greedy % | valid % |
|---|---|---|---|---|---|---|
| optimal (DP oracle) | 0.000 | 1.000x | 100.0 | 69.5 | 0.0 | 100.0 |
| greedy-cost (SFT teacher) | 0.660 | 1.580x | 30.5 | 0.0 | 0.0 | 100.0 |
| greedy-size | 0.788 | 1.727x | 25.0 | 42.0 | 50.0 | 100.0 |
| random | 3.151 | 8.881x | 2.0 | 8.5 | 88.5 | 100.0 |
| random best-of-8 | 1.009 | 2.013x | 16.5 | 30.0 | 56.0 | 100.0 |
| base (greedy decode) | 1.024 | 2.034x | 24.5 | 4.0 | 19.0 | 0.0 |
| base best-of-8 | 0.591 | 1.506x | 36.0 | 13.5 | 1.0 | 1.0 |
| sft (greedy decode) | 0.661 | 1.581x | 31.5 | 2.0 | 0.5 | 100.0 |
| sft best-of-8 | 0.658 | 1.578x | 31.5 | 2.5 | 0.5 | 100.0 |
| **policy_iter (greedy decode)** | **0.201** | 1.150x | 51.0 | 50.5 | 16.0 | 100.0 |
| **policy_iter best-of-8** | **0.062** | 1.044x | 75.5 | 61.0 | 5.5 | 100.0 |
| policy_iter_sampling (greedy decode) | 0.668 | 1.589x | 30.0 | 2.0 | 4.5 | 100.0 |
| policy_iter_sampling best-of-8 | 0.552 | 1.466x | 37.0 | 19.5 | 2.5 | 100.0 |
| grpo (greedy decode) | 0.661 | 1.581x | 31.5 | 2.0 | 0.5 | 100.0 |
| grpo best-of-8 | 0.648 | 1.568x | 32.5 | 4.0 | 0.5 | 100.0 |

#### ood_size

| method | gap to optimal (bits) | cost / optimal | optimal % | beats greedy % | worse than greedy % | valid % |
|---|---|---|---|---|---|---|
| optimal (DP oracle) | 0.000 | 1.000x | 100.0 | 88.0 | 0.0 | 100.0 |
| greedy-cost (SFT teacher) | 1.224 | 2.336x | 12.0 | 0.0 | 0.0 | 100.0 |
| greedy-size | 1.030 | 2.042x | 6.0 | 55.5 | 44.5 | 100.0 |
| random | 4.604 | 24.327x | 0.0 | 12.0 | 88.0 | 100.0 |
| random best-of-8 | 1.893 | 3.713x | 1.0 | 35.0 | 65.0 | 100.0 |
| base (greedy decode) | 1.769 | 3.407x | 9.5 | 7.5 | 33.5 | 0.0 |
| base best-of-8 | 1.055 | 2.078x | 12.5 | 19.5 | 0.0 | 0.0 |
| sft (greedy decode) | 1.248 | 2.375x | 11.5 | 0.5 | 4.0 | 100.0 |
| sft best-of-8 | 1.231 | 2.347x | 12.0 | 3.0 | 2.5 | 100.0 |
| **policy_iter (greedy decode)** | **0.372** | 1.294x | 32.0 | 72.0 | 17.0 | 100.0 |
| **policy_iter best-of-8** | **0.133** | 1.097x | 47.5 | 79.5 | 8.0 | 100.0 |
| policy_iter_sampling (greedy decode) | 1.305 | 2.471x | 11.0 | 3.5 | 6.5 | 100.0 |
| policy_iter_sampling best-of-8 | 0.928 | 1.903x | 14.0 | 31.0 | 1.5 | 100.0 |
| grpo (greedy decode) | 1.248 | 2.375x | 11.5 | 0.5 | 4.0 | 100.0 |
| grpo best-of-8 | 1.193 | 2.287x | 11.5 | 4.0 | 2.5 | 100.0 |

#### ood_topology

| method | gap to optimal (bits) | cost / optimal | optimal % | beats greedy % | worse than greedy % | valid % |
|---|---|---|---|---|---|---|
| optimal (DP oracle) | 0.000 | 1.000x | 100.0 | 81.5 | 0.0 | 100.0 |
| greedy-cost (SFT teacher) | 0.762 | 1.695x | 18.5 | 0.0 | 0.0 | 100.0 |
| greedy-size | 1.386 | 2.614x | 10.0 | 37.5 | 60.5 | 100.0 |
| random | 5.847 | 57.560x | 0.5 | 3.0 | 96.5 | 100.0 |
| random best-of-8 | 2.532 | 5.784x | 2.5 | 18.0 | 81.0 | 100.0 |
| base (greedy decode) | 1.357 | 2.562x | 13.0 | 5.5 | 31.5 | 0.0 |
| base best-of-8 | 0.565 | 1.479x | 19.5 | 22.5 | 0.0 | 0.0 |
| sft (greedy decode) | 0.794 | 1.733x | 17.0 | 1.5 | 4.5 | 100.0 |
| sft best-of-8 | 0.780 | 1.717x | 17.5 | 5.5 | 3.0 | 100.0 |
| **policy_iter (greedy decode)** | **0.446** | 1.362x | 32.5 | 56.0 | 18.5 | 100.0 |
| **policy_iter best-of-8** | **0.151** | 1.110x | 50.5 | 73.0 | 6.0 | 100.0 |
| policy_iter_sampling (greedy decode) | 0.824 | 1.770x | 16.0 | 5.0 | 7.0 | 100.0 |
| policy_iter_sampling best-of-8 | 0.596 | 1.511x | 22.5 | 27.0 | 4.0 | 100.0 |
| grpo (greedy decode) | 0.794 | 1.733x | 17.0 | 1.5 | 4.5 | 100.0 |
| grpo best-of-8 | 0.774 | 1.710x | 17.5 | 6.0 | 3.0 | 100.0 |

**best-of-8 vs 같은 K의 random best-of-8**: RL 정책의 best-of-8은 0.062 / 0.133 / 0.151 bit로 `random best-of-8`(1.009 / 1.893 / 2.532)보다
훨씬 낫고, SFT best-of-8(0.658 / 1.231 / 0.780)보다도 낫습니다. 최적해를 그대로 찾는 비율은 75.5% / 47.5% / 50.5%입니다(greedy 30.5 / 12.0 / 18.5%).
best-of-8에서 샘플된 에피소드 단위 valid 비율은 RL 정책이 97–99%로 SFT(99.6% 이상)보다 약간 낮습니다(선택된 결과는 모두 valid).

### 학습 곡선

![training curves](results/curves.png)

x축은 학습 시간(시간)입니다. 세 방법의 iteration 단위가 달라서 시간으로 맞췄습니다.
왼쪽부터 val gap(greedy decode), 학습 인스턴스에서의 보상(greedy 대비 절약 bit), greedy를 이긴 학습 에피소드 비율, 행동 토큰 엔트로피(GRPO만 기록)입니다.
2·3번째 패널은 방법마다 측정 대상이 다릅니다. policy iteration은 정책의 greedy decode, GRPO는 temperature 1.3 샘플입니다.
policy iteration의 시간에는 실수로 같은 GPU에서 다른 run이 함께 돌았던 약 25분이 포함돼 있습니다(아래 실행 기록 참고).

### 무엇이 효과가 있었나

**1. 프롬프트에 결과 텐서 크기 노출 (`9cab9aa`).** `pairs`를 `i-j:c`에서 `i-j:c>r`(r = 축약 결과 텐서의 log2 크기)로 바꿨습니다.
첫 번째 시도에서 SFT가 greedy를 모방하지 못한 주원인으로 추정했던 부분입니다. greedy 결정의 21%가 스텝 비용 동점이고,
greedy는 이 동점을 프롬프트에 없던 결과 크기로 깹니다. 바꾼 뒤 SFT val gap이 0.682 → **0.597**(greedy 0.587)이 되었고,
테스트에서도 SFT가 greedy와 거의 같아졌습니다(in_dist 0.774 → 0.661, greedy보다 나쁜 비율 29% → 0.5%). 추정이 맞았습니다.
이 변경은 모델 입력(관측)의 변경이고 평가 설정은 바꾸지 않았습니다. 같은 정보는 greedy-size 휴리스틱도 쓰는, 상태에서 바로 계산되는 정보입니다.

**2. 탐색 방식: 정책 자신으로 결정마다 분기 (`18e8bec`, `tcrl.expit`).** 매 round마다 새 인스턴스 256개에 대해:
1. 현재 정책을 greedy decode해서 기본 계획을 만듭니다.
2. 그 계획의 모든 (선택지가 2개 이상인) 결정에서 **다른 합법 행동으로 한 번 분기한 뒤, 나머지는 정책 자신이 greedy decode로 완주**합니다
   (Bertsekas의 rollout 알고리즘, 즉 policy improvement 한 단계). 인스턴스당 약 16개, round당 약 4,200개 에피소드입니다.
3. 환경의 정확한 비용(verifiable reward)으로 가장 싼 계획을 고릅니다. 기본 계획도 후보이므로 고른 계획은 현재 정책보다 나쁠 수 없습니다.
4. 고른 계획의 결정들을 cross-entropy로 증류합니다(최근 3 round replay, lr 1e-4, 2 epoch).
5. `val`로 평가하고 최고 round를 저장합니다.

greedy 휴리스틱은 이 단계에서 후보로도, 학습 목표로도 쓰지 않았습니다(로그에 비교용으로만 기록). 그래서 greedy를 넘은 개선은 정책 자신의 탐색과
verifier 보상에서만 나온 것입니다. 50 round 동안 탐색이 정책보다 나은 계획을 찾은 인스턴스 비율은 57% → 약 40%로 줄었고,
학습 인스턴스에서 정책의 greedy decode 보상은 0 → +0.3~0.4 bit로 올랐습니다.

**왜 GRPO는 안 됐고 이 방법은 됐나 (ablation으로 확인).** SFT 정책은 거의 결정론적입니다(SFT 최종 loss 0.001).
temperature 샘플링으로 탐색하면 같은 계획만 반복해서 나옵니다.
- GRPO v2: 그룹 8개 롤아웃이 대부분 같아 advantage가 0이 되고, iteration당 학습 샘플이 중앙값 172개(0~560)뿐이었습니다(롤아웃 256개 × 결정 수 중). greedy를 이긴 롤아웃은 초반 50 iteration 평균 1.6%, 마지막 50 iteration 11%였습니다.
- 샘플링 탐색 + 같은 증류(`policy_iter_sampling`): 인스턴스당 16개를 샘플링해도 정책보다 나은 계획을 찾은 인스턴스가 round 1에 0.4%, 10 round 동안 최대 17%였습니다(main 분기 탐색은 39~57%).

반면 결정 하나를 강제로 바꾸고 나머지를 정책이 완주하게 하면, 처음부터 57%의 인스턴스에서 더 나은 계획이 나왔습니다
(학습 전 오프라인 측정에서도 greedy를 기본 정책으로 놓았을 때 54%, 평균 +0.43 bit).
결국 병목은 정책 업데이트 알고리즘이 아니라 **탐색**이었습니다.

### Ablation (모두 같은 SFT v2 시작점, `val`로 체크포인트 선택)

| run | 탐색 | 업데이트 | val 최고 (round/iter) | 테스트 greedy decode gap (in_dist / ood_size / ood_topology) | 학습 시간 |
|---|---|---|---|---|---|
| **policy_iter** (main) | 결정마다 분기 + 정책 완주 | CE 증류 | **0.143** (47) | **0.201 / 0.372 / 0.446** | 2.2 h (50 round) |
| policy_iter_sampling | temperature 1.0 샘플 16개 | CE 증류 | 0.580 (8) | 0.668 / 1.305 / 0.824 | 0.5 h (10 round) |
| grpo (PPO+SIL) | temperature 1.3 샘플 8개 | PPO-clip + self-imitation | 0.597 (0, = SFT) | 0.661 / 1.248 / 0.794 (= SFT) | 2.2 h (300 iter) |

- 업데이트 방식(증류)이 같아도 탐색을 샘플링으로 바꾸면 greedy를 넘지 못합니다. 개선의 원인은 분기 탐색입니다.
- `policy_iter_sampling`의 best-of-8은 SFT보다 낫지만(in_dist 0.552 vs 0.658), greedy decode는 SFT와 비슷하거나 약간 나쁩니다.
- GRPO v2는 val이 0.597에서 0.62~0.72로 나빠진 채 움직였고(elite buffer가 3,500 스텝 이상으로 커진 후반에 특히), val 최고가 시작점이었습니다.
- 샘플링 ablation은 10 round만 돌렸습니다(main은 50). 같은 10 round 시점의 main val은 0.312였습니다.

### 실행 기록 (두 번째 시도)

**바꾼 것과 이유** (모두 `val`과 학습 로그만 보고 결정)

| 순서 | 변경 | 이유 | 결과 |
|---|---|---|---|
| 1 | 프롬프트 `pairs`에 결과 크기 추가, SFT 재학습(설정 동일, 600 step) | SFT 모방 오류의 원인 추정(동점 처리 정보 없음) | val 0.682 → 0.597 |
| 2 | RL을 샘플링 기반 expert iteration(K=16, T=1.0, greedy 계획도 후보)으로 시도 | GRPO 실패 원인이 희소한 양의 신호라고 보고, 찾은 개선을 직접 증류 | round 1에서 best-of-16이 greedy를 이긴 인스턴스 1%, val 0.626. 1 round에서 중단 |
| 3 | 오프라인으로 탐색 방식 비교(greedy를 기본 정책으로, CPU) | 샘플링이 탐색을 못 한다는 것을 확인하기 위해 | softmin 샘플링 best-of-16 28–48%, 결정 1개 분기 54%의 인스턴스에서 개선 |
| 4 | **분기 탐색 + 정책 자신의 완주 + 증류 (greedy 후보 제거)**, lr 1e-4, 2 epoch, 25 round | 3의 결과 | val 0.597 → 0.170 (round 25) |
| 5 | 25 round 연장(`--init runs/expit/last --seed 1`, optimizer·replay 새로 시작) | round 25가 그때까지의 최고여서 아직 개선 중이라고 판단 | val 최고 0.143 (round 47). 최종 체크포인트 |
| 6 | ablation 2개 | 탐색 방식과 업데이트 방식 중 무엇이 효과인지 분리 | 위 표 |

**실행 중 실수 (결과에는 영향 없음, 시간에만 영향)**: 큐 스크립트를 재배치하면서 이전 큐 프로세스가 완전히 종료되지 않아, main 연장 run 도중
약 25분 동안 샘플링 ablation과 GRPO v2가 같은 GPU에서 함께 돌았습니다. 발견 즉시 두 프로세스를 종료하고 출력을 지운 뒤 처음부터 다시 실행했습니다.
main 연장 run은 그 시간 동안 느려졌을 뿐 계산은 동일합니다(학습 시간 1.29h 중 약 25분이 이 영향).

**소요 시간** (RTX 3090): SFT v2 7분, main policy iteration 2.2시간(0.91 + 1.29h), 샘플링 ablation 0.5시간, GRPO v2 2.2시간, 벤치마크 22분.
두 번째 시도 전체는 시행착오 포함 약 5.6시간, 첫 번째 시도(약 7시간)와 합쳐 약 12.5시간입니다.

### 한계

- 단일 시드입니다. val이 round마다 크게 흔들려(main 후반 val 0.143~0.307), "val 최고 round"를 고르는 것 자체에 낙관적 편향이 있습니다.
  다만 테스트 suite는 선택에 쓰지 않았고, 테스트 개선 폭(greedy 대비 0.3~0.85 bit)이 이 흔들림보다 훨씬 큽니다.
- 분기 탐색은 round당 약 4,200개 에피소드로, GRPO(iteration당 256개)보다 업데이트당 탐색 비용이 큽니다. 위 표는 같은 학습 시간(약 2.2h) 기준으로 비교한 것입니다.
- 인스턴스의 16–18.5%에서는 여전히 greedy보다 비쌉니다.

## 첫 번째 시도: GRPO, 원래 프롬프트 — 실패

첫 번째 시도는 원래 설계 그대로(`pairs`에 스텝 비용만, RL은 GRPO) 진행했고 **RL이 greedy를 넘지 못했으며 SFT 시작점보다도 나아지지 않았습니다**.
수치는 `results/v1_old_prompt/`(eval.md, eval.json, curves.png)에 그대로 보관했습니다.

| suite | greedy gap | SFT gap | RL (PPO+SIL) gap | SFT·RL beats / worse than greedy % | valid % |
|---|---|---|---|---|---|
| `in_dist` | 0.660 | 0.774 | 0.774 (= SFT) | 0.0 / 29.0 | 100 |
| `ood_size` | 1.224 | 1.408 | 1.408 (= SFT) | 3.5 / 40.5 | 100 |
| `ood_topology` | 0.762 | 0.952 | 0.952 (= SFT) | 1.0 / 30.5 | 100 |

| run | val 최고 (iteration) | 테스트 gap (in_dist / ood_size / ood_topology) | 학습 시간 |
|---|---|---|---|
| PPO + SIL | 0.682 (0, = SFT) | 0.774 / 1.408 / 0.952 | 2.1 h |
| PPO | 0.676 (120) | 0.788 / 1.389 / 1.028 | 1.6 h |
| REINFORCE | 0.682 (0, = SFT) | 0.774 / 1.408 / 0.952 | 1.1 h |

당시 분석과, 두 번째 시도에서 확인된 것:
1. SFT가 teacher를 완전히 모방하지 못했고, 원인을 동점 처리 정보의 부재로 추정했습니다. → **두 번째 시도에서 확인됨** (SFT val 0.682 → 0.597).
2. RL은 샘플 보상을 올렸지만(−0.35 → −0.12 bit) 엔트로피가 0.10 → 0.03으로 떨어졌고, greedy를 이긴 롤아웃은 내내 1~3%였습니다.
   학습이 샘플링 실수를 줄이는 데 그쳤습니다. → 두 번째 시도의 ablation에서 **탐색 부족이 병목**임을 확인했습니다.
3. 고정된 32개 인스턴스로만 학습시키면 3 iteration 만에 greedy decode가 greedy를 넘어서(−0.27 → +0.11 bit), 업데이트 코드 버그는 아니라고 판단했습니다.
4. SFT best-of-8은 같은 K의 random best-of-8보다 훨씬 나았지만(in_dist 0.635 vs 1.009), greedy와 비교하면 이기는 비율과 지는 비율이 비슷했습니다.

**고친 버그 (별도 커밋 `8d4c8d0`)**: GRPO 업데이트가 미니배치 32개의 PPO 그래프와 SIL 32개의 그래프를 동시에 들고 backward해서 CUDA 할당 피크가
26.7GB였습니다. Windows 드라이버는 초과분(4.8GB)을 OOM 대신 시스템 RAM으로 넘겨 iteration 하나가 27초 → 255초가 됐습니다.
`--micro-batch-size`(기본 8) gradient accumulation으로 손실·업데이트는 그대로 두고 피크를 약 6GB로 낮췄습니다(SFT에도 동일 적용).

**첫 번째 시도에서 바꾼 하이퍼파라미터** (val과 학습 로그만 보고 결정)

| 시도 | 설정 | 관찰 | 조치 |
|---|---|---|---|
| SFT | `--steps 600` (기본) | val gap 0.682 (greedy 0.587), valid 100% | step 증가 시도 |
| SFT | `--steps 1200` | val gap 0.738 (악화) | 600 step 어댑터를 val로 선택 |
| RL probe | lr 3e-5 (기본), T 1.0, 20 iter | approx-KL이 iteration 10 이후 0.12~0.48 | lr 감소 |
| RL | lr 1e-5, T 1.0 | iteration 30에 엔트로피 0.02, 학습 샘플 848 → 24개, val 0.733 | 30 iter에서 중단, temperature 상향 |
| RL | lr 1e-5, T 1.3 | kl 0.065 이상 지속, val 0.815 → 0.828 | 40 iter에서 중단, lr 재감소 |
| 최종 | lr 3e-6, T 1.3 | kl 중앙값 0.019, 300 iter 완주 | 위 결과. 두 번째 시도의 GRPO ablation도 이 설정 |

## 다음에 시도할 것

- 다중 시드 반복과 val 크기 확대(현재 100개, 단일 시드)로 체크포인트 선택 노이즈 줄이기.
- 분기를 2단계 이상으로 늘리거나, 학습된 value로 분기 후보를 고르는 탐색(MCTS 계열).
- 분기 탐색으로 학습한 정책에서 GRPO를 이어 붙이기(탐색이 살아 있는 정책에서는 GRPO 신호가 생기는지 확인).
- 더 큰 N(oracle 없이 평가)과 메모리 제약을 포함한 보상.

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
  grpo.py      Stage 2 (ablation): GRPO / REINFORCE + self-imitation
  expit.py     Stage 2 (main): approximate policy iteration (정책 자신으로 분기 탐색 -> verifier로 선택 -> 증류)
  evaluate.py  벤치마크 하네스 (in-dist / OOD 크기 / OOD 토폴로지, optimality gap)
  plot.py      학습 곡선
```

## 설계

**환경 (MDP).** 각 인덱스는 1개(열린 다리) 또는 2개 텐서(본드)에 등장하고 크기는 2의 거듭제곱입니다.
한 스텝의 비용은 두 텐서가 가진 모든 인덱스 크기의 곱이고, 에피소드 비용은 그 합입니다(정수로 정확히 계산).
상태가 Markov이므로 대화 히스토리를 누적하지 않고 **매 스텝 현재 상태만 렌더링한 짧은 프롬프트**를 줍니다
(컨텍스트가 스텝 수에 따라 커지지 않음).

```
dims E:2 J:2 T:6 Z:1 m:4 o:5 q:6                    <- log2 인덱스 크기
T0 Eq
T1 Jq
T2 Em
T3 JTo
T4 Zmo
pairs 0-1:10>4 0-2:12>10 1-3:19>17 2-4:12>8 3-4:18>13   <- 합법적인 쌍 `i-j:c>r`: c = log2 스텝 비용, r = log2 결과 텐서 크기 (비용 모델 = tool)
```
모델은 `1-3` 같은 행동 문자열만 출력합니다. 파싱 실패/불법 행동은 에피소드를 invalid로 종료시키고 페널티를 줍니다.
선택지가 하나뿐인 상태는 환경이 자동 진행합니다.

**보상.** `r = log2(C_greedy) − log2(C_agent)` (±4로 clip, invalid는 −4). 최적해(oracle)를 쓰지 않고
값싼 레퍼런스 대비 개선량만 쓰므로, 최적해를 모르는 실제 문제에도 그대로 적용되는 형태입니다.

**Stage 1 — SFT.** greedy(스텝 비용 최소) teacher의 (상태, 행동) 쌍을 모방합니다. teacher는 일부러 약한 휴리스틱입니다:
`maxdim=6` 설정에서 greedy는 인스턴스의 40~80%에서 최적이 아니고 평균 0.2~0.85 bit(1.15~1.8배) 손해를 봅니다
(200개 인스턴스 × 패밀리별 측정). 이 격차가 RL이 메워야 할 headroom입니다.

**Stage 2 (main) — approximate policy iteration (`expit.py`).** 매 round마다 새 인스턴스 B개(256)에 대해 정책을 greedy decode하고,
그 계획의 모든 결정에서 다른 합법 행동으로 한 번 분기한 뒤 나머지를 정책 자신이 완주합니다(rollout 알고리즘).
후보 중 환경 비용이 가장 낮은 계획(현재 정책 계획 포함, 따라서 정책보다 나쁘지 않음)의 결정을 cross-entropy로 증류합니다.
greedy 휴리스틱은 후보로도 목표로도 쓰지 않습니다. 탐색을 temperature 샘플링으로 바꾸는 `--no-branch --k K` 옵션이 ablation입니다.

**Stage 2 (ablation) — GRPO.** 매 iteration마다 새 인스턴스 B개 × 롤아웃 G개:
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
bash scripts/run_all.sh        # SFT -> RL main(policy iteration) + ablation 2개 -> 벤치마크 -> 곡선
```
개별 실행:
```bash
python -m tcrl.sft --out runs/sft_v2
python -m tcrl.expit --init runs/sft_v2/adapter --out runs/expit --rounds 25 --instances 256 --keep-unimproved --lr 1e-4 --epochs 2   # main
python -m tcrl.grpo --init runs/sft_v2/adapter --out runs/grpo_v2 --iters 300 --lr 3e-6 --temperature 1.3                          # ablation
python -m tcrl.evaluate --policy sft=runs/sft_v2/adapter --policy policy_iter=runs/expit/best --k 8
python -m tcrl.plot --x time --run main=runs/expit
```
CUDA에서는 bf16 autocast가 자동으로 켜집니다. VRAM이 부족하면 `--micro-batch-size`(gradient accumulation 단위, 업데이트에는 영향 없음)나 `--rollout-batch-size`를 줄이세요.

Windows: `pip install torch`는 CPU 빌드를 받으므로 CUDA 빌드를 먼저 설치하세요(예: `--index-url https://download.pytorch.org/whl/cu128`).
`run_all.sh`는 Git Bash에서 `source .venv/Scripts/activate` 후 실행합니다. Windows 드라이버는 VRAM이 넘치면 OOM 대신 시스템 RAM을 써서
조용히 느려지므로, 로그의 `mem` 값(iteration별 GPU 피크)을 확인하세요.

## 학습 로그에서 볼 것

| 지표 | 의미 | 이상 신호와 대응 |
|---|---|---|
| `R` / `best-of-G` (GRPO) | 샘플 정책·그룹 최고의 greedy 대비 개선(bit) | `best-of-G`가 0 근처에 고정 → 탐색 부족: `--temperature` 1.2~1.5, SFT `--steps` 축소 |
| `inv` | invalid 행동 비율 | SFT 후에도 높으면 SFT `--steps` 증가 |
| `H` | 행동 토큰 엔트로피 | 급락 → `--ent-coef` 증가, `--sil-coef` 감소 |
| `kl` | 업데이트 전후 근사 KL | 0.05 이상 지속 → `--lr` 감소 |
| `[val]` gap | greedy decode의 최적해 대비 gap | SFT 시작점(≈ greedy gap)보다 내려가야 성공 |
| `search: improved` (expit) | 분기 탐색이 정책보다 싼 계획을 찾은 인스턴스 비율 | 0 근처면 정책이 탐색 범위에서 수렴한 것. 분기 깊이를 늘리거나 종료 |

## 한계와 확장

- 0.5B 모델·N≤10 규모의 연구용 설정입니다. 비용은 FLOP 모델이며 실제 하드웨어 실행 시간이 아닙니다.
- 확장 아이디어: 메모리 제약(peak intermediate size)을 포함한 다목적 보상, step-level credit assignment(학습된 value/ reward-to-go),
  더 큰 N에서 oracle 없이 평가, 실제 실행 시간 측정 기반 보상, curriculum, 다중 시드 통계.
