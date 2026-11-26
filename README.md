# TCRL — 텐서 축약 계획 LLM 에이전트의 RL post-training

작은 LLM(Qwen2.5-0.5B + LoRA)을 **검증 가능한 보상(verifiable reward)** 으로 강화학습시켜,
텐서 네트워크의 축약 순서(contraction path)를 계획하는 multi-step 에이전트로 만드는 프로젝트입니다.

- **문제**: N개 텐서를 어떤 순서로 pairwise 축약할지 결정 (NP-hard, 순서에 따라 비용이 수십~수백 배 차이). 텐서 컴파일러/einsum 최적화의 핵심 하위 문제입니다.
- **핵심 질문**: 값싼 휴리스틱(greedy)을 SFT로 모방한 LLM이, oracle 없이 **실행 결과만으로** RL을 통해 teacher를 넘어설 수 있는가?
- **RL 구현**: TRL 등 라이브러리 없이 multi-step GRPO(PPO-clip surrogate, group baseline, self-imitation)를 직접 구현했습니다.

> 결과 수치는 아직 없습니다. 이 저장소의 코드는 Mac에서 단위 테스트와 초소형 모델 스모크 테스트까지만 검증했고,
> 본 학습은 GPU에서 `scripts/run_all.sh`로 돌린 뒤 `results/eval.md`, `results/curves.png`가 채워집니다.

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
python -m tcrl.grpo --init runs/sft/adapter --out runs/rl --iters 300
python -m tcrl.evaluate --policy sft=runs/sft/adapter --policy rl=runs/rl/best --k 8
python -m tcrl.plot --run main=runs/rl
```
CUDA에서는 bf16 autocast가 자동으로 켜집니다. VRAM이 부족하면 `--train-batch-size`, `--rollout-batch-size`를 줄이세요.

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
