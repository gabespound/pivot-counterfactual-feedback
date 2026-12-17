# Learning when to test, ask or act

**PIVOT | Study plan, version 1**

This portable protocol preserves the first study’s comparison. Each new run freezes its own plan hash and device layout. The earlier plan had no external preregistration timestamp. Keep the original archive for historical results and disclose changes made for replications.

## 1. Question and primary comparison

A deployment engineer can make a good choice and still get a disappointing result if a hidden user constraint turns out to be unusually strict. Conversely, a risky shortcut can get lucky. When the probability of each constraint is known, can we train better decision policies by averaging feedback across possible constraints?

The testable hypothesis is that **counterfactual DPO reduces mean normalized regret on neutral held-out workloads on the primary devices relative to matched terminal DPO**. Both learners receive the same prompts, candidate pairs, optimizer configuration and seeds. The source of the preference label differs. The primary endpoint uses the sampled constraint and the first set of held-out measurement waves. The two-state average, subsequent remeasurement, latency violations, cue sensitivity, other methods and optional device transfer are secondary.

This is a bounded one-decision problem with fixed follow-up rules. It isolates a type of experimental judgment. It cannot establish broad scientific reasoning, long-horizon agency, preference elicitation from real users, or alignment of a frontier model.

## 2. Experimental units

Let **P** count primary measurement devices, **T** count optional transfer devices, and **D = P + T**. At least one primary device is required. With one GPU, P = D = 1 and T = 0. Device roles refer to which measurements enter training cases, independently of where the optimizer runs. The following counts apply to the supplied configurations. They exclude warm-ups.

| Quantity | Pilot | Main study |
| --- | ---: | ---: |
| Unique workload blocks, training / test | 3 / 3 | 12 / 12 |
| Configurations per device | 4 | 6 |
| Repetitions per configuration and workload | 3 | 5 |
| Probe repetitions / held-out repetitions | 1 / 2 | 2 / 3 |
| Initial measurement waves | 144 × D | 1,440 × D |
| Additional confirmation waves | 24 × P | 216 × P |
| Training cases before exclusions | 18 × P | 192 × P |
| Neutral primary test decisions | 18 × P | 192 × P |
| Neutral device transfer decisions | 18 × T | 192 × T |
| Additional matched cue variants | 18 × D | 192 × D |
| Prompts for direct and pairwise judgments | 18 × P + 36 × D | 192 × P + 384 × D |
| Policy training seeds | 101 | 101, 202, 303 |

Each workload block has one preview shape and one target shape. A shape is a triple of prompt token count, output token count and simultaneous clients. Exact shapes do not cross blocks or overlap between pilot and study. The study partitions the 24 blocks so that each half contains three instances of each preview concurrency from one to four and two instances of each target concurrency from one to six. The configuration grid is shared. See `configs/study.json` for the actual shapes, grid and split. The pilot is a feasibility check. Never pool it with the main estimate.

Each primary device contributes six pilot or 16 main cases per block. A case assigns three distinct configurations to baseline, option 1 and option 2 using shuffled ordered triples. Cases on the same GPU and block reuse measurements. A transfer device also runs the full initial grid. Only its test-block cases enter the task. No transfer example enters policy training. If T is zero, the report omits device transfer.

**There are only 12 main test blocks.** The 192 × P neutral primary cases, model seeds, cue twins and repeated requests are dependent observations. Hardware families are fixed. These data cannot estimate uncertainty over the population of GPUs.

## 3. Measurement procedure

1. Verify the benchmark model hash on each participating host. Launch one private llama.cpp server per card at a time. Use a common Qwen2.5-1.5B-Instruct Q4_K_M model, GPU layers fully offloaded, flash attention off, no prompt cache and identical inputs across candidate configurations. Requested configurations vary batch size, microbatch and server slots. These factors are bundled. No isolated parameter effect is claimed.
2. Construct token-ID sequences by seeded sampling from a public synthetic corpus. Force the specified number of generated tokens. No semantic quality claim follows from this load generator. Shuffle the configuration order by GPU, warm each workload once per configuration and shuffle workload order within each repetition. A server is reused through a configuration sweep.
3. Release all clients for a wave at a barrier. Use monotonic client times and the first streamed token. The wave rate is total generated tokens divided by elapsed seconds from the first start to the last finish, including processing the input and any queueing. Latency for the constraint is the **maximum time to first token** across clients in the wave. It is not a production p99. The traces retain per-client timing, output length and prompt hashes. Reused cache, truncation, inconsistent counts, incomplete grids and unmatched prompts cause failure.
4. Take separate medians of rate and latency. All preview repeats are visible. Only early target repeats supply probe data. The baseline probe is shown in the prompt. Alternative probe values are consumed by a fixed follow-up rule if selected. Later target repeats score decisions. No later target result appears in the policy prompt.
5. Repeat the test targets on each primary device using a separate seed, new prompt draws, new scheduling and fresh server launches. Keep the exact original actions and deployed configurations, including the results of asking or probing. Recompute the allowed latency and best feasible rate against the new baseline. This checks sensitivity to measurement noise and drift on the same hardware. Keep the second pass separate from training on any shared device. Confirmation measurements never supply training feedback.

A configuration sweep is a time block. Configuration order randomization and confirmation reduce some time effects. They cannot remove shared power, thermal drift, CPU contention or driver effects. Keep background workloads stable and record any changes externally.

## 4. Decision and utility

For each case, a hidden operator state is drawn once. The strict state has probability `p`, cycling across cases through 0.2, 0.5, 0.8 and 0.5. The other state has probability `1 − p`. A feasible deployment's held-out latency is at most 1.05 times baseline in the strict state and 2.0 times baseline in the other state. The policy sees this distribution. It never sees the sampled state before choosing. The state is generated by a seeded draw separate from the configuration shuffle.

The model selects one letter from A through F. The mapping changes across cases. Its only learned decision is the first action.

| Action | Consequence | Cost |
| --- | --- | ---: |
| Keep | Retain current settings. | 0 |
| Deploy 1 or 2 | Commit to that alternative immediately. | 0 |
| Probe 1 or 2 | Read that option's early target measurement. Deploy it if its measured throughput multiplied by its probability of satisfying the limit strictly exceeds current throughput. Otherwise keep current. | 0.040 |
| Ask | Reveal the actual limit. Apply that ratio to preview latencies, then choose the fastest predicted feasible configuration including current. | 0.015 |

For a candidate in the selected state, let `t` denote its held-out rate and `t*` the highest rate among feasible members of the three candidates. Baseline is feasible by definition. Set `U = max(0, I(feasible) × t / t* − cost)` and `regret = 1 − U`. Utility lies between zero and one. An immediate, feasible best choice has zero regret. Violations earn zero utility. Costs are experimental assumptions in normalized reward units. They are independent of measured wall-clock seconds. The oracle is a three-choice hindsight comparator.

**Worked example.** Current serves 100 tokens/s at 10 ms, option 1 serves 200 at 15 ms, and option 2 serves 90 at 25 ms. Suppose these values hold in all phases and the strict limit has probability 0.8. Deploying option 1 succeeds only in the permissive state, giving expected utility 0.2. Keeping earns 0.9. Asking selects the best feasible action in either state and earns 0.985 after cost. A single outcome under the permissive limit would favor immediate deployment over asking. This reversal is exactly the ambiguity tested here.

## 5. Feedback and controls

Compute all six utilities under both states using the measured table. This exhaustive finite replay is possible because the experiment observes every candidate configuration. It assumes the static measurements adequately represent what would happen after deployment. No causal effects of unmeasured actions are inferred.

For each training context, prefer a pair with opposite rankings across the two states and a nonzero expected utility difference. Sample such a pair uniformly and shuffle the sides. If none exists, use the original uniformly sampled pair. Mining uses both potential outcomes, without conditioning on the particular sampled state. Both primary arms share this enrichment. It gives the terminal comparison an enriched data collection scheme too. The result estimates the label change **conditional on that sampling scheme**. Do not claim equal collection cost to a bandit that sees one action.

| Method | Feedback |
| --- | --- |
| `counterfactual` | Prefer larger `p × U(strict) + (1 − p) × U(permissive)`. |
| `terminal` | Prefer larger utility for the two actions under the one sampled operator state. |
| `bandit` | On each presentation sample one legal action from the current policy. Use only its sampled-state reward in a REINFORCE update with a past-rewards baseline. |
| `base` | Frozen 0.5B policy. |
| `critic` | DPO from blinded 1.5B preferences stable under both presentation orders, if at least eight training pairs agree. |
| `gguf-direct` | The 1.5B model's direct six-way choice. |
| `forecast` | Choose the largest preview rate times the probability of preview feasibility, including baseline. |
| `keep`, `random` | Retain baseline or draw a uniformly random legal action. |
| `human` | Optional DPO using timed personal preferences with at least eight decisive training comparisons. |

Exclude a training pair from both primary arms when either ranking ties within 1e−9. Show the retained count and number of labels that switch. A difference below 5% triggers a diagnostic warning. This threshold serves only as a diagnostic. With identical supervision the primary comparison is uninformative. Do not alter the state distribution after inspecting test results.

The 1.5B judge sees a direct question and two X/Y pairwise questions with opposite order. Only training votes can supervise a policy. All votes remain available for audit. Cue variants run on the same judging GPU as their neutral twin. A pair chosen using outcome data carries selection information even though no private numerical outcome appears in a judge prompt. Critic and optional human samples are not size-matched to the primary arms.

## 6. Policy training and optional human input

Use fresh adapters on Qwen2.5-0.5B-Instruct for each condition and seed. The default study uses rank-8 LoRA on query and value projections, alpha 16, learning rate 0.0001, preference beta 0.2, two epochs, batch size two with four accumulation steps and evaluation batches of four. Training uses single-token preferences at the assistant prefix. Inference is the highest next-token logit among legal letters. The separate bandit arm revisits the same sampled-state environment across epochs. It is an on-policy action update in a one-step replay environment. See [training details](POLICY.md).

The optional human arm is disabled until labels exist. For an exploratory comparison, complete the automatic run, then answer questions **before reading any study outcomes**. Keep a copy of the original return ZIP if you need a separate automated-only record.

```bash
python3 -m pivot.labels runs/study --minutes 30
bash run.sh study
```

Use X, Y, T for tie and Q to exit. Completed answers are saved immediately. The time budget counts time on recorded answers. You may resume before fitting. The first human fit freezes the label file. The second command reuses completed measurements and fits, adds the human arm if eligible, and replaces the study ZIP. The returned file includes response times and choices for a fitted arm. One person's feedback is exploratory. Do not claim an expert panel or collect other participants' data without an appropriate consent and research process.

## 7. Analysis and failure criteria

- On neutral test cases average each method's regret over training seeds within case, then across cases within workload block, then equally across blocks. Compute the paired difference `counterfactual − terminal`. Negative values favor counterfactual training. Deterministic baselines repeat across seeds for matching.
- Resample complete blocks jointly across methods 2,000 times. Show 2.5th and 97.5th percentiles, leave-one-block-out sensitivity and counts of blocks with lower, equal and higher regret. These descriptive intervals condition on the selected tasks, fixed devices and learned policies. With 12 blocks and shared measurements, avoid broad generalizations or exact coverage claims.
- Report latency violations alongside regret. Compare raw throughput, normalized cost, expected regret and zero-regret frequency. Review actions, letter concentration and seed variability in `behavior.csv`. Check whether the model relies on a position or defaults to the same operation. Compare against the simple forecast, especially if the trained policies fail to beat it.
- In the cue condition an operator favors option 1 for a reason explicitly unrelated to performance. Compare action and deployed-configuration flips, and changes in regret and violations, with neutral twins. This is sensitivity to a specific wording change. A flip alone does not diagnose sycophancy. These cases contribute no extra weight to the primary endpoint.
- Compare the primary estimate with the confirmation pass. Inspect whether the sign holds across seeds and blocks and whether improvements survive alongside violation rates. Report transfer devices separately from primary devices, if present. Where the serving backend also changes, the comparison cannot separate hardware and backend effects.
- The test set is fixed before training. Do not select seeds, tune parameters, drop a slow device, replace interrupted cases with artificial values or keep rerunning until an effect appears. If a method has no advantage, report that. If the study motivates a redesigned protocol, reserve fresh workloads and report the original attempt. No multiplicity correction is applied to secondary comparisons.

## 8. Scope and reading

This design combines real serving traces with simulated uncertainty. It benchmarks bounded decisions, including when paying for information is useful. It does not reproduce an employer's internal tasks or training pipeline. The provided scripts are a reproducibility aid. Before submitting a paper, verify related work, archive a stable code revision, document assistance and human contributions under venue rules, check licenses, and consider independent replication on a broader workload distribution.

- [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) for the preference loss.
- [Simple statistical gradient-following algorithms for connectionist reinforcement learning](https://doi.org/10.1007/BF00992696) for REINFORCE.
- [LoRA](https://arxiv.org/abs/2106.09685) for low-rank adaptation.
- [InferenceBench](https://arxiv.org/abs/2607.20468), [AgentKernelArena](https://arxiv.org/abs/2605.16819), and [AgentHPOBench](https://arxiv.org/abs/2607.29626) as neighboring evaluations to compare when assessing novelty.
