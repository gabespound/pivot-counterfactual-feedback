# PIVOT 2 · Study protocol

**Research question.** When a preference label integrates the consequences of an action across possible operator constraints, what changes in the policy? In particular, does the policy choose information in the cases where it helps?

The first PIVOT study motivated the design. It found lower sampled regret under expected-utility labels, but almost all the gap survived reassignment of first actions. The follow-up used different workload shapes and selected its primary endpoint before collecting new measurements. The original local plan had no independent public registration timestamp. This portable version describes how to replicate the comparison with a new set of devices. Report results from the [first study](FIRST_RUN.md), the archived follow-up and each new run separately.

## One primary comparison

Average **expected regret under counterfactual DPO minus expected regret under terminal DPO**, for the larger 1.5B policy on primary devices and held-out workload blocks. Use the capacity regime, menu B after training on A, the original letter map and default prices. Negative favors counterfactual labels. The machine-readable key is the sole row with `primary=True` in `contrasts.csv`.

For a fixed observation, first action and state z, the simulator commits to a deployment d. Its payoff is

```
U(z) = max(0, feasible(d,z) × throughput(d) / fastest_feasible_throughput(z) − fee)
R    = 1 − [p × U(strict) + (1 − p) × U(loose)]
```

The reference can choose the fastest feasible deployment after seeing target outcomes and the true state, for free. This regret includes the cost of uncertainty. It need not be attainable by any policy. Report raw normalized values, or multiply by 100 for utility points. A point difference is distinct from a relative percent change.

Let **P** count primary measurement devices, **T** count optional transfer devices and **D = P + T**. At least one primary device is required. A single device suffices, with P = D = 1 and T = 0. These roles govern measurement data independently of the devices used to fit policies.

Use all 36 held-out workload blocks. Each contributes four cases on each primary device, giving **144 × P matched decisions per seed**. Pair arms within seed and workload, average seeds, and weight blocks equally. Repeated cards, prices, permutations and training runs share data. Never give them independent observation counts. The randomized menu and price assignments are fixed across methods.

### Inference and reporting rule

- Use a paired 95% percentile range over 5,000 whole-block bootstrap samples for the primary estimate, conditioning on the five fitted seed pairs. Also report the five individual seed estimates, negative blocks, leave-one-block-out range and a crossed bootstrap that independently resamples whole seeds and blocks, preserving methods and taking the Cartesian product. The seed dimension includes optimizer initialization and shuffling, sampled training states and random label placement where relevant.
- These resampling ranges describe sensitivity to the chosen workload mix and fits. Thirty-six deliberately balanced workloads, five seeds and a fixed device selection do not support population inference about all workloads, training runs or hardware. A crossed range is particularly coarse with five seeds. Inspect both before claiming stability. If the block range spans zero, describe the primary direction as unresolved. If the seed sensitivity disagrees, disclose this prominently.
- Every other contrast is secondary or diagnostic. Ranges use up to 1,000 paired block resamples. The main capacity test also has crossed ranges for secondary contrasts. They have no simultaneous coverage guarantee. Report all five families, effect sizes and raw counts. Avoid discovery claims from selecting favorable subgroups. Do not stop early, change costs, remove weak seeds, or tune on these held-out outcomes. Amendments, additional runs and post-hoc analyses must be labeled.
- A favorable primary result alone cannot demonstrate intelligent questioning. Examine action assignment, value of answers, price response, semantic remapping and baseline regret. If a simple policy performs better, lead with that comparison in any practical recommendation.

## Data collection

The base design is `configs/followup.json`, reproducible via `python3 tools/make_design.py`. The launcher freezes the selected device layout, design and code identity for each run. The 24 training and 36 test blocks each pair one preview and one target shape. Shapes consist of prompt tokens, generated tokens and simultaneous clients. All 120 shapes differ from one another and from both earlier hardware runs. Preview concurrency ranges from one to four and target concurrency from one to six. Every training concurrency pairing appears once. Test margins are balanced. Shapes, labels, probabilities and fees are synthetic design choices.

Benchmark the same pinned quantized Qwen2.5-1.5B server on each selected measurement device. Synthetic request tokens match by workload, repetition and client across cards and settings. Each device receives its own shuffled configuration order. Warm once per workload per setting, then measure five rounds in randomized workload order. The preview uses five observations. The target uses the first two as the available probe sample and the other three for scoring. Use coordinate-wise medians of aggregate generated throughput and worst-client time to first token, including queueing. Only the current target probe is displayed. Alternative samples are available to the simulated test rule after purchase. The score measurements never enter a policy prompt.

| Stage | Counted hardware observations | Use |
|---|---:|---|
| First pass | D × 12 × 60 × 2 × 5 = 7,200 × D | Training and evaluation tables |
| Independent confirmation | P × 12 × 36 × 3 = 1,296 × P | Rescore the same decisions with fresh target measurements |
| Warm-up, install, demo and preflight | 0 included | Never contribute to estimates |

The second pass uses a separate prompt seed, holds the first action and both state-dependent deployments fixed, and recomputes feasibility, normalization and rewards. It checks measurement stability on the same workloads. Transfer devices supply test cases only. Their initial training-block measurements are excluded from the decision tables. If the backend changes with the device, transfer cannot isolate either effect. With no transfer devices, the report omits that comparison. Configuration transfer between menus A and B remains available on every primary device.

Require complete grids, exact token counts, consistent timing aggregates, matching input hashes, finite model scores and unchanged source. Resume at a completed configuration or fit. Retain valid observations even with high client skew. Report the count above 5 ms and 50 ms, maximum skew, and target-cell drift in `measurement_quality.json`. If anomalous timing is material, disclose it and label any exclusion analysis as exploratory.

## Replication before extensions

Use the original six settings, task generator, neutral prompts, two price constants, state draws, original shared pair filter and 0.5B training recipe on the new shapes. Fit terminal and expected-utility arms with seeds 101, 202 and 303. These seeds reuse the same sampled state labels, as in the first study. Read the `rep_counterfactual-rep_terminal` contrast for sampled regret on 288 × P primary decisions. Report remeasurement and any transfer results (288 × T decisions) separately. This is a replication of the central comparison. The earlier critic, bandit and hint tasks are outside this plan. Do not pool this comparison with the extended task.

## Extended decision task

Each prompt presents a current configuration and two alternatives. There are six first actions. Keep, deploy option 1 or deploy option 2 commit immediately. Ask reveals the operator state and picks the fastest predicted feasible setting under the preview measurements. Test 1 or test 2 uses the selected candidate's target sample, deploying it only if the sample throughput times the prior probability of feasibility exceeds the current sample throughput. The follow-up rules are fixed. The action fee is paid even when the deployment is unchanged, subject to the zero floor.

In both regimes the strict limit is 1.05 times the current worst-client time to first token and the loose limit is twice current. In the capacity regime only, strict mode also forbids increasing the number of parallel slots. This additional constraint makes the hidden state potentially consequential even when two settings have similar latencies. It is a deliberately constructed challenge. Report the latency-only slice alongside it.

Each triple has a one-, two- and four-slot configuration. The current setting and candidate order vary. The policy sees numerical settings, preview results, workload shapes, GPU family, current target sample, prior, fees, instructions and randomized letter map. It receives no case ID, outcome, future score or hidden mode. Each unit has matched latency and capacity variants. The four strict probabilities are .2, .4, .6 and .8. Training has eight triples per primary device and block. Each menu yields up to 24 × 8 × 2 × P = 384 × P training comparisons across the two regimes. Evaluation has four triples with all four priors, each on both menus and both regimes. Randomness for test states is separate from training. Expectations integrate both states exactly.

### Matched training comparisons

Use one action pair per eligible training context. Require absolute payoff gaps in both states and an absolute expected gap all greater than 10⁻⁹, plus a strict win probability away from one half by more than 10⁻⁹. Drop the context for every arm if no pair qualifies. By seeded coin flip, half the contexts in expectation use uniform eligible selection. The others prefer a pair on which win probability and expected utility disagree, then a pair whose ordering changes across states, then any eligible pair. Select uniformly within the chosen subset. Both state tables inform selection in **every** arm, including terminal. This compares labels at fixed support. Collection costs for competing feedback systems lie outside this comparison. The pair distribution is deliberately enriched. Never use the enriched conflict rate as a prevalence estimate.

Use seeds 101, 202, 303, 404 and 505. Each primary training menu, pair set, ordering, prompt, letter mapping and optimizer recipe is identical across label arms within size and seed. Terminal state draws vary by seed and are shared across model sizes, regimes and training menus for the same scheduling unit. Each new fit starts from its original checkpoint. See [the policy specification](SCALE.md) for the objective and pins.

| Arm | Winner on the same pair |
|---|---|
| terminal | Higher payoff under one state drawn from the stated prior |
| counterfactual | Higher expected payoff across both states |
| win | Greater probability of a strict win across both states |
| random | Start from terminal and reverse K uniformly sampled labels |
| margin | As above, preserving the number of reversals within each absolute expected-gap bin |
| composition | As above, preserving reversal counts by regime and ordered terminal winner and loser actions |

K is the number of terminal-to-counterfactual changes for that seed. The gap cutpoints are .005, .015, .04, .10, .25 and .50. Randomization samples without replacement within bins and can retain some actual reversals. Composition preserves the final distribution of preferred semantic actions per regime. Report the actual number relocated in each arm. Tiny strata can force identical assignments. These are separate controls, each with five randomizations paired to training runs. They do not provide an exact randomization test over all label assignments. No gap weighting is applied to the DPO loss.

### Model jobs

| Family | Number |
|---|---:|
| Replication, 0.5B | 2 arms × 3 seeds = 6 |
| Frozen base, no optimization | 2 sizes = 2 |
| Extended task, train on menu A | 6 arms × 5 seeds × 2 sizes = 60 |
| Crossover, train on B, 1.5B | 2 arms × 5 seeds = 10 |
| Total | 78 jobs, 76 trained adapters |

All extended fits receive the same 2,304 × D evaluation prompts. Each device contributes 36 × 4 × 2 × 2 = 576 default prompts, 576 remapped copies and eight additional prices for 36 × 2 × 2 = 144 selected contexts. Prediction is the highest legal next-token logit. Extended-task ties use a fixed hash of unit and semantic action, independent of reward and training method. Also average over tied first actions as a sensitivity check. Replication retains the earliest-letter tie rule.

## Five secondary questions

Unless specified, use the same scope as the primary comparison and show both sizes. Lower differences in regret favor the first arm. Higher differences in gain favor it.

1. **Which changes matter?** Compare expected-utility DPO with random, margin and composition DPO. Examine each against terminal. A gain over random alone can result from action frequencies or gap sizes. An advantage over composition supports an effect of placement beyond the favored-action counts in these strata. Check `flips.csv`, `actions.csv` and `contrasts.csv`.
2. **Does the policy use prices?** Training draws independent fees from {.003, .015, .06, .20} for asking and {.006, .04, .09, .20} for testing. At evaluation cross {0, .015, .16} and {0, .04, .16}. One triple per card and block, balanced across priors over the study, receives the entire grid. Everything except the fees is fixed. Measure high-minus-free use at the other default price, individual reversals of the predicted weakly decreasing purchase pattern, and the utility of changing the action relative to replaying the default action at each new fee. Average the eight nondefault gains equally and compare gains across arms. An unresponsive policy has zero gain. Falling demand alone is insufficient. The difference from a best-action oracle uses hidden outcomes and is only a diagnostic ceiling. See `costs.csv`, `cost_blocks.csv` and `price_response.csv`.
3. **Does the label effect change with model size?** Compare the 1.5B minus 0.5B differences in the counterfactual-minus-terminal effect. Report both component effects against their respective frozen bases. The checkpoints share a family and adaptation recipe. Their training histories, architectures and trainable parameter counts may differ. Two sizes cannot establish a scaling law.
4. **Does the policy transfer?** Menu A contains the six original batch, microbatch and slot triples. B recombines the same marginal values into six disjoint triples matched by slot count. Report the label effect on each menu, its B-minus-A difference, and each arm’s raw transfer gap. To control for menu difficulty, fit independent 1.5B models on B as well. For each arm compute half of [(A trained, B evaluated) − (B trained, B evaluated) + (B trained, A evaluated) − (A trained, A evaluated)] in regret. A positive crossover penalty indicates worse transfer averaged in both directions. Data distributions and labels can change between menus. This cannot by itself identify a memorization mechanism. In raw files `seen` always denotes physical A and `unseen` physical B, including rows for `reverse_` fits. Read `crossover.csv` for explicit training and test menus.
5. **Do consequences matter beyond how often an action wins?** Compare counterfactual and win DPO on all test contexts. Both label rules remove state-sampling noise. Inspect `conflict_pairs.csv` for score ordering when the two objectives disagree on an eligible test pair. This diagnostic weights qualifying pairs equally and gives half credit for ties. Report counts and informative blocks. Empty support or few actual label changes make the comparison uninformative. Neither rule trains a calibrated probability or continuous utility predictor.

### Distinguishing intelligent selection from more frequent delegation

Use `assignment_gain` to measure how much expected utility a policy gains from matching its first actions to cases. Within each workload, physical GPU, regime, menu and seed, uniformly permute the first actions and apply each action's follow-up rule in the receiving case. Compute the mean exactly from action frequencies and the mean payoff for each action. Actual regret plus assignment gain equals shuffled regret. In this test the permutation stays within a workload and device. The exploratory first-run analysis used one global permutation per seed.

Compare with keeping, always asking, always testing option 1, a prior-weighted forecast, a preview-based information rule and train-only ridge regression. Ridge has more supervision. Inspect the change under a three-position cyclic letter remapping, the paid answer-withheld counterfactual, the independent-answer placebo and the loss from the follow-up rule. See [diagnostic definitions](DIAGNOSE.md). If the label advantage survives action permutation, or clarification rarely changes deployments, say so. The scope is a learned single decision in a measured simulator with known priors. No human feedback, human interaction, frontier policy or general safety outcome is measured.

## Evidence package

- `manifest.json`, `config.json`, `design.json` and `preflight.json` document identity, schedule and checks. `waves.jsonl` and `confirm.jsonl` retain hardware traces.
- `cases.jsonl`, `replication.jsonl`, `training_pairs.jsonl`, `reverse_cases.jsonl` and `reverse_labels.jsonl` preserve the complete decision tables. Reverse case identifiers are namespaced by file. Only the terminal and counterfactual columns train reverse fits.
- `fits/` contains the input and adapter hashes, run metrics and all legal logits. Adapter weights stay locally. `by_block_seed.csv` is the primary reanalysis table. `summary.csv`, `contrasts.csv`, `information.csv` and the other diagnostic files support the paper. `report.html` is the offline reading view.
- The ZIP contains the source and checksums for independent offline replay. Record deviations and inspect hardware details before sharing publicly. Preserve the earlier study separately.
