# PIVOT 2 in the research literature

**Research question.** When labels average over plausible constraints, does a policy learn to ask or test in the right cases, or does it simply use a profitable action more often?

The distinction matters because the first run’s forecast was already strong. A policy can gain by delegating more decisions to the fixed rule behind “ask” even when revealing the constraint rarely changes the deployment. The first run motivated the follow-up. Keep it separate from the new evaluation.

## Preference targets and controls

- Rafailov et al. (2023), [Direct Preference Optimization](https://arxiv.org/abs/2305.18290), supply the training objective. PIVOT uses single-token decisions with a shared prompt and a frozen reference. The experimental intervention changes the source of the preferred action.
- Siththaranjan, Laidlaw and Hadfield-Menell (2024), [Distributional Preference Learning](https://arxiv.org/abs/2312.08358), examine how hidden context changes preference aggregation. Shirali et al. (2025), [Direct Alignment with Heterogeneous Preferences](https://arxiv.org/abs/2502.16320), study how information about types affects direct alignment. PIVOT supplies the state probabilities and computes both payoffs. It cannot show how to infer latent preferences from human votes.
- Ray Chowdhury, Kini and Natarajan (2024), [Provably Robust DPO](https://arxiv.org/abs/2403.00409), analyze random label corruption. In PIVOT, a perfectly accurate observation can favor the wrong action for the ex ante objective. Randomizing the same number of reversals tests their placement. Matching the utility gap also controls how close the contests are. Neither control establishes that the measured labels were erroneous.
- Han, Goyal and Ma (2026), [Which Pairs to Compare for LLM Post-Training?](https://arxiv.org/pdf/2606.19607), study how pair selection influences downstream performance. Even a matched comparison can depend on how pairs were selected. Report disagreement counts on the retained pairs and disclose all use of both states during selection.

**Why the win comparison matters.** Suppose A beats B by 0.03 with probability 0.8 and loses by 0.40 otherwise. A wins 80% of the time, yet its expected advantage is −0.056. Both exact rules eliminate the random state draw. Comparing their preferred actions tests whether accounting for consequences helps. A binary target still discards the size of the gap after deciding the winner.

## Asking, testing and behavioral shortcuts

- Dong et al. (2026), [Value of Information](https://arxiv.org/abs/2601.06407), compare the benefit of asking with its communication cost. Nguyen-Hien et al. (2026), [Rational Clarification](https://arxiv.org/abs/2609.37588), consider alternatives including later corrections. Here the policy can also buy performance information. Asking may beat immediate deployment yet lose to a benchmark. State which alternative defines the comparison.
- Li, Wu and Meng (2026), [CIGAsk](https://arxiv.org/abs/2609.24290), train both when and how to ask. PIVOT models a perfect answer and fixes the follow-up rule. A gain measures the value of this particular decision procedure. It says little about the quality of a learned conversation.
- Liu et al. (2025), [CostBench](https://arxiv.org/abs/2511.02734), study adaptation to changing tool costs in multi-step planning. PIVOT changes each displayed fee for matched decisions. Report whether changed actions actually improve net utility compared with holding the original action fixed. A lower purchase rate alone cannot establish optimality.
- Yang et al. (2026), [Spurious Tool Use](https://arxiv.org/abs/2609.16268), test shortcut learning with irrelevant cues. Shi et al. (2025), [Judging the Judges](https://arxiv.org/abs/2406.07791), distinguish position consistency from repeatability. Check action identity after remapping answer letters. Assess whether matching actions to cases adds value beyond the policy’s marginal action frequencies. A zero average gain can also conceal offsetting helpful and harmful decisions.

## Transfer and inference

- Yeon, Rank and Andriushchenko (2026), [InferenceBench](https://arxiv.org/abs/2607.20468), evaluate open-ended server optimization. Younesian et al. (2026), [AgentKernelArena](https://arxiv.org/abs/2605.16819), test kernel optimization on unseen configurations. PIVOT holds out serving parameter combinations and evaluates a bounded choice among existing options. Transfer on these menus cannot establish general optimization ability. The optional device transfer comparison holds out measurement devices from the training cases. It asks a different question and requires at least one primary and one held-out device.
- Miller (2024), [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640), §2.2, explains why correlated questions inflate apparent sample size. Here the common workload block links methods, devices, prices and prompt variants. Keep these matched during resampling. Show seed results separately. Repeating measurements on the same hardware checks stability over time. It does not create independent hardware samples.

This targeted reading list leaves priority and novelty open. Two checkpoints from one family support a paired size comparison only. Retain null results and separate new exploratory analyses from the frozen local plan.
