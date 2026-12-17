# How much does the answer help?

A decision to ask combines two mechanisms. A truthful reply reveals the hidden state. A fixed preview rule interprets this reply and chooses a configuration. An apparent improvement can reflect the value of the answer, an unreliable alternative, or a change in how often the model delegates. These controls separate those contributions within the simulator. None identifies effects on real operators.

## Two additional policies

Both policies use the same rounded features available in the new task prompts. They never see held-out scores, alternative target samples, the sampled hidden state, action letters, IDs, or table lookups indexed by configuration name as predictors. Both select a semantic action directly. They run on the new task, which supplies explicit numeric features. The replication of the older task is separate.

**Preview value of information** (`preview_voi`) assumes each preview ratio transfers exactly to the target. In each state, divide each feasible preview throughput by the fastest feasible preview throughput and set violations to zero. Take the expectation under the stated prior for each immediate action. Compare these estimates with the utility of asking under that same deterministic assumption, one minus the clarification fee. Break ties in favor of immediate action, then current, option 1, option 2. This differs from the simpler forecast, which maximizes the prior-weighted feasible *raw* preview throughput. Given this proxy, testing would lead to a known immediate action with a nonnegative fee, so testing cannot improve the optimum.

**Ridge regression** (`ridge`) is a train-only, full-information comparison with stronger supervision than paired DPO. It uses all new-task training cases before pair selection or exclusions. Each case provides two rows, one per candidate, with candidate-specific features in the first position and the other alternative in the second. Predictors include workload sizes, GPU family, current measurements, relative preview rates and latencies, probabilities of preview feasibility, prior, constraint regime, reservation indicators, batch and slot settings, and how concurrent capacity and queueing change between preview and target. See `_features` in `pivot/diagnose.py` for the complete list.

The device family is an anonymous group for devices sharing a model and backend. Learn the list of groups from training rows alone. Encode one indicator per group, omitting one reference group. A single training family contributes no indicators. An unseen family has every indicator zero, so the fitted family adjustment matches the reference. No held-out measurement determines a feature column.

Fit nine target columns measuring the expected utility change relative to keeping the current setting. One column scores the candidate's immediate deployment. Four score asking at fees 0.003, 0.015, 0.06 and 0.20. Four score testing the candidate at fees 0.006, 0.04, 0.09 and 0.20. The simulator's follow-up rule does not depend on fees, so the training targets reprice the same deployments exactly, with the zero floor applied before averaging over the two states. The fit has access to the entire training payoff table. This additional information makes it a useful engineering benchmark. Its score does not measure the effect of a different labeling scheme.

Standardize each feature by its training population standard deviation, dropping constant columns. Minimize mean squared error plus 0.03 times the squared coefficient norm for each target. Leave the intercept unpenalized. Use piecewise linear interpolation for new fees and a short linear extrapolation to zero. Average predicted ask gains across the two candidate rows. Select the greatest predicted gain among the six actions with keep anchored at zero. Exact ties follow the order keep, deploy 1, test 1, deploy 2, test 2, ask. No fitting uses held-out data.

## Clarification replay

The diagnostic table uses center-price cases only. Every row groups one split, configuration menu and constraint regime. Means weight cases equally. `n` counts decisions and `n_blocks` counts workload blocks. These are descriptive comparisons on shared cases. Neither price variants nor remapped letters add observations. During remeasurement all commitments, including the decision the rule would make under each possible answer, stay fixed. Only their payoffs change.

Let `p(z)` be the stated prior, `a(z)` the preview rule's selected configuration when told state `z`, `f` its choice under the prior, and `c` the ask fee. For a deployment `d`, write `U(d,z)` for cost-free normalized utility from the held-out table. Write `V(d,z) = max(0, U(d,z) − c)`.

| Field | Interpretation |
|---|---|
| `ask_change_rate` | Fraction with different deployments under strict and loose answers. |
| `ask_utility` | Truthful answer, `A = E_z V(a(z),z)`. |
| `prior_paid_utility` | Withhold the answer but pay the same fee, `P = E_z V(f,z)`. |
| `placebo_utility` | Give an independent answer drawn from the same prior, `Q = E_{z,y} V(a(y),z)`. Average exactly over the four world × answer cells. |
| `forecast_utility` | Immediate prior forecast, `F = E_z U(f,z)`. |
| `best_fixed_utility` | Hindsight target performance with state unknown, `M = max_d E_z U(d,z)`. This is an oracle diagnostic, unavailable at decision time. |
| `answer_gain_vs_prior` | `A − P`. Gain from revealing the state to the fixed rule while holding the fee fixed. |
| `answer_gain_vs_placebo` | `A − Q`. Includes harm from misleading the rule with an unrelated answer. |
| `ask_gain_vs_forecast` | `A − F`. Net improvement over immediately taking the forecast action. |
| `ask_gain_vs_best_fixed` | `A − M`. Net improvement over the best fixed deployment with access to target measurements. |
| `ask_beats_fixed_rate` | Fraction of cases with `A > M + 10⁻⁹`. |
| `perfect_state_net_gain` | `1 − c − M`. Gain from a perfect answer with perfect execution once target performance is known. |
| `followup_loss` | `1 − c − A`. Loss from using the preview rule after a truthful answer. |
| `forecast_loss` | `M − F`. Loss from acting on the preview forecast. |

The identity `A − F = (1 − c − M) − (1 − c − A) + (M − F)` explains why a policy can appear to benefit from asking when the forecast is weak. Compare the paid prior with the independent answer before interpreting a placebo contrast. The observed gain from a truthful reply depends on how the rule acts on it. A nonpositive gain under that rule does not establish that the hidden state has no value.
