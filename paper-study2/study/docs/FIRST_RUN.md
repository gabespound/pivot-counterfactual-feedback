# What the first PIVOT run shows

**The expected-utility labels reduced mean regret by 43.7% relative to sampled-outcome labels. The strongest competing explanation is a change in how frequently the model chooses each action.** A simple rule using preview measurements still did better. A claim about learning *when* to ask needs further evidence.

## Reconstructed comparison

These counts and estimates come from the archived first study. New replications derive their counts from the selected devices and workload blocks.

The original plan compared two Qwen2.5-0.5B-Instruct policies trained by direct preference optimization on identical action pairs. CF ranks the actions by mean utility over two possible latency limits, weighted by their probabilities. Terminal ranks them under one sampled limit. The evaluation uses the sampled limit and neutral prompts. Regret is one minus utility, so lower is better.

| Evaluation | Cases | CF | Terminal | CF − terminal | 95% block range | Blocks favoring CF | Always ask¹ | Preview forecast |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| Primary test | 1,344 | .06625 | .11777 | −.05152 | [−.06164, −.04096] | 12/12 | .04736 | .03416 |
| Remeasurement | 1,344 | .07987 | .12201 | −.04214 | [−.05040, −.03399] | 12/12 | .06689 | .05351 |
| Device transfer | 192 | .07785 | .12831 | −.05046 | [−.07093, −.03108] | 11/12 | .05828 | .04483 |

¹ Always ask is an exploratory replay using the original fee and follow-up rule. The forecast uses preview throughput weighted by estimated feasibility under the prior, at no fee.

- Primary test latency violations averaged 1.64% for CF and 5.68% for terminal. The contextual bandit had fewer violations (0.72%) and higher regret (.08395) than CF. It tested a candidate in 94.6% of decisions.
- The paired primary differences for seeds 101, 202 and 303 were −.04655, −.08060 and −.02742. Leaving out any one block put the overall difference between −.05505 and −.04947.
- All intervals use 2,000 paired resamples of 12 deliberately chosen workload blocks after averaging seeds. They describe sensitivity to the workload mix on these fitted policies. The 1,344 cases reuse measurements. The confirmation pass rescores the same deployments. The transfer comparison changed both hardware and backend. These are limited checks on generalization.

## Did CF learn which cases warrant clarification?

The following analyses were added after seeing the results. They use no refitting.

1. **Action frequencies.** CF asked on 65.0% of primary cases and immediately deployed a candidate on 4.5%. Terminal did so on 39.4% and 24.2%. To evaluate the same action frequencies without matching choices to situations, uniformly reassign each policy’s six first actions across all test cases within seed. Compute the exact mean over permutations by multiplying each action frequency by that action’s all-case mean regret and summing. Follow-up rules still use the receiving case’s observations.
2. **Result of the reassignment.** CF regret rises to .07176, terminal to .12301. Their gap remains −.05125. The observed gap minus this frequency-only gap is −.00028, with a 95% block range of [−.00623, +.00589], re-estimating both the frequencies and action risks on each draw. The corresponding residuals are +.00162 on remeasurement and +.00118 on transfer. Both policies may use context. Their *relative* gain from matching actions to cases is uncertain.
3. **Information content.** Revealing the strict versus loose limit changes the fixed ask rule’s deployment in just 40 of 1,344 primary cases. Under the sampled limit, the ask rule differs from the preview forecast only 13 times. In a replay, replace every chosen ask with the prior-based forecast, retaining the .015 fee and the zero floor. The CF versus terminal gap stays at −.05150. This removes the answer’s influence while keeping first choices fixed. It does not measure how a retrained policy would respond.

## Checks that motivated the follow-up

- **Training signal.** The hardware pilot changed 11 of 118 labels. The separate main study changed only 48 of 1,307 (3.67%, below the plan’s 5% caution threshold) after 37 shared exclusions. Both arms used pairs selected with access to both states. Of 100 pairs with opposite rankings across states, 46 had a 50/50 win probability. Only 23 of the remaining 54 favored different actions by win probability versus expected utility.
- **Direction.** Of the 48 changes from terminal to CF, 22 shifted from deploy to test, 11 from deploy to ask, 7 from ask to test, 4 from keep to ask, 2 from ask to keep, 1 from deploy to keep and 1 between deployment alternatives. Random reversals can change these frequencies differently.
- **Position sensitivity.** The separate critic chose the second position (Y) in both orders on 4,174 of 4,416 prompts, including 1,342 of 1,344 training prompts. Only two stable training votes remained, so critic DPO was omitted. This cannot separate letter preference from position effects. Terminal seed 202 selected letter A in 1,145 of 1,344 neutral primary cases. Averaging tied top logits uniformly instead of choosing the earliest letter leaves a similar overall gap (−.05158).
- **Measurement stability.** Across 504 paired GPU/configuration/target cells, median absolute relative change was 1.28% for throughput and 1.31% for time to first token. Changes exceeded 10% in 54 and 56 cells respectively. Three of 11,520 original waves had client starts over 5 ms apart, including a 6.54 s spread in a training wave. All waves were retained. The 1,512 confirmation waves had a maximum spread of 1.70 ms.

## Reproduce from the original return ZIPs

The public evidence ZIP includes two earlier results archives under `earlier/`. Extract the outer ZIP and leave those two files compressed. From `paper-study2/study/`, point `EARLIER` at their directory. The audit uses Python 3.10+ without GPUs.

```bash
EARLIER=/path/to/extracted-evidence/earlier
python3 tools/audit_original.py "$EARLIER/PIVOT-study-results.zip" \
    "$EARLIER/PIVOT-pilot-results.zip" > first-run-audit.json
```

The script checks archive hashes, rebuilds utility tables from measurement summaries and request timings, and recomputes the contrasts from saved logits. It compares the estimates and interval endpoints against the original exports. The bundled v1 source is never executed. The synthetic demo is excluded, and the pilot stays separate. Archive integrity checks cannot establish provenance or reproduce training.
