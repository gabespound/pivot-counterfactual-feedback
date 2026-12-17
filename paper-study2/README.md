# Do expected-utility labels teach a policy when to seek information?

Gabe Spound · PIVOT2 · Research preprint

[Read the paper](paper/PIVOT2.pdf) · [Study plan](study/docs/PROTOCOL.md) · [Primary estimates](stats/check_primary.txt) · [Lean verification](formal/README.md)

An inference server can ask the operator about an uncertain constraint, test a configuration or choose a deployment immediately. We trained two sizes of Qwen policy with matched action pairs. One label compares the realized outcomes in a sampled state. The other averages outcomes across possible states before choosing the winner. The serving measurements are real. The operator and decision consequences are simulated.

## Key results

| 1.5B policy on held-out configurations | Observed regret | Regret after action reassignment |
|---|---:|---:|
| Expected-utility labels | 9.351 | 9.120 |
| Sampled terminal labels | 14.961 | 14.646 |
| Paired difference | −5.610 | −5.526 |

Lower regret is better. The 95% workload-block interval for the primary difference is [−6.65, −4.58] points. The difference favors expected utility for 33 of 36 blocks and all five training seeds. The 1,008 cases recur across seeds.

Holding the number of each action fixed within a workload, GPU and seed leaves about 98.5% of the difference intact. This limits the evidence for better targeting *within those groups*. An exploratory replay points to the rare use of immediate switches. Always keeping the current configuration earns 7.24 regret points. A ridge regression with richer supervision earns 4.10. Neither result supports a blanket recommendation to deploy the language model.

## Reproduce the result on a CPU

Download **PIVOT2-Evidence.zip** from the accompanying release. Leave it zipped alongside the PIVOT directory. On Linux with Bash and Python 3.10 or later, run the following commands from this directory. Adjust the path if you saved the evidence elsewhere.

```bash
bash reproduce.sh ../../PIVOT2-Evidence.zip
bash reproduce.sh ../../PIVOT2-Evidence.zip --full
```

The first command verifies the archive digest, reconstructs the primary and remeasurement comparisons from request times and logits, and checks the supplementary calculations against the stored JSON. The second includes the first, runs the original study verifier and replay in temporary storage, and checks the earlier PIVOT study and pilot separately. No inference server, network or GPU is needed. See [the independent check](replication/check_primary.py) for the reconstruction. Values in the machine records are in native utility units. The paper multiplies differences by 100.

For the exact certificate and permutation proofs, install Lean 4.19.0 and run the following command.

```bash
bash formal/verify.sh ../../PIVOT2-Evidence.zip
```

The Lean kernel checks seven theorems. A separate executable checks the stored utilities and logits against the certificate. The proofs do not validate data acquisition or statistical assumptions. [Read the scope and trust assumptions](formal/README.md).

For figures, the tested packages are NumPy 2.3.5 and Matplotlib 3.10.8. Regeneration replaces the figure PDFs and plotting tables. The paper also builds directly from the bundled figures and bibliography with a standard TeX Live installation.

```bash
python3 replication/figures.py ../../PIVOT2-Evidence.zip
(cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error PIVOT2.tex)
```

## What is in this release?

- [study](study/) contains the configurable runner for new measurements, model fitting, tests and analysis. Start with `cd study && bash run.sh demo` for a synthetic check. The [device guide](study/docs/FLEET.md) explains single and multiple GPU runs. The portable runner is a revision of the experiment software. The evidence ZIP preserves the original run for exact replay.
- [Training and scoring](study/docs/SCALE.md) use isolated workers selected from the local inventory. The measurement host is configurable and the transfer split is optional. Adapter weights and a full failed-attempt history are outside this release.
- [replication](replication/) includes the independent primary check, diagnostics, figure generation and a [record of public metadata changes](replication/PUBLIC.md). The public evidence ZIP contains the raw request measurements, cases, labels, model scores and study report. Two earlier studies remain separate inside it.
- [stats](stats/) includes the primary rows, sensitivity checks and calculated contrasts. The exact study endpoint is the single primary row in the archive's `runs/study2/contrasts.csv`.
- [paper](paper/) contains LaTeX, references and figures. Appendix A explains changes from the single-GPU training plan. The local analysis plan has no verified public registration timestamp. Training seed and hardware effects cannot be separated.

Evidence SHA-256

```text
f62ab1955f85b73b47cd8d775d36f56a9674a467cd59a357cb2cc8af9b42eaa5  PIVOT2-Evidence.zip
```
