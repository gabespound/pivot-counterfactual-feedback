# PIVOT2 formal supplement

The principal comparison uses 1.5B models trained on A and evaluated on the primary test devices under the capacity regime on menu B at default prices. Negative regret differences favor expected-utility labels. The question here is how much of the observed difference survives reassignment of first actions within groups of four cases.

## Run the checks

Use Lean 4.19.0, Bash and Python 3.10 or later. The `lean-toolchain` file pins the version for elan. Standard libraries suffice. Run either command from this directory. The second command includes the first check and links the numerical certificate to the evidence.

```bash
bash verify.sh
bash verify.sh /path/to/PIVOT2-Evidence.zip
```

The full check ends with **Exact audit passed.** The recorded output is in `verification.txt`. The scripts build in a temporary directory. No GPU, model weights or network connection are needed once the toolchain and evidence are local.

## Why the shuffle can be evaluated exactly

Fix a training draw, workload block and physical GPU. Each of the four cases supplies one first action. Define U(i,j) to be the expected utility when case i receives case j's first action. The fixed continuation evaluates that action using the receiving case's observations. Distinguish donors by index even if several selected the same action.

Let O be the diagonal sum of U and M the sum of all sixteen entries. The observed mean utility is O/4. Each entry appears in six of the 24 permutation sums. Uniform reassignment therefore gives mean utility M/16. With reference utility z, observed regret is z − O/4, shuffled regret is z − M/16, and assignment gain is O/4 − M/16. Thus the observed regret contrast equals the shuffled contrast minus the gain contrast. This identity conditions on the action mix within each cell and does not remove selection across cells.

The four theorems in `Assignment.lean` use arbitrary integers in a common unit. Clearing denominators covers rational payoffs.

| Theorem | Kernel-checked statement |
|---|---|
| `numberOfAssignments` | The enumeration has 24 members. |
| `exhaustive` | Each four-donor assignment appears once if the indices are distinct and zero times otherwise. |
| `shuffle` | Summing the four-case scores over the enumeration gives 6M for every utility matrix. |
| `gap` | The signed two-policy decomposition holds for every pair of matrices and common reference. |

## Finite arithmetic

The published sample contains 1,260 matched cells across five seeds and 36 workload blocks. Device membership is read from the recorded test cases. This exact certificate applies to the published sample only. Each cell has four cases. Every saved primary expected utility is an integer multiple of 2⁻⁵⁶. Multiply each cell mean by 16 × 2⁵⁶ before summing. The common denominator D equals 1,452,681,095,804,627,189,760. Multiply each numerator by 100/D for utility points.

| Quantity | Exact numerator | Points |
|---|---:|---:|
| Expected-utility policy regret | 135841270193298381176 | 9.351073 |
| Terminal policy regret | 217337035964494376228 | 14.961098 |
| Observed regret difference | −81495765771195995052 | −5.610025 |
| Shuffled regret difference | −80279865762102355755 | −5.526324 |
| Assignment gain difference | 1215900009093639297 | +0.083700 |

In `Certificate.lean`, `primary_certificate` checks the literal block and seed totals, their common sum, and the 33/36 negative blocks and 5/5 negative seeds. `shuffle_certificate` checks the shuffled sum and its difference from the observed sum. `point_bounds` places the primary contrast strictly between −5.61003 and −5.61002 points and the retained fraction strictly between 98.5080% and 98.5081%. These are numerical bounds on fixed values. The paper reports separate bootstrap sensitivity ranges. The three certificate theorems depend on no axioms. `Axioms.lean` reports the dependencies of all seven proofs.

## What connects the arithmetic to the run

1. `export_bits.py` checks the SHA-256 digest of an ordered manifest covering `cases.jsonl` and the ten relevant 1.5B prediction files. Each manifest line contains the member SHA-256, two spaces, the full ZIP member name and a newline. This supports both the original results ZIP and the public evidence ZIP. It checks only these eleven members. The script selects the original letter map, reorders each logit vector by semantic action and supplies the preselected tie hashes. It writes unsigned decimal encodings of the binary64 utility and logit bits, plus case indices and tie ranks.
2. `Audit.lean` checks row order, dimensions, distinct tie keys, exact payoff divisibility and finite scores. It reconstructs all 10,080 choices by maximum logit with minimum tie key. It builds the matrices, checks the 24 permutation sums in each arm and cell, then checks all block, seed and arm totals against the certificate.
3. The kernel proves statements about the mathematical definitions and certificate literals. The link to the archive is an executable check. Trust extends to the field selection, hash inputs, exporter, compiler and runtime. The audit starts from the stored expected payoffs, preserving earlier rounding. It does not establish measurement validity, retraining fidelity, sampling assumptions, statistical interval coverage or external generalization.
