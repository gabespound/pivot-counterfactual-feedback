# PIVOT

**When should a policy ask for more information before changing a running system?**

A model managing an inference server can keep the current configuration, deploy an alternative, ask the operator about a constraint, or pay to benchmark a candidate. PIVOT measures throughput and latency on real GPUs. A simulator supplies the operator’s requirements, the cost of information and the consequences of each choice.

[Read the paper](paper-study2/paper/PIVOT2.pdf) · [First study](paper-study2/study/docs/FIRST_RUN.md) · [Second study](paper-study2/study/docs/PROTOCOL.md) · [Reproduce the results](paper-study2/README.md) · [Lean proofs](paper-study2/formal/README.md)

## What the two studies found

Within each study, two policies train on identical pairs of actions. They differ in how the winner is chosen. **Terminal** labels use one sampled constraint. **Expected-utility** (counterfactual) labels average over possible constraints, weighted by their probabilities.

| Recorded comparison | Terminal regret | Expected-utility regret | Difference |
|---|---:|---:|---:|
| [PIVOT](docs/PROTOCOL.md) · 0.5B, sampled latency limit | 11.78 | 6.63 | −5.15 |
| [PIVOT2](paper-study2/study/docs/PROTOCOL.md) · 1.5B, expected regret on unseen settings | 14.96 | 9.35 | −5.61 |

Regret is the gap from the best feasible deployment, in points. Lower is better. The rows use different tasks and endpoints. Compare columns within each row.

PIVOT2 expanded the test to two Qwen model sizes, five training seeds and 36 held-out workload blocks. Its 78 model jobs include frozen baselines and controls for how preference labels change. It also varies information costs and tests transfer to unseen configurations.

**Did the policy learn when to ask?** Shuffling the first actions among cases within each workload, device and seed preserved **5.53 of the 5.61 points** separating the policies. The expected-utility policy switched configurations less often. We found little evidence that it chose better moments to buy information within those groups. Simply keeping the current configuration scored 7.24 points.

## Try it on a CPU

From the repository root on Linux with Python 3.10+ and Bash, run either demo. Both use simulated measurements and scores. No downloads, accounts or GPU are needed.

```bash
bash run.sh demo
bash run.sh study2 demo
```

Open `runs/demo/report.html` or `paper-study2/study/runs/demo/report.html`. To check the published results instead, use the [evidence replay](paper-study2/README.md).

## Run on your GPUs

One compatible GPU can measure performance and train policies in sequence. The example uses the first local GPU. Choose an ID from `devices` or set `PIVOT_GPUS=0,1` for two GPUs. Remote measurements over SSH are optional.

```bash
bash run.sh devices
export PIVOT_GPUS=0
bash run.sh study2 plan
bash run.sh study2 setup
bash run.sh study2 study
```

The offline plan assumes one device. For a two-device estimate, add `--gpus 2` to `plan`. Live runs need Linux, a CUDA or Mesa Vulkan measurement backend, and a local PyTorch CUDA or ROCm training device. Setup can build llama.cpp and download Qwen checkpoints. For ROCm, existing environments, or prebuilt servers, read the [setup guide](docs/INSTALL.md) first.

| Task | PIVOT | PIVOT2 |
|---|---|---|
| Run tests | `bash run.sh test` | `bash run.sh study2 test` |
| Run the experiment | `bash run.sh pilot` then `bash run.sh study` | `bash run.sh study2 study` |
| Check progress | `bash run.sh status study` | `bash run.sh study2 status` |
| Replay saved results | `bash run.sh replay study` | `bash run.sh study2 replay` |

Repeat the original run command with the same device selection to resume. Each study writes its own `runs/` and `return/` directories under its project root. For a new replication, use a fresh tag such as `bash run.sh study2 study --tag trial`. See [GPU selection](docs/INSTALL.md), [policy training](docs/POLICY.md) and [PIVOT2 model comparisons](paper-study2/study/docs/SCALE.md).

The recorded results describe the original experiments. New hardware, training precision or device roles can change the estimates. The [MIT license](LICENSE) covers the software. Model weights remain subject to their own terms.
