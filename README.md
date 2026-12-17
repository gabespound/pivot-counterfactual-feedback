# PIVOT

**When should a model test an idea, ask the operator, or leave a working system alone?**

An experiment in learning judgment under uncertain objectives. Real GPU measurements determine how deployment choices perform. A controlled task generator supplies the operator's latency requirement, the information available to a policy and the cost of obtaining more. Train a small policy with two forms of preference feedback and a contextual bandit, then evaluate the committed decisions on new workloads and a second hardware pass.

This directory contains the code, frozen default study design and offline analysis. There are no measured findings in the distribution. The demonstration is synthetic. No model API key, cloud GPU or account with a training service is needed.

## Start on the RTX 3080 desktop

Extract into a fresh, persistent directory. Use an **idle** 3080 and an idle seven-card cluster. Stop or pause other inference workloads on those cards yourself. The launcher leaves existing services alone. Keep both systems awake. Use the normal account that owns your SSH key. No root permissions are needed to run the study.

```bash
cd ~/Downloads
unzip PIVOT.zip
cd PIVOT
bash run.sh test
bash run.sh demo
bash run.sh plan
```

These commands use Python's standard library. The tests include local loopback sockets. Three extra training tests require the ML packages and may show as skipped before setup. The demonstration writes `runs/demo/report.html`. Open it locally if you want to preview the tables and verify the workflow. Its scores are artificial.

### First hardware run

The desktop must already trust the cluster host key and be able to sign in without a password prompt. Use the following commands in the extracted directory. Set `PIVOT_CLUSTER` to your working SSH alias or `user@host`, for example `gabe@10.77.0.4` if that is your cluster login. SSH port and identity settings can live in your normal SSH config.

```bash
export PIVOT_CLUSTER=gpu-cluster
ssh -o BatchMode=yes "$PIVOT_CLUSTER" 'python3 --version && command -v vulkaninfo'
bash run.sh all
```

`all` prepares both hosts, checks the hardware, runs a real pilot, runs the full study, replays the scores and verifies both result archives. A pilot failure stops the sequence. The pilot is a technical check. The launcher will continue even if the pilot shows little statistical signal.

For a long unattended run, **instead of** the foreground `all` command, use the following after setting the SSH target. Keep the same working directory for the lifetime of the study.

```bash
nohup bash run.sh all >pivot.log 2>&1 </dev/null &
echo "$!" > pivot.pid
tail -f pivot.log
```

Ctrl+C in `tail` only closes the display. Look for `Verified result ZIP` for **study**. Both the pilot and study print this message. The pilot can help you estimate the time for the longer prompts and multiple training seeds. Elapsed time depends on your drivers, clock speeds, queued clients, compilation and download bandwidth. There is no measured runtime estimate for these physical hosts yet.

### What needs to be installed

| Host | Requirements |
| --- | --- |
| Both | Linux x86-64, Python 3.10+, Git, CMake 3.22.1+, Make, C++ toolchain, HTTPS access on first setup. The remote login shell must accept POSIX syntax and have a quiet noninteractive startup. |
| CachyOS desktop | OpenSSH client, NVIDIA driver compatible with CUDA 12.8, `nvidia-smi`, `nvcc` for the CUDA server, and either `uv` or Python 3.11/3.12 with `venv` and `ensurepip`. |
| Ubuntu cluster | Key-based SSH, `tar`, `gzip`, amdgpu, access to the seven render nodes, recent Mesa RADV and Mesa device-select layer, Vulkan development files, `vulkaninfo`, `glslc`, SPIR-V headers. |

Plan for roughly 30 GB of free desktop space and 10 GB on the cluster, plus headroom for caches and repeated runs. These are planning estimates. Setup builds pinned llama.cpp on each host and downloads a roughly 1.12 GB Qwen GGUF to each. Desktop setup installs PyTorch and training dependencies into `.local/venv` and downloads the separate 0.5B policy. First-time setup contacts GitHub, Hugging Face, PyTorch and PyPI, and may download a Python runtime via uv. No system packages, driver settings or services are modified by the launcher.

For package names, supported overrides and offline caches, read [inference setup](docs/INSTALL.md) and [training setup](docs/POLICY.md). For example, set `PIVOT_JOBS=2` to reduce parallel compilation. To supply compatible binaries or models, use absolute paths in `PIVOT_DESKTOP_SERVER`, `PIVOT_CLUSTER_SERVER`, `PIVOT_DESKTOP_MODEL`, `PIVOT_CLUSTER_MODEL` and `PIVOT_POLICY_DIR`. Cluster paths refer to the remote host. Default weights are preferred. A different GGUF changes the study.

## What runs where

| Phase | 3 × RX 7900 XTX and 4 × Radeon VII | RTX 3080 |
| --- | --- | --- |
| Measurement | Seven isolated Vulkan servers run in parallel. Each measures every configuration. | A CUDA server measures the same shapes for the separate transfer evaluation. |
| Judging and training | Each card handles blind model judgments, with two scheduling shares per XTX and one per VII. | Fresh Qwen2.5-0.5B policy runs for the frozen baseline, both DPO conditions and REINFORCE. |
| Confirmation | All seven remeasure the test workloads with fresh prompts and a new schedule. | Remaining training and any optional preference arms. |
| Analysis | Remote workers exit. | CPU verification, summaries, HTML and ZIP export. |

Every requested card has a dedicated worker during measurement. Later phases overlap when their inputs are ready. Some phases are single-card or CPU-only, and faster cards can finish earlier. The protocol uses single-client as well as concurrent waves. Artificial background work to fill idle time would bias latency. No utilization percentage is guaranteed.

The desktop uses a CUDA-only build with the 3080 selected by UUID. Vulkan is disabled in those worker processes. The cluster uses Vulkan with one PCI address selected and verified per child. There is no worker for the RX 9070 XT or A100. When any expected GPU is missing, ambiguous or incorrectly isolated, the run stops. A server must report full layer offload. The runner never switches hardware to finish.

## Monitor, recover and reproduce

Run these commands on the desktop. They can be used separately.

| Command | Purpose |
| --- | --- |
| `bash run.sh setup` | Build or recheck both hosts and the private training environment. |
| `bash run.sh doctor` | Check an existing installation, selected devices, binary flags, artifacts and PyTorch visibility. |
| `bash run.sh pilot` | Prepare and run only the short hardware pilot. |
| `bash run.sh study` | Prepare and run the main experiment. |
| `bash run.sh status pilot` or `bash run.sh status study` | Show completed fits, local benchmark progress and active remote stages. |
| `bash run.sh replay study` | Recompute the reward and report files for comparison, without GPUs or network. |
| `bash run.sh pack study` | Recheck results and rebuild the return ZIP. |
| `bash run.sh verify return/PIVOT-study-results.zip` | Check the ZIP entry list and SHA-256 digests. |
| `bash run.sh study --tag r2` | Collect another pass under `runs/study-r2`. A tag changes storage identity. Seeds and workload shapes remain fixed. |

- **Resume** by repeating the interrupted command in the same directory with the same tag. Keep `.local/workspace`, `runs/` and the remote directory shown during startup. The remote path contains both a code hash and a workspace ID. A new extraction creates a new workspace.
- Remote stages detach and can keep running after a network drop or desktop interrupt. The coordinator retries dropped SSH connections and reconnects to completed work. It caches complete GPU/configuration sweeps, individual judgments and entire method/seed fits. An interrupted sweep or unfinished fit restarts at that boundary. SSH during initial setup may require running the same command again.
- A changed binary, driver, input, code or protocol can invalidate a run. Preserve the original directory for replay. Use a new tag for additional measurements. Avoid launching another experiment from a second copy on the same cards.
- On a failure, check the end of `pivot.log` and the matching per-stage directory under `runs/<name>/_host/`. The remote copy is under the printed private project path. Remote worker exceptions are in `_host/cluster/<stage>/launcher.log`. For a failed build, check compiler and driver compatibility. For an out-of-memory error, first release other jobs on the expected card. Do not disable device guards.
- Optional desktop training tests after setup can be run with `.local/venv/bin/python -m unittest discover -s tests -v`. To add your own timed feedback after automatic execution, see [the protocol](docs/PROTOCOL.md).

## Return for paper analysis

**Send back `return/PIVOT-study-results.zip`.** If convenient, include `return/PIVOT-pilot-results.zip` separately and describe interruptions, background load, thermal throttling or changes to defaults. Keep the original working directory in case checkpoints are needed. Never send a demo archive as measured evidence.

| Inside the study archive | Contents |
| --- | --- |
| `runs/study/report.html` | Offline primary, transfer and hint comparisons, method behavior, confidence intervals and workload detail. |
| `runs/study/confirmation/report.html` | Same commitments evaluated on the second AMD pass. |
| `summary.csv`, `contrasts.csv`, `behavior.csv` | Machine-readable estimates, paired differences, actions and seed-level checks. |
| `waves.jsonl`, `confirm.jsonl`, `cases.jsonl`, `votes.jsonl` | Measurement traces, task construction, potential outcomes and blinded judgments. |
| `fits/`, `results.jsonl`, `diagnostics.json` | Training-input digests, training statistics, action logits, decisions, regret and label disagreement. |
| `manifest.json`, `config.json`, `plan.md`, source, tests, `SHA256SUMS` | Provenance, study plan, runnable replay and integrity checks. |

Only the listed project data and source categories are packaged. The export includes PCI addresses, driver and software versions, timings, timestamps, synthetic prompts and any human labels used for training. It excludes host login configuration, GPU UUIDs, model weights, adapters, virtual environments and raw server logs. Review your own source changes before sharing. There is no automatic submission or upload.

A reviewer can extract the result ZIP in an empty directory and run `bash run.sh replay study` with Python 3.10+ and no ML dependencies. Use the recorded desktop Python version for strict byte-for-byte comparisons across runtimes. Replay reconstructs cases and training input digests, scores recorded policy predictions, and compares the tables and reports. Remeasurement and training require the actual hardware.

Read [the study plan](docs/PROTOCOL.md) before interpreting any outcome. A null or adverse result belongs in the analysis. This is an empirical research package. Whether a paper is warranted depends on the measurements, baselines, novelty assessment and further replication.

## PIVOT2 — Do expected-utility labels teach a policy when to seek information?

The second study extends PIVOT across 78 model jobs, two model
sizes, five training seeds, and 66,672 GPU measurement waves.

Expected-utility feedback reduced regret by 37.5%, although
98.5% of the improvement survived within-group action reassignment.

- [Research paper](paper-study2/paper/PIVOT2.pdf)
- [Replication instructions](paper-study2/README.md)
- [Experimental protocol](paper-study2/study/docs/PROTOCOL.md)
- [Lean formal verification](paper-study2/formal/README.md)
- [Statistical results](paper-study2/stats/)

