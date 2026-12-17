# PIVOT 2

**Does preference training teach a model when to buy information?** A controlled experiment using physical inference measurements, simulated operator constraints and six possible first actions.

Start with [the original findings](docs/FIRST_RUN.md) and [the prospective protocol](docs/PROTOCOL.md). This package runs a fresh replication of the first comparison and five mechanism tests. A negative or inconclusive result is a valid outcome. Keep every seed and report the simple baselines.

## Run from the RTX 3080 desktop

Extract the ZIP to a new folder beside the original PIVOT directory. Keep both machines awake. Leave the RTX 3080 and seven AMD cards free of other workloads. The supported cluster has three RX 7900 XTX and four Radeon VII cards. The desktop RX 9070 XT is excluded. No cloud host or external inference API is used.

1. From the new project directory verify the release, review the frozen plan, run the tests and make a synthetic report. Python 3.10+ is required. Four optional CPU training tests can skip without local ML packages. The demo is separate and safe to repeat.

```bash
cd ~/Downloads/PIVOT2
sha256sum -c SHA256SUMS
bash run.sh plan | tee plan.txt
bash run.sh test && bash run.sh demo
```

2. Use the same **working SSH login** as the first run. Replace `USER@HOST` with the actual login. Use the IP address if the alias does not resolve. The SSH check should succeed without a password prompt. The host key must already be trusted.

```bash
export PIVOT_CLUSTER='USER@HOST'
ssh -o BatchMode=yes "$PIVOT_CLUSTER" 'python3 --version && command -v vulkaninfo'
```

3. Start or resume the real run. `all` performs setup, preflight, measurements, training, analysis, replay and packaging. Running `setup` separately is optional. The command below appends to the same log on resume.

```bash
nohup bash run.sh all >>pivot2.log 2>&1 </dev/null &
tail -f pivot2.log
```

Press Ctrl+C to exit the log viewer. From this directory use `bash run.sh status` to check completed stages and jobs. If interrupted, restore the SSH variable in the new shell and repeat step 3 from the same directory. Leave the source, configs, caches and run directories in place. Do not start a second coordinator.

4. Wait for **Verified result ZIP**. Open `runs/study2/report.html` locally and send back only **`return/PIVOT2-study2-results.zip`**. Keep the local run directory, including adapters, in case more evaluations are needed. There is no automatic upload. The demo ZIP contains synthetic records and must stay out of the paper.

## Budget and recovery

Allow about one to two days as an initial planning estimate extrapolated from the first run. The larger model has no physical timing on this machine yet. A slow build, network delay or lower training throughput can extend the run. Budget roughly 15 GB of free desktop space if reusing the old environment, more than 30 GB for a fresh install and about 10 GB on the cluster. Keep extra space for local backups.

- The launcher looks for `../PIVOT` or the path in `PIVOT_PREVIOUS`. It reuses verified binaries, weights and a compatible training environment. It never imports earlier measurements as new data. The main new download with warm caches is about 3.09 GB.
- The RTX 3080 first trains and reloads a disposable adapter for each checkpoint. All eight cards run a short separate hardware trial. These checks happen before the long measurement stage.
- Eight devices measure the same workloads concurrently. Each finishes at its own pace. During training on the 3080, the AMD workers independently remeasure the held-out targets and then stop. The scheduling avoids contaminating timings with additional GPU work.
- An interrupted configuration or model fit repeats from its beginning. Completed configurations and fits are verified before reuse. No automatic fallback selects another GPU. For installation and failure details see [host setup](docs/FLEET.md) and [policy setup](docs/SCALE.md).
- The local plan hash covers code, tests, configurations, license and technical documents. If desired, deposit the original release and plan hash with a timestamp before launching. A local hash alone does not constitute public preregistration.

## What the results contain

The return ZIP includes the analysis code, protocol, hardware and model metadata, wave and request timings, decisions in both possible worlds, labels, unrounded legal-action scores, fit summaries, CSVs and an offline HTML report. It excludes SSH settings, installation caches, server logs and model weights. Inspect the hardware metadata and timestamps before any public release.

To verify the returned data without GPU access, run the following from the project root. The ZIP extracts directly into the specified empty replay folder.

```bash
bash run.sh verify return/PIVOT2-study2-results.zip
mkdir replay-study2
unzip -q return/PIVOT2-study2-results.zip -d replay-study2
(cd replay-study2 && bash run.sh replay study2)
```

Replay reconstructs the design, labels, model inputs, decisions and analysis from measurements and frozen scores. It cannot certify who generated those scores. For a training rerun retain the exact environment and local adapters. A rerun tagged with `--tag` uses the same design and seeds. Never select the best run.

For a paper, consult [the five contrasts and interpretation limits](docs/PROTOCOL.md), [information-value controls](docs/DIAGNOSE.md) and [related work](docs/RELATED.md). The original two measured ZIPs are needed only for the optional first-run audit.
