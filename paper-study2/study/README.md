# PIVOT2 experiment

Does changing the way preferences are labeled help a policy recognize when a question or benchmark is worth its price? This second study tests label controls, the value of a truthful answer, price sensitivity, model size and transfer to unfamiliar settings.

[Protocol](docs/PROTOCOL.md) · [Earlier results](docs/FIRST_RUN.md) · [Hardware selection](docs/FLEET.md) · [Training](docs/SCALE.md) · [Decision controls](docs/DIAGNOSE.md)

Run the following from this directory with Bash and Python 3.10+ on Linux. From the full repository root, use `bash run.sh study2` in place of `bash run.sh`.

```bash
bash run.sh test
bash run.sh demo
bash run.sh plan
```

The demo generates synthetic inputs and scores. Open `runs/demo/report.html` to inspect its output. Use the paper's separate evidence archive to reproduce the published estimates.

## New hardware run

```bash
bash run.sh devices
export PIVOT_GPUS=0
bash run.sh setup
bash run.sh study
```

A single supported device can serve the measurement model and train both policies sequentially. The full study uses 12 serving configurations and 60 workload blocks. Each measurement device adds 7,200 initial waves. Each primary device adds 1,296 remeasurement waves. The 78 policy jobs include two frozen baselines.

For two measurement devices, for example, set `PIVOT_GPUS=0,1`. To exclude the second device's measurements from training cases, set `PIVOT_TRANSFER_GPUS=1`. Preview that layout offline with `bash run.sh plan --gpus 2 --transfer 1`. Live runs use the selected inventory, independent of the offline plan arguments.

## Check or resume

```bash
bash run.sh status
bash run.sh study
bash run.sh replay
bash run.sh verify return/PIVOT2-study2-results.zip
```

Use the original command and selection to resume an interrupted run. A finished run replays without contacting the hardware. Use `bash run.sh study --tag second` for a separate run, then `bash run.sh status study2-second`. The main report is `runs/study2/report.html`, with the primary comparison marked in `contrasts.csv`. The companion ZIP contains the analysis inputs and code. Adapter weights stay local.
