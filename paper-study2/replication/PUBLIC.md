# Public PIVOT evidence

Use Python 3.10+ on Linux. Run these commands in the extracted directory. They require no model weights, GPU or network.

```bash
sha256sum -c --quiet SHA256SUMS
bash run.sh replay study2
python3 tools/audit_original.py earlier/PIVOT-study-results.zip earlier/PIVOT-pilot-results.zip > first-run.json
```

Open `runs/study2/report.html` or inspect `contrasts.csv` in that directory. The original protocol and source are preserved. The **actual** training devices differ from the desktop-only plan in docs/SCALE.md. Of 78 jobs, 25 ran on an RTX 3080 (including the two frozen base scores), 20 on Radeon RX 7900 XTX, 13 on Radeon VII and 20 on A100. See individual metrics and the accompanying paper. A100 evaluations reverted to batch 16 on numerical checks. Some jobs were interrupted and retried. This archive contains completed results, not an attempt log or adapter weights.

The public copy replaces GPU UUIDs and PCI device locations in hardware metadata with consistent labels. The example cluster login and address in the prior studies' README files are generalized. The corresponding metrics hashes in finished.json and ZIP inventories were regenerated. Test fixtures still have synthetic device identifiers. The two earlier archives are nested under earlier/ and kept separate from the primary study. No numerical measurement, model score, case, comparison label, reported output or study2 analysis code was changed. Publication processing is in prepare_public.py in the companion source. This copy is for analysis and should not be used to resume a hardware run.
