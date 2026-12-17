# About the published evidence

The publication ZIP is a fixed record of the completed studies. Use the matching release asset for numerical reproduction. Hardware for a fresh experiment is configured separately in the current source tree.

From the directory that contains `reproduce.sh`, run the following on Linux with Python 3.10 or later.

```bash
bash reproduce.sh /path/to/PIVOT2-Evidence.zip --full
```

The command checks the archive hash and independently reconstructs the primary comparison. It also replays the archived study and audits the earlier study and pilot in temporary storage. No GPU, model weights or network access are needed. The saved report is at `runs/study2/report.html` inside the archive.

## Device labels

The primary test cohort is recovered from the case split and checked against the recorded inventory. Transfer cases remain separate. The worked example and earlier timing diagnostics use device numbers in order of first appearance in the relevant case records. These are display labels. Original identifiers are still used for pairing, tie breaking and arithmetic.

Training classes in `stats/audit.json` group unique recorded device names in the order they first occur in the fit schedule. They are distinct from the device numbers used for serving measurements. The run used a broader range of training hardware than planned. The archive contains completed jobs, including the frozen baselines. Adapter weights and a complete attempt history are unavailable.

## Publication processing

The original public release replaced physical UUIDs and PCI locations in hardware metadata, generalized the example remote login and refreshed dependent checksums. The study records, labels and scores remain unchanged. The two earlier archives are nested under `earlier/`.

`prepare_public.py` is an optional helper for preparing another derivative from the three original inputs. It updates selected metadata and example IPv4 logins. It retains the original experiment sources and numerical records, so inspect other metadata before sharing a new archive. This note and the example text have changed since publication. A new derivative has a different digest and cannot substitute for the pinned release in `reproduce.sh`.
