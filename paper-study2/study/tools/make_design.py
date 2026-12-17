"""Build a prospective, balanced workload schedule without reading the previous run's outcomes."""

import json
import random
from pathlib import Path

root = Path(__file__).resolve().parents[1]


def generate():
    old = json.loads((root / "configs/study.json").read_text())
    rng = random.Random(925611)
    # Fresh prompt lengths end in 8 modulo 16. Check exact non-overlap at runtime too.
    bins = list(range(10, 154))
    rng.shuffle(bins)

    def draw(size):
        idx = list(range(1, size + 1))
        rng.shuffle(idx)
        return idx

    def shape(n):
        return [bins.pop() * 16 + 8, rng.choice([24, 32, 40, 48, 56, 64, 72]), n]

    blocks = []
    for split, n in [("train", 24), ("test", 36)]:
        # Preview concurrency 1..4 and target 1..6 fully crossed in train,
        # test margins balanced with a mix of interpolation and concurrency shifts.
        pairs = [(i, j) for j in range(1, 7) for i in range(1, 5)]
        if n == 36:
            a = draw(4) * 3
            rng.shuffle(a)
            pairs += list(zip(a, draw(6) * 2))
        for i, j in pairs:
            blocks.append(dict(split=split, preview=shape(i), target=shape(j)))
    rng.shuffle(blocks)
    for i, b in enumerate(blocks):
        b.update(name=f"w{i:02d}")
    # Recombine knobs. Keep equal (marginal) batch, microbatch and lane frequencies.
    unseen = [
        (512, 256, 1),
        (1024, 128, 2),
        (2048, 128, 4),
        (1024, 512, 1),
        (512, 512, 4),
        (2048, 512, 2),
    ]
    new = [
        dict(name=f"new{i}", batch=b, ubatch=u, lanes=n, flash="off")
        for i, (b, u, n) in enumerate(unseen)
    ]
    return dict(
        old,
        profile="study2",
        seed=82524,
        configs=old["configs"] + new,
        blocks=blocks,
        seeds=[101, 202, 303, 404, 505],
        adapter=dict(old["adapter"], eval_batch_size=16),
        bootstrap=5000,
        sizes=["0.5B", "1.5B"],
        cases_per_cell=8,
        train_prices=[[0.003, 0.015, 0.06, 0.20], [0.006, 0.04, 0.09, 0.20]],
        eval_prices=[[0, 0.015, 0.16], [0, 0.04, 0.16]],
        priors=[0.2, 0.4, 0.6, 0.8],
    )


if __name__ == "__main__":
    print(json.dumps(generate(), indent=2))
