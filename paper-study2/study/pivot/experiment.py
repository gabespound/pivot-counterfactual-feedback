"""Legacy split and label diagnostics for the replication."""

from .design import samples_for

PRIMARY = ("counterfactual", "terminal")


def decisions(cases):
    train = [x for x in cases if x["split"] == "train"]
    ev = [x for x in cases if x["split"] != "train"]
    if not train or not ev:
        raise ValueError("incomplete split")
    if {x["block"] for x in train} & {x["block"] for x in ev}:
        raise ValueError("workload leakage")
    return train, ev


def training_log(cases):
    tr, _ = decisions(cases)
    a, b = [samples_for(tr, k) for k in PRIMARY]
    assert [r["prompt"] for r in a] == [r["prompt"] for r in b]
    return dict(
        training_cases=len(tr),
        matched_pairs=len(a),
        shared_exclusions=len(tr) - len(a),
        changed_labels=sum(x != y for x, y in zip(a, b)),
        changed_fraction=sum(x != y for x, y in zip(a, b)) / max(len(a), 1),
    )
