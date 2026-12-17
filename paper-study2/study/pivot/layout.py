"""Study roles use anonymous logical IDs. Replay never consults the local hardware."""
from __future__ import annotations

import re


def synthetic_devices(total=3, transfer=1):
    """An explicit offline layout for the simulator and cost calculator."""
    if not 0 <= transfer < total:
        raise ValueError("Use at least one primary GPU, with fewer transfer GPUs than total GPUs")
    return [dict(id=f"gpu{i}", family=f"family{i % 2}",
                 role="primary" if i < total - transfer else "transfer") for i in range(total)]


def validate(c, *, require_primary=True):
    cards = c.get("devices", synthetic_devices())
    if not isinstance(cards, list) or not cards:
        raise ValueError("Expected a nonempty device list")
    seen = set()
    for card in cards:
        if (not isinstance(card, dict) or set(card) != {"id", "family", "role"}
            or not isinstance(card["id"], str) or not re.fullmatch("[a-z][a-z0-9]{0,31}", card["id"])
            or not isinstance(card["family"], str) or not re.fullmatch("[a-zA-Z0-9_.-]{1,60}", card["family"])
            or card["role"] not in ("primary", "transfer") or card["id"] in seen):
            raise ValueError("Each device needs a unique logical ID, family and valid role")
        seen.add(card["id"])
    if require_primary and not any(g["role"] == "primary" for g in cards):
        raise ValueError("At least one primary GPU is required")
    return cards


def all_ids(c):
    return [g["id"] for g in validate(c)]


def primary_ids(c):
    return [g["id"] for g in validate(c) if g["role"] == "primary"]


def transfer_ids(c):
    return [g["id"] for g in validate(c) if g["role"] == "transfer"]


def family(c, slot):
    for g in validate(c):
        if g["id"] == slot:
            return g["family"]
    raise ValueError(f"Unknown device {slot}")


def bind(hosts, transfers):
    """Assign stable study IDs in selected order, with the same family for matching models."""
    mapping, families, devices = {}, {}, []
    for host, selected in hosts.items():
        if not selected:
            raise ValueError(f"No devices selected on {host}")
        held_out = set()
        raw = transfers.get(host, "").strip()
        if raw:
            for selector in raw.split(","):
                key = selector.strip()
                if key.isdecimal():
                    key = "gpu" + key
                if key in held_out or key not in {g["id"] for g in selected}:
                    raise ValueError(f"Transfer selector {selector!r} must name one selected GPU on {host}")
                held_out.add(key)
        mapping[host] = {}
        for g in selected:
            if g["id"] in mapping[host]:
                raise ValueError("Duplicate physical selection")
            model = (g["name"].casefold(), g["backend"])
            family_id = families.setdefault(model, f"family{len(families)}")
            logical = dict(id=f"gpu{len(devices)}", family=family_id,
                           role="transfer" if g["id"] in held_out else "primary")
            devices.append(logical)
            mapping[host][g["id"]] = logical
    validate({"devices": devices})
    return mapping


def from_machines(machines):
    """Project verified host manifests onto the anonymous protocol description."""
    devices = [dict(id=g["id"], family=g["family"], role=g["role"])
               for host in ("local", "remote") if host in machines for g in machines[host]["gpus"]]
    return validate({"devices": devices})
