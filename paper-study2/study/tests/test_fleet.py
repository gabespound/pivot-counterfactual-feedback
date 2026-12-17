"""No live hardware, network or third-party packages required."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from pivot import fleet, layout, transport
from pivot.common import ROOT, read, save, sourcehash


def card(index, model="Example"):
    return dict(id=f"gpu{index}", backend="cuda", name=model, bdf=f"slot-{index}")


def machine(role, devices):
    return dict(role=role, gpus=devices, source=sourcehash(), model_sha256="a"*64,
                model_repo=None, model_revision=None,
                servers={"cuda": {"server_sha256": "b"*64}})


class TestLayout(unittest.TestCase):
    def test_role_is_independent_of_host_and_device_type(self):
        hosts = {"local": [card(2), card(0)], "remote": [card(0), card(1, "Other")]}
        maps = layout.bind(hosts, {"local": "gpu2", "remote": "1"})
        machines = {host: machine(host, [dict(g, **maps[host][g["id"]]) for g in selected])
                    for host, selected in hosts.items()}
        c = {"devices": fleet._verify(machines)}
        self.assertEqual(layout.all_ids(c), ["gpu0", "gpu1", "gpu2", "gpu3"])
        self.assertEqual(layout.primary_ids(c), ["gpu1", "gpu2"])
        self.assertEqual(layout.transfer_ids(c), ["gpu0", "gpu3"])
        self.assertEqual(layout.family(c, "gpu1"), layout.family(c, "gpu2"))
        self.assertNotEqual(layout.family(c, "gpu2"), layout.family(c, "gpu3"))
        machines["remote"]["model_sha256"] = "c"*64
        with self.assertRaisesRegex(RuntimeError, "GGUF"):
            fleet._verify(machines)

    def test_invalid_layout(self):
        for selection in ("0", "1", "gpu0,0", "0,", "not-a-gpu"):
            with self.assertRaises(ValueError):
                layout.bind({"local": [card(0)]}, {"local": selection})
        with self.assertRaises(ValueError):
            layout.bind({"local": [card(0), card(0)]}, {})
        for count, held in [(0, 0), (1, 1), (1, -1)]:
            with self.assertRaises(ValueError):
                layout.synthetic_devices(count, held)
        for devs in ([], [dict(id="../x", role="primary", family="example")],
                     [dict(id="gpu0", role="other", family="abc")]):
            with self.assertRaises(ValueError):
                layout.validate({"devices": devs})

    def test_local_prepare_is_offline_and_can_skip_install(self):
        physical = card(5)
        manifest = machine("local", [dict(physical, id="gpu0", role="primary", family="family0")])
        with patch.dict(os.environ, {}, clear=True), patch.object(fleet, "Remote") as remote, \
             patch.object(fleet.hardware, "discover", return_value=[physical]), \
             patch.object(fleet.node, "inventory", return_value=(manifest, {}, [])), \
             patch.object(fleet.setup_host, "prepare") as install:
            link, machines = fleet.prepare(install=False)
            self.assertIsNone(link)
            remote.assert_not_called()
            install.assert_not_called()
            self.assertEqual(machines["local"], manifest)
            self.assertEqual(json.loads(os.environ["PIVOT_DEVICE_MAP"])["gpu5"]["id"], "gpu0")
            manifest["gpus"][0]["bdf"] = "changed"
            with self.assertRaisesRegex(RuntimeError, "changed"):
                fleet.prepare(install=False)

    def test_explicit_remote_only(self):
        with tempfile.TemporaryDirectory() as dest, patch.object(transport, "ROOT", Path(dest)), \
             patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                transport.Remote()
            os.environ.update(PIVOT_REMOTE="user@example.org", PIVOT_REMOTE_GPUS="1,3",
                              PIVOT_MODEL="/local", PIVOT_REMOTE_MODEL="/data/my model",
                              PIVOT_TRAIN_GPU="ignored")
            r = transport.Remote()
            self.assertEqual(r.env, {"PIVOT_GPUS": "1,3", "PIVOT_MODEL": "/data/my model"})
            with patch.object(transport.subprocess, "run", return_value=Mock(returncode=0, stdout=b"")) as run:
                r.run("true")
                self.assertIn("PIVOT_MODEL='/data/my model'", run.call_args.args[0][-1])
            os.environ["PIVOT_REMOTE"] = "-oBogus"
            with self.assertRaises(ValueError):
                transport.Remote()

    def test_local_and_remote_do_not_duplicate_a_vote(self):
        devs = layout.synthetic_devices(2, 0)
        devices = {"local": machine("local", [dict(card(0), **devs[0])]),
                   "remote": machine("remote", [dict(card(0), **devs[1])])}
        c = read(ROOT / "configs/pilot.json")
        with tempfile.TemporaryDirectory() as folder, patch.object(fleet, "ROOT", Path(folder)), \
             patch.object(fleet.Path, "cwd", return_value=Path(folder)), \
             patch.object(fleet.node, "phase", return_value=[{"case_id": "a"}]) as local:
            rd = Path(folder)/"runs"/"pilot"
            save(rd/"config.json", dict(c, devices=devs))
            save(rd/"_host/local/inventory.json", devices["local"])
            worker = Mock()
            worker.job.return_value = [{"case_id": "b"}]
            out = fleet.measure(worker, devices, rd, "votes")
            self.assertEqual([r["case_id"] for r in out], ["a","b"])
            worker.job.assert_called_once()
            local.assert_called_once()
            worker.job.reset_mock()
            devs[1]["role"] = devices["remote"]["gpus"][0]["role"] = "transfer"
            save(rd/"config.json", dict(c, devices=devs))
            self.assertEqual(fleet.measure(worker, devices, rd, "votes"), [{"case_id": "a"}])
            worker.job.assert_not_called()
            with self.assertRaises(ValueError):
                fleet.measure(worker, devices, rd.parent, "votes")
