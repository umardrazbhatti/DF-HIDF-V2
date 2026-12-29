"""Exercise the real notebook cells using local snapshots and simulated Colab services."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from journal import Journal, digest, encode


class Launchers(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.events = []
        self.device = SimpleNamespace(name="test GPU", total_memory=16 * 2**30)
        self.cuda = SimpleNamespace(is_available=lambda: True, get_device_properties=lambda i: self.device)
        self.drive = SimpleNamespace(mount=lambda p: self.events.append("mount"),
                                     flush_and_unmount=Mock(side_effect=self.flush))
        self.runtime = SimpleNamespace(unassign=Mock(side_effect=lambda: self.events.append("release")))
        google = SimpleNamespace(drive=self.drive, runtime=self.runtime)
        modules = {"google.colab": google, "torch": SimpleNamespace(cuda=self.cuda)}
        for p in [patch.dict(sys.modules, modules), patch.object(os.path, "ismount", return_value=True),
                  patch("time.sleep"), contextlib.redirect_stdout(io.StringIO())]:
            p.__enter__()
            self.addCleanup(p.__exit__, None, None, None)
        self.load("E12")

    def load(self, stage):
        path = Path(__file__).resolve().parents[1]/"notebook"/f"Package_B_{stage}_Colab.ipynb"
        nb = json.loads(path.read_text(encoding="utf8"))
        self.assertTrue(nb["metadata"]["colab"]["private_outputs"])
        env = {}
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            self.assertEqual(cell["outputs"], [])
            self.assertIsNone(cell["execution_count"])
            code = "".join(cell["source"])
            compile(code, str(path), "exec")
            if cell["id"] == "finish":
                self.assertTrue(code.endswith("\nlaunch()"))
                code = code.removesuffix("\nlaunch()")
            exec(code, env)
        self.assertEqual(env["STAGE"], stage)
        self.assertEqual(env["MODE"], "pilot")
        self.assertTrue(env["AUTO_RELEASE"])
        self.assertEqual(env["REVISION"], "7d8983411d7ae8651cb68b5229911d60b1feb621")
        self.env = env
        archive = Mock()
        archive.stat.return_value.st_size = 3130546013
        env.update(DRIVE=self.root, ROOT=self.root, OUTPUT=self.root/"runs"/stage,
                   ARCHIVE=archive, checkout=Mock(return_value=self.root), score=Mock(side_effect=self.score))
        self.outcome = "PILOT_PASS"
        self.log = None

    def flush(self, timeout_ms):
        self.assertTrue(0 < timeout_ms <= 300000)
        if self.log:
            self.assertTrue(self.log.closed)
            self.assertIn(self.outcome, Path(self.log.name).read_text(encoding="utf8"))
        self.events.append("flush")

    def snapshot(self, stage, status, session="prior"):
        folder = self.root/"runs"/stage
        local = self.root/"local"/stage
        total, npilot = (711, 11) if stage == "E12" else (487, 4)
        keys = [f"clip{i}" for i in range(total)]
        cases = [{"case": key} for key in keys]
        journal = Journal(folder, local, stage, "run", cases, lambda row, c: None)
        count = total if status == "COMPLETE" else npilot if status == "PILOT_PASS" else 1
        for key in keys[:count]:
            raw = encode(dict(stage=stage, case=key, run="run"))
            journal.accept(key, raw, digest(raw))
        revision = self.env["REVISION"]
        if status == "COMPLETE":
            raw = encode({"run":"run"})
            (local/"summary.json").write_bytes(raw)
            (folder/"summary.json").write_bytes(raw)
        elif status == "PILOT_PASS":
            items = [dict(case=k, seconds=10, peak_bytes=1) for k in keys[:count]]
            (folder/"pilot.json").write_bytes(encode(dict(stage=stage, revision=revision, run="run", cases=items)))
        journal.snapshot(status, keys[:npilot], revision=revision, session=session)

    def score(self, code, session, hours, log):
        self.log = log
        self.events.append("score")
        if self.env["MODE"] != "check":
            self.snapshot(self.env["STAGE"], self.outcome, session)
        return int(self.outcome == "STOPPED")

    def test_pilot(self):
        self.env["launch"]()
        self.assertEqual(self.events, ["mount", "score", "flush", "release"])

    def test_partial(self):
        self.outcome = "PARTIAL"
        self.env["launch"]()
        self.assertEqual(self.events[-2:], ["flush", "release"])

    def test_complete_then_second_stage(self):
        self.outcome = "COMPLETE"
        self.env["MODE"] = "production"
        self.env["launch"]()
        self.load("E13")
        self.env["launch"]()
        self.assertEqual(self.events, ["mount", "score", "flush", "release"] * 2)

    def test_early_e13(self):
        self.snapshot("E12", "PILOT_PASS")
        self.load("E13")
        with self.assertRaises(ValueError):
            self.env["launch"]()
        self.env["score"].assert_not_called()
        self.assertEqual(self.events, ["mount", "flush", "release"])

    def test_cpu(self):
        self.env["MODE"] = "check"
        self.outcome = "CPU check finished"
        self.env["launch"]()
        self.assertEqual(self.events[-2:], ["flush", "release"])

    def test_handled_failure(self):
        self.outcome = "STOPPED"
        with self.assertRaisesRegex(RuntimeError, "stopped"):
            self.env["launch"]()
        self.assertEqual(self.events[-2:], ["flush", "release"])

    def test_failed_flush(self):
        self.drive.flush_and_unmount.side_effect = ValueError("sync failed")
        with self.assertRaisesRegex(ValueError, "sync failed"):
            self.env["launch"]()
        self.runtime.unassign.assert_not_called()

    def test_missing_mount(self):
        with patch.object(os.path, "ismount", return_value=False), self.assertRaisesRegex(RuntimeError, "mount lost"):
            self.env["launch"]()
        self.runtime.unassign.assert_not_called()

    def test_release_retries(self):
        self.runtime.unassign.side_effect = [RuntimeError(), RuntimeError(), None]
        self.env["launch"]()
        self.assertEqual(self.runtime.unassign.call_count, 3)
        self.drive.flush_and_unmount.assert_called_once()

    def test_unverified_checkpoint(self):
        def damaged(*args):
            result = self.score(*args)
            (self.env["OUTPUT"]/"status.json").write_text("{}")
            return result
        self.env["score"].side_effect = damaged
        with self.assertRaises(KeyError):
            self.env["launch"]()
        self.runtime.unassign.assert_not_called()

    def test_incomplete_input(self):
        self.env["ARCHIVE"].stat.return_value.st_size = 1
        with self.assertRaises(ValueError):
            self.env["launch"]()
        self.env["score"].assert_not_called()
        self.assertEqual(self.events, ["mount", "flush", "release"])

    def test_disabled(self):
        self.env["AUTO_RELEASE"] = False
        self.env["launch"]()
        self.assertEqual(self.events, ["mount", "score"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
