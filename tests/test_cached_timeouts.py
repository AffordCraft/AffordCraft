"""CPU contract tests of the configuration with cached timeouts (affordcraft/build.py): a decomposition level that
times out is stored as a timeout record, and a later request at the same or a shorter cap returns the timeout at once
and charges the wait to the construction budget. Without the switch every request runs the level. Not simulation
results."""

import json, math, subprocess, sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from affordcraft import build

LEVEL = {"level": 1, "max_faces": None, "split_components": False, "cap_seconds": 90}


def piece(key="k"):
    p = build.Piece.__new__(build.Piece)
    p.source = SimpleNamespace(faces=[0, 1, 2])
    p.key = key
    p.components = [object(), object()]
    p.parts, p.closure, p.passed, p.method, p.trials = [], math.inf, False, None, []
    return p


def timed_out(source, components, level, cap):
    return [], {"level": level["level"], "seconds": cap, "valid": False, "pass": False, "timeout": True}


class CachedTimeouts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cache = self.tmp.name
        patches = [
            mock.patch.object(build, "load_level", lambda cache, key, level: None),
            mock.patch.object(build, "VIRTUAL_SECONDS", [0.0]),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def run_twice(self, cap_first=90.0, cap_second=90.0):
        calls = []

        def run_level(source, components, level, cap):
            calls.append(cap)
            return timed_out(source, components, level, cap)

        with mock.patch.object(build, "run_level", run_level):
            first = piece().step(LEVEL, self.cache, lambda: cap_first)
            second = piece().step(LEVEL, self.cache, lambda: cap_second)
        return calls, first, second

    def test_without_the_switch_every_request_runs_the_level(self):
        with mock.patch.object(build, "CACHE_TIMED_OUT_LEVELS", False):
            calls, first, second = self.run_twice()
        self.assertEqual(calls, [90.0, 90.0])
        self.assertEqual((first, second), (90.0, 90.0))
        self.assertEqual(list(Path(self.cache).rglob("*.timeout.json")), [])
        self.assertEqual(build.VIRTUAL_SECONDS[0], 0.0)

    def test_with_the_switch_a_recorded_timeout_returns_at_once(self):
        with mock.patch.object(build, "CACHE_TIMED_OUT_LEVELS", True):
            calls, first, second = self.run_twice(cap_first=90.0, cap_second=60.0)
            self.assertEqual(calls, [90.0])
            record = json.loads((Path(self.cache) / "k" / "level_1.timeout.json").read_text())
            self.assertEqual((record["limit_seconds"], record["elapsed_seconds"]), (90.0, 90.0))
            # charge = cap + elapsed - limit = 60 + 90 - 90
            self.assertEqual(second, 60.0)
            self.assertEqual(build.VIRTUAL_SECONDS[0], 60.0)
            self.assertGreaterEqual(build.budget_clock(), 60.0)
            events = [
                json.loads(x) for x in (Path(self.cache) / "negative_cache_events.jsonl").read_text().splitlines()
            ]
            self.assertEqual([e["event"] for e in events], ["timeout_recorded", "hit"])

    def test_a_longer_cap_runs_the_level_again(self):
        with mock.patch.object(build, "CACHE_TIMED_OUT_LEVELS", True):
            calls, first, second = self.run_twice(cap_first=60.0, cap_second=90.0)
            self.assertEqual(calls, [60.0, 90.0])
            record = json.loads((Path(self.cache) / "k" / "level_1.timeout.json").read_text())
            self.assertEqual(record["limit_seconds"], 90.0)

    def test_published_records_install_as_the_files_the_build_reads(self):
        root = Path(__file__).resolve().parents[1]
        rows = [
            json.loads(x)
            for x in (root / "analysis/results/campaign_cached_timeouts/timeout_records.jsonl").read_text().splitlines()
        ]
        script = root / "scripts/install_timeout_records.py"
        for _ in range(2):  # the second run keeps every record
            subprocess.run([sys.executable, str(script), "--cache", self.cache], check=True, capture_output=True)
        self.assertEqual(len(list(Path(self.cache).rglob("*.timeout.json"))), len(rows))
        for r in rows[:: max(1, len(rows) // 25)]:
            got = build.load_timeout(self.cache, r["cache_key"], r["level"])
            self.assertEqual((got["limit_seconds"], got["elapsed_seconds"]), (r["limit_seconds"], r["elapsed_seconds"]))


if __name__ == "__main__":
    unittest.main()
