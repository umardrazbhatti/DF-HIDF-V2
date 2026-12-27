"""Small synthetic checks for the CPU workflow. Run with python -I e16/test_e16.py."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as a
import prepare as p


def example(n):
    rows = [dict(target=str(i), donor=None, method="paste", status="ok", mask="ok",
                 prob=0.5, fake=[.4, .3, .5, .6], original=[.6, .2, .5, .4],
                 ordinary_rank=n-i) for i in range(n)]
    return dict(dataset="HiDF", detector="demo", control="paste", rows=rows, cut=.5)


def get_results(group):
    out = {name: [] for name in ("flow", "contrasts", "verdicts", "variance", "selection")}
    a.analyze_group(group, out, True)
    return out


class E16Checks(unittest.TestCase):
    def test_component_membership_before_filtering(self):
        rows = [dict(target=t, donor=d) for t, d in [("a", "b"), ("x", "y"), ("c", "b"),
                                                       ("d", "x"), ("c", "d"), ("e", None)]]
        groups = a.components(rows)
        self.assertEqual(len({groups[v] for v in "abcdxy"}), 1)
        self.assertNotEqual(groups["e"], groups["a"])

    def test_cluster_weighting_matches_literal_sampling(self):
        values = np.array([[0., .2], [8., -.1], [9., -.2], [12., .1]])
        clusters = [[0], [1, 2, 3]]
        rng = np.random.default_rng(0)
        expected = []
        for _ in range(1013):
            i, j = rng.integers(2, size=2)
            expected.append(values[clusters[i]+clusters[j]].mean(axis=0))
        actual = a.resample(values, ["a", "b", "b", "b"], draws=1013)
        np.testing.assert_allclose(actual, np.percentile(expected, [2.5, 97.5], axis=0))

    def test_alignment_and_signs(self):
        g = example(24)
        g["rows"][0].update(status="short", original=None)
        g["rows"][1]["prob"] = .1
        g["rows"][2]["mask"] = "area"
        out = get_results(g)
        flow, = out["flow"]
        self.assertEqual((flow["valid"], flow["retained"], flow["aligned"]), (23, 22, 21))
        self.assertEqual([v["verdict"] for v in out["verdicts"]], ["spatial", "spatial", "all"])
        changes = [x["mean"] for x in out["contrasts"] if x["score"] == "change"]
        np.testing.assert_allclose(changes, [-.4, -.1, -.2])

    def test_ties_sparse_and_empty(self):
        g = example(20)
        for r in g["rows"]:
            r["fake"] = [.4]*4
        full = get_results(g)
        x = full["contrasts"][0]
        self.assertEqual((x["ties"], x["win_share"], x["direction"]), (20, 0, "uncertain"))
        g["rows"].pop()
        self.assertTrue(all(r["lo"] is None for r in get_results(g)["contrasts"]))
        g["cut"] = .8
        self.assertTrue(all(r["mean"] is None for r in get_results(g)["contrasts"]))

    def test_no_change_when_original_offset_is_common(self):
        g = example(21)
        for i, row in enumerate(g["rows"]):
            row["original"] = [i / 25]*4
        out = get_results(g)
        for r in out["contrasts"]:
            if r["score"] == "change":
                self.assertEqual((r["mean"], r["lo"], r["hi"]), (0, 0, 0))

    def test_bad_records(self):
        with self.assertRaises(ValueError):
            p.unique([{"video": "dup"}]*2)
        with self.assertRaises(ValueError):
            p.extract({"road": {key: {"deletion": float("nan")} for key in ("mask", *p.REFS)}})
        with self.assertRaises(ValueError):
            p.official_sample([["a", "b"]]*70)

    def test_sampling_frame(self):
        pairs = [(f"{i:03}", f"{i+1:03}") for i in range(0, 140, 2)]
        sample = p.official_sample(pairs)
        self.assertEqual(len(sample), 140)
        for m in p.METHODS:
            self.assertEqual(sum(r[2] == m for r in sample.values()), 35)


if __name__ == "__main__":
    unittest.main(verbosity=2)
