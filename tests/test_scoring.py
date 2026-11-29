import csv
import json
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from audit.data import PROTOCOL_PATH, make_probes
from audit.inference import load_predictions
from audit.reporting import metrics


def table(folder, name):
    with (folder / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class MetricExamples(unittest.TestCase):
    def test_hand_scored_answers(self):
        # Four present targets: two hits, one miss and one invalid answer.
        # Two absent targets: one false affirmation and one correct rejection.
        labels = np.array([True, True, True, True, False, False])
        answers = np.array(["yes", "yes", "no", "invalid", "yes", "no"])
        actual = metrics(labels, answers, np.arange(6))
        for key, fraction in dict(precision=2/3, recall=2/4, f1=4/7, accuracy=3/6,
                                  false_yes=1/2, false_no=1/4, yes_rate=3/6, invalid=1/6).items():
            with self.subTest(metric=key):
                self.assertAlmostEqual(actual[key], 100 * fraction)

    def test_no_affirmative_answers(self):
        result = metrics(np.array([True, False]), np.array(["no", "no"]), np.arange(2))
        self.assertTrue(np.isnan(result["precision"]))
        self.assertEqual(result["recall"], 0)
        self.assertEqual(result["f1"], 0)


class PublishedResults(unittest.TestCase):
    def test_raw_answers_against_tables(self):
        config = json.loads(PROTOCOL_PATH.read_text())
        probes, _, manifest = make_probes(config, pilot=False)
        pilot, _, _ = make_probes(config, pilot=True)
        truth = {p["probe_id"]: p["label"] for p in probes}
        images = {p["image"] for p in probes}
        self.assertEqual(Counter(truth.values()), {"yes": 250, "no": 250})
        self.assertEqual(len(images), 250)
        self.assertTrue(images.isdisjoint(p["image"] for p in pilot))
        arms = {*config["templates"], "blank_W0"}
        for folder, names in [(Path("results"), set(config["models"])), (Path("results/blip"), {"blip_vqa_base"})]:
            with self.subTest(folder=folder):
                self.assertEqual(json.loads((folder / "run.json").read_text())["manifest_sha256"], manifest)
                self.assertEqual((folder / "image_digest.txt").read_text().strip(),
                                 Path("results/image_digest.txt").read_text().strip())
                logs = load_predictions(folder / "predictions.jsonl")
                self.assertEqual(set(logs), {(m, q, a) for m in names for q in truth for a in arms})
                rows = table(folder, "main.csv") + [r for r in table(folder, "ablation.csv") if r["arm"] == "blank_W0"]
                self.assertCountEqual([(r["model"], r["arm"]) for r in rows], [(m, a) for m in names for a in arms])
                for row in rows:
                    model, arm = row["model"], row["arm"]
                    counts = Counter((label, logs[model, q, arm]["answer"]) for q, label in truth.items())
                    hits, false_yes = counts["yes", "yes"], counts["no", "yes"]
                    correct_no = counts["no", "no"]
                    self.assertEqual(int(row["true_yes"]), hits)
                    self.assertEqual(int(row["false_yes_count"]), false_yes)
                    self.assertEqual(int(row["true_no"]), correct_no)
                    self.assertEqual(int(row["false_no_count"]), counts["yes", "no"])
                    self.assertEqual(int(row["invalid_count"]), counts["yes", "invalid"] + counts["no", "invalid"])
                    if hits + false_yes:
                        self.assertAlmostEqual(float(row["precision"]), 100 * hits / (hits + false_yes), delta=0.00051)
                    else:
                        self.assertTrue(np.isnan(float(row["precision"])))
                    self.assertAlmostEqual(float(row["recall"]), 100 * hits / 250, delta=0.00051)
                    self.assertAlmostEqual(float(row["accuracy"]), 100 * (hits + correct_no) / len(truth), places=3)
                    self.assertAlmostEqual(float(row["f1"]), 200 * hits / (250 + hits + false_yes), delta=0.00051)
                for row in table(folder, "wording.csv"):
                    model, arm = row["model"], row["comparison"].split()[-1]
                    pairs = [(logs[model, q, "W0"]["answer"], logs[model, q, arm]["answer"], label)
                             for q, label in truth.items()]
                    self.assertEqual(int(row["yes_to_no"]), sum(a == "yes" and b == "no" for a, b, _ in pairs))
                    self.assertEqual(int(row["no_to_yes"]), sum(a == "no" and b == "yes" for a, b, _ in pairs))
                    self.assertEqual(int(row["corrected"]), sum(a != label and b == label for a, b, label in pairs))
                    self.assertEqual(int(row["introduced"]), sum(a == label and b != label for a, b, label in pairs))
