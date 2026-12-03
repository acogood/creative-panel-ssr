import copy
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import isolated
import panel


EXAMPLE = Path(__file__).parent / "round2"


class PanelTest(unittest.TestCase):
    def test_paper_equation_at_default_settings(self):
        distribution = panel.pmf([0.50, 0.55, 0.60, 0.65, 0.70])
        for observed, expected in zip(distribution, [0, 0.1, 0.2, 0.3, 0.4]):
            self.assertAlmostEqual(observed, expected)
        self.assertAlmostEqual(panel.expected_rating(distribution), 4.0)
        self.assertEqual(panel.pmf([0.5] * 5), [0.2] * 5)

    def test_same_input_replays_saved_scores(self):
        study = panel.load(EXAMPLE / "study.json")
        capture = panel.load(EXAMPLE / "responses.json")
        cache = panel.load(EXAMPLE / "similarities.json")
        groups = panel.check_capture(study, capture)
        results = panel.score(study, groups, cache)
        self.assertEqual(len(results), len(study["concepts"]))
        for result in results:
            self.assertAlmostEqual(sum(result["pmf"]), 1.0)
            self.assertLessEqual(1.0, result["mean"])
            self.assertLessEqual(result["mean"], 5.0)
            self.assertEqual(result["n"], len(study["profiles"]))

    def test_stale_concept_and_missing_or_wrong_profile_are_rejected(self):
        study = panel.load(EXAMPLE / "study.json")
        capture = panel.load(EXAMPLE / "responses.json")
        changed = copy.deepcopy(study)
        changed["concepts"][0]["text"] += " Extra claim."
        with self.assertRaisesRegex(ValueError, "synthesis: stimulus"):
            panel.check_capture(changed, capture)

        rows = copy.deepcopy(capture["groups"][0]["responses"])
        with self.assertRaisesRegex(ValueError, "missing profiles"):
            panel.validate_responses(study, rows[:-1], "first")
        rows[-1]["id"] = "stranger"
        with self.assertRaisesRegex(ValueError, "unexpected .*stranger"):
            panel.validate_responses(study, rows, "first")

    def test_rewritten_response_requires_recomputed_cache(self):
        study = panel.load(EXAMPLE / "study.json")
        capture = panel.load(EXAMPLE / "responses.json")
        cache = panel.load(EXAMPLE / "similarities.json")
        capture["groups"][0]["responses"][0]["intent"] = "I will pass."
        groups = panel.check_capture(study, capture)
        with self.assertRaisesRegex(ValueError, "Recompute"):
            panel.score(study, groups, cache)

    def test_isolated_prompt_contains_one_profile_and_one_pitch(self):
        study = panel.load(EXAMPLE / "study.json")
        first_profile, second_profile = study["profiles"][:2]
        first_pitch, second_pitch = study["concepts"][:2]
        prompt = panel.make_prompt(study, first_pitch, "full", 7, first_profile["id"])
        self.assertIn(f'"id": "{first_profile["id"]}"', prompt)
        self.assertNotIn(f'"id": "{second_profile["id"]}"', prompt)
        self.assertNotIn(second_pitch["name"], prompt)

        capture = panel.load(EXAMPLE / "responses.json")
        del capture["isolation"]
        with self.assertRaisesRegex(ValueError, "stimulus, profiles or prompt changed"):
            panel.check_capture(study, capture)

    def test_isolated_reuse_collects_only_the_edited_pitch(self):
        study = panel.load(EXAMPLE / "study.json")
        study["concepts"][0]["text"] += " Extra sentence."

        def fake_reply(prompt, model, directory, schema):
            payload = json.loads(prompt.split("\n\n", 1)[1])
            self.assertTrue(payload["message"].endswith("Extra sentence."))
            profile = payload["profiles"][0]
            return {"responses": [{"id": profile["id"], "reaction": "I see the use.",
                                   "intent": "I will try it.", "obstacle": "I need time."}]}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = Namespace(input=root / "study.json", out=root / "responses.json",
                             model="gpt-6-luna", seed=174, jobs=2, profile_ids=None,
                             subset_study=None, smoke=None, checkpoint=root / "checkpoints",
                             reuse=EXAMPLE / "responses.json")
            panel.save(args.input, study)
            with patch.object(isolated, "model_json", side_effect=fake_reply) as model:
                isolated.responses(args)
            self.assertEqual(model.call_count, len(study["profiles"]))
            new = panel.check_capture(study, panel.load(args.out))
            old = panel.by_id(panel.load(args.reuse)["groups"], "Saved concept")
            self.assertNotEqual(new["synthesis"], old["synthesis"])
            self.assertEqual(new["citation"], old["citation"])


if __name__ == "__main__":
    unittest.main()
