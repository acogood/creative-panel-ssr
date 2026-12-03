"""Select SSR anchors and encoder using labeled replies, then rescore both runs."""

import argparse
from collections import Counter
import csv
from itertools import combinations
from pathlib import Path
from statistics import mean
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROUND = HERE.parent
sys.path.insert(0, str(ROUND.parent))

from panel import ENCODERS, check_capture, digest, expected_rating, flatten, load, pmf, save


LABELS = ("no", "unsure", "yes")
BASELINE = "multilingual-minilm/q6-set-4"
PAPER_ENCODER = "text-embedding-3-small"


def load_experiment():
    study = load(ROUND / "study.json")
    replies = {}
    for run, suffix in enumerate(("", "-repeat"), 1):
        groups = check_capture(study, load(ROUND / f"responses{suffix}.json"))
        for concept, row in flatten(study, groups):
            replies[run, concept, row["id"]] = row["intent"]

    with (HERE / "labels.csv").open(newline="") as handle:
        labels = {"tune": {}, "test": {}}
        seen = set()
        for row in csv.DictReader(handle):
            key = (int(row["run"]), row["concept"], row["profile"])
            phrase = " ".join(row["intent"].casefold().replace("’", "'").split())
            if replies[key] != row["intent"] or phrase in seen or row["label"] not in LABELS:
                raise ValueError(f"Invalid or duplicate label at {row['id']}.")
            labels[row["split"]][key] = row["label"]
            seen.add(phrase)

    profiles = [{key[2] for key in split} for split in labels.values()]
    if profiles[0] & profiles[1]:
        raise ValueError("Calibration and evaluation must use separate profiles.")
    return study, replies, labels


def embed(texts, encoder):
    if encoder == PAPER_ENCODER:
        from openai import OpenAI

        result = OpenAI().embeddings.create(model=PAPER_ENCODER, input=texts)
        rows = sorted(result.data, key=lambda row: row.index)
        if [row.index for row in rows] != list(range(len(texts))):
            raise ValueError("The embedding API returned unexpected row indices.")
        vectors = np.array([row.embedding for row in rows])
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    from sentence_transformers import SentenceTransformer

    model_id, revision = ENCODERS[encoder]
    local_model = SentenceTransformer(model_id, revision=revision, device="cpu")
    return local_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


def score_configs(replies, anchor_groups, encoders):
    anchors = [text for groups in anchor_groups.values() for group in groups for text in group]
    texts = list(dict.fromkeys([*replies.values(), *anchors]))
    for encoder in encoders:
        vectors = dict(zip(texts, embed(texts, encoder), strict=True))
        responses = np.stack([vectors[text] for text in replies.values()])
        for name, anchor_sets in anchor_groups.items():
            per_set = []
            for anchors in anchor_sets:
                similarities = responses @ np.stack([vectors[anchor] for anchor in anchors]).T
                per_set.append([expected_rating(pmf(row.tolist())) for row in similarities])
            scores = np.mean(per_set, axis=0)
            yield f"{encoder}/{name}", dict(zip(replies, scores.tolist(), strict=True))


def split_scores(labels, scores):
    return {label: [scores[key] for key in labels if labels[key] == label] for label in LABELS}


def adjacent_auc(grouped):
    # Each adjacent pair contributes equally, even when the intent counts differ.
    return [
        mean(1.0 if high > low else 0.5 if high == low else 0.0
             for low in grouped[lower] for high in grouped[upper])
        for lower, upper in zip(LABELS, LABELS[1:])
    ]


def confusion(grouped, low, high):
    matrix = []
    for label in LABELS:
        counts = Counter(0 if x <= low else 1 if x <= high else 2 for x in grouped[label])
        matrix.append([counts[i] for i in range(len(LABELS))])
    return matrix


def balanced_accuracy(matrix):
    return mean(row[i] / sum(row) for i, row in enumerate(matrix))


def fit_thresholds(grouped):
    values = sorted({score for group in grouped.values() for score in group})
    boundaries = [mean(pair) for pair in zip(values, values[1:])]
    return max(combinations(boundaries, 2),
               key=lambda pair: balanced_accuracy(confusion(grouped, *pair)))


def evaluate(grouped, thresholds):
    matrix = confusion(grouped, *thresholds)
    no_unsure, unsure_yes = adjacent_auc(grouped)
    return {
        "means": {label: mean(scores) for label, scores in grouped.items()},
        "no_vs_unsure_auc": no_unsure, "unsure_vs_yes_auc": unsure_yes,
        "mean_adjacent_auc": mean((no_unsure, unsure_yes)),
        "balanced_accuracy": balanced_accuracy(matrix), "confusion": matrix,
    }


def replay(study, scores):
    candidates = [item["id"] for item in study["concepts"] if item["kind"] == "candidate"]
    profiles = sorted(profile["id"] for profile in study["profiles"])
    draws = np.random.default_rng(62501).integers(len(profiles), size=(4000, len(profiles)))
    runs = []
    sampled_top_threes = []
    for run in (1, 2):
        means = {item["id"]: mean(scores[run, item["id"], profile] for profile in profiles)
                 for item in study["concepts"]}
        ranks = sorted(candidates, key=lambda key: (-means[key], key))
        values = np.array([[scores[run, key, profile] for key in candidates] for profile in profiles])
        sampled_scores = values[draws].mean(axis=1)
        top_three = np.argsort(-sampled_scores, axis=1, kind="stable")[:, :3]
        sampled_top_threes.append(top_three)
        runs.append({"means": means, "rank": ranks, "top_three_rate": {
            key: float(np.any(top_three == i, axis=1).mean())
            for i, key in enumerate(candidates)
        }})
    first, repeat = (run["rank"] for run in runs)
    first_draws, repeat_draws = sampled_top_threes
    overlaps = np.any(first_draws[:, :, None] == repeat_draws[:, None, :], axis=2).sum(axis=1)
    return {
        "runs": runs, "shared_top_three": [key for key in first[:3] if key in repeat[:3]],
        "mean_shared_top_three_in_draws": float(overlaps.mean()),
        "identical_top_three_draw_rate": float(np.mean(overlaps == 3)),
        "spearman": float(np.corrcoef([first.index(key) for key in candidates],
                                      [repeat.index(key) for key in candidates])[0, 1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openai", action="store_true", help="Include the paper's encoder using OPENAI_API_KEY.")
    parser.add_argument("--out", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    study, replies, labels = load_experiment()
    anchor_groups = {"q6-set-4": [study["anchor_sets"][3]], **load(HERE / "anchors.json")}
    encoders = list(ENCODERS)
    if args.openai:
        encoders.append(PAPER_ENCODER)
    scores_by_config = dict(score_configs(replies, anchor_groups, encoders))

    tune = {name: split_scores(labels["tune"], scores) for name, scores in scores_by_config.items()}
    chosen = max(tune, key=lambda name: (mean(adjacent_auc(tune[name])), name == BASELINE))
    results = {}
    for name, scores in scores_by_config.items():
        thresholds = fit_thresholds(tune[name])
        results[name] = {"thresholds": thresholds, "tune": evaluate(tune[name], thresholds),
                         "test": evaluate(split_scores(labels["test"], scores), thresholds),
                         "replay": replay(study, scores)}
    save(args.out, {
        "chosen_on_tune": chosen, "baseline": BASELINE,
        "annotation_sha256": digest((HERE / "labels.csv").read_text()),
        "label_counts": {split: dict(Counter(items.values())) for split, items in labels.items()},
        "label_order": LABELS, "configs": results,
    })


if __name__ == "__main__":
    main()
