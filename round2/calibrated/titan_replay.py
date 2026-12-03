"""Compare a Titan cosine-similarity export with the saved local SSR results."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import mean

import numpy as np

import compare


MODEL = "amazon.titan-embed-text-v2:0"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="Gzip JSON export with Titan cosine similarities.")
    parser.add_argument("--out", type=Path, default=compare.HERE / "results-with-titan.json")
    args = parser.parse_args()

    study, replies, labels = compare.load_experiment()
    groups = {"q6-set-4": [study["anchor_sets"][3]], **compare.load(compare.HERE / "anchors.json")}
    intents = list(dict.fromkeys(replies.values()))
    anchors = list(dict.fromkeys(text for sets in groups.values() for group in sets for text in group))

    with gzip.open(args.cache, "rt") as file:
        data = json.load(file)
    similarities = np.asarray(data.pop("similarities"), dtype=float)
    if data["sha256"] != compare.digest([intents, anchors]):
        raise ValueError("The cached input differs from the current replies or anchors.")
    if data["model"] != MODEL or data["dimensions"] != 1024:
        raise ValueError("Expected Titan V2 embeddings with 1,024 dimensions.")
    if data["request_count"] != len(set(intents + anchors)):
        raise ValueError("The cache has an unexpected number of encoded sentences.")
    if similarities.shape != (len(intents), len(anchors)):
        raise ValueError("The cache has an unexpected number of rows or columns.")
    if not np.isfinite(similarities).all() or np.any(np.abs(similarities) > 1):
        raise ValueError("The cache contains invalid cosine similarities.")

    prior = compare.load(compare.HERE / "results.json")
    if prior["annotation_sha256"] != compare.digest((compare.HERE / "labels.csv").read_text()):
        raise ValueError("The prior results used a different annotation file.")

    columns = {anchor: i for i, anchor in enumerate(anchors)}
    configs = {**prior["configs"]}
    for name, anchor_sets in groups.items():
        scores_by_set = []
        for anchor_set in anchor_sets:
            relevant = similarities[:, [columns[anchor] for anchor in anchor_set]]
            scores_by_set.append([compare.expected_rating(compare.pmf(row.tolist())) for row in relevant])
        by_intent = dict(zip(intents, np.mean(scores_by_set, axis=0).tolist(), strict=True))
        scores = {key: by_intent[text] for key, text in replies.items()}
        tune = compare.split_scores(labels["tune"], scores)
        thresholds = compare.fit_thresholds(tune)
        configs[f"{MODEL}/{name}"] = {
            "thresholds": thresholds,
            "tune": compare.evaluate(tune, thresholds),
            "test": compare.evaluate(compare.split_scores(labels["test"], scores), thresholds),
            "replay": compare.replay(study, scores),
        }

    winner = max(configs, key=lambda name: (
        configs[name]["tune"]["mean_adjacent_auc"], name == prior["chosen_on_tune"]
    ))
    compare.save(args.out, {
        **prior, "prior_chosen_on_tune": prior["chosen_on_tune"], "chosen_on_tune": winner,
        "configs": configs, "bedrock": data,
    })
    for name, group in configs.items():
        if name != prior["chosen_on_tune"] and not name.startswith(MODEL):
            continue
        first, repeat = group["replay"]["runs"]
        print(f"{name} | held-out adjacent AUC {group['test']['mean_adjacent_auc']:.3f}")
        print("Top three:", first["rank"][:3], repeat["rank"][:3])
        print("Shared:", group["replay"]["shared_top_three"])
        print("Two-run candidate means:", {
            key: round(mean([first["means"][key], repeat["means"][key]]), 4)
            for key in first["rank"]
        })
    print(f"Selected on calibration: {winner}")


if __name__ == "__main__":
    main()
