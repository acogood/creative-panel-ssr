"""Measure score and ranking sensitivity within a fixed synthetic panel."""

import argparse
from collections import Counter
from pathlib import Path
import random
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panel import check_capture, expected_rating, flatten, load, per_concept, save, similarity_input_digest


def top_three(scores, seed=201, iterations=4000):
    if len(scores) <= 3:
        return dict.fromkeys(scores, 1.0)
    rng = random.Random(seed)
    n = len(next(iter(scores.values())))
    counts = dict.fromkeys(scores, 0.0)
    for _ in range(iterations):
        indexes = rng.choices(range(n), k=n)
        sums = {key: round(sum(values[i] for i in indexes), 10) for key, values in scores.items()}
        cutoff = sorted(sums.values(), reverse=True)[2]
        winners = sum(value > cutoff for value in sums.values())
        ties = sum(value == cutoff for value in sums.values())
        for key, value in sums.items():
            counts[key] += 1 if value > cutoff else (3 - winners) / ties if value == cutoff else 0
    return {key: value / iterations for key, value in counts.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study")
    parser.add_argument("capture")
    parser.add_argument("cache")
    parser.add_argument("out")
    parser.add_argument("--anchor", type=int, required=True, help="One-based index of the passing anchor set")
    parser.add_argument("--blind", help="Optional independent code file")
    args = parser.parse_args()
    study = load(args.study)
    capture = load(args.capture)
    groups = check_capture(study, capture)
    cache = load(args.cache)
    if cache["sha256"] != similarity_input_digest(study, groups):
        parser.error("The similarity cache belongs to another study or capture.")
    rows = list(flatten(study, groups))
    distributions = per_concept(study, rows, cache["intent"])
    candidates = {c["id"] for c in study["concepts"] if c["kind"] == "candidate"}
    benchmark = next(c["id"] for c in study["concepts"] if c["kind"] == "control")
    paired = {key: [expected_rating(row[args.anchor - 1]) for row in by_profile]
              for key, by_profile in distributions.items()}
    boot = top_three({key: values for key, values in paired.items() if key in candidates})
    code = load(args.blind)["labels"] if args.blind else {}
    report = {}
    for key, values in paired.items():
        intents = Counter(row["intent"] for row in groups[key]["responses"])
        report[key] = {
            "n": len(values), "mean": mean(values), "delta_from_citation": mean(values) - mean(paired[benchmark]),
            "top_three_fraction": boot.get(key), "distinct_intents": len(intents),
            "most_repeated_intent_count": max(intents.values()),
            "blind_counts": Counter(code[key].values()) if code else None,
        }
    save(args.out, dict(sorted(report.items(), key=lambda item: -item[1]["mean"])))
    for key, item in sorted(report.items(), key=lambda item: -item[1]["mean"]):
        print(f"{key:14} {item['mean']:.3f} {str(item['top_three_fraction']):>7} {item['blind_counts'] or ''}")


if __name__ == "__main__":
    main()
