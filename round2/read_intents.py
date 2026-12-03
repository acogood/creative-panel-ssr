"""Classify shuffled intent sentences without showing the pitch or profile."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isolated import collect_jobs
from panel import load, save


LABELS = ("no", "unsure", "yes")
SCHEMA = {
    "type": "object",
    "properties": {"codes": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "string"}, "label": {"type": "string", "enum": list(LABELS)}},
        "required": ["id", "label"],
        "additionalProperties": False,
    }}},
    "required": ["codes"],
    "additionalProperties": False,
}
PROMPT = """Code only the decision in each intent sentence. Use no tools. The question
was whether the writer would personally try the workflow this week. Use 'yes'
for a stated willingness or plan to try it, 'no' for a clear refusal or plan to
skip it, and 'unsure' for hesitation or a decision that depends on an unmet
condition. A concrete occasion for a stated plan can still be 'yes'. Curiosity,
future intention with no commitment this week, and a possibility alone are
'unsure'. Return one code for each exact opaque ID. Do not guess missing context."""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture")
    parser.add_argument("out")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--model", default="gpt-6.1-sol")
    args = parser.parse_args()
    groups = load(args.capture)["groups"]
    unique = sorted({row["intent"] for group in groups for row in group["responses"]})
    random.Random(821).shuffle(unique)
    sentences = {f"r{index:04d}": intent for index, intent in enumerate(unique)}
    rows = [{"id": key, "text": intent} for key, intent in sentences.items()]
    batches = {f"batch{index:03d}": rows[index:index + 25] for index in range(0, len(rows), 25)}
    prompts = {key: PROMPT + "\n\n" + json.dumps(batch, ensure_ascii=False) for key, batch in batches.items()}

    def check(key, result):
        codes = result["codes"]
        expected = {item["id"] for item in batches[key]}
        if len(codes) != len(expected) or {item["id"] for item in codes} != expected:
            raise ValueError(f"{key}: each sentence needs one code")
        if any(item["label"] not in LABELS for item in codes):
            raise ValueError(f"{key}: unrecognized label")

    results = collect_jobs(prompts, args.checkpoint, args.model, 8, SCHEMA, check)
    coding = {sentences[row["id"]]: row["label"] for batch in results.values() for row in batch["codes"]}
    by_concept = {
        group["id"]: {row["id"]: coding[row["intent"]] for row in group["responses"]}
        for group in groups
    }
    save(args.out, {"model": args.model, "n_distinct_intents": len(unique), "labels": by_concept})
    for key, labels in by_concept.items():
        print(key, dict(Counter(labels.values())))


if __name__ == "__main__":
    main()
