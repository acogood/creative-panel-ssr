"""Collect and score a synthetic creative panel. Run with --help."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean
import subprocess
import sys
import tempfile


EMBEDDING = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
ENCODERS = {
    "minilm": (EMBEDDING, REVISION),
    "multilingual-minilm": (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
    ),
}
FIELDS = ("id", "reaction", "intent", "obstacle")
INSTRUCTIONS = """You are filling a fictional creative research panel. Use no tools.
Each row is a separate person's first exposure to the same message. Answer separately
for each profile and use only what the profile and message say. Reply in their own
words. Do not invent personal history, product features, or university policy.
Reaction: one short first-person sentence on what the pitch means to you.
Intent: one short first-person sentence answering whether you would try it this week.
State the decision or uncertainty plainly. Put the reason in the obstacle field.
Obstacle: one short first-person sentence on what might stop you, if anything.
Return a JSON object with a responses array, one item per profile. Each item must have
their exact id, reaction, intent and obstacle. Use plain English without ratings."""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "responses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {field: {"type": "string"} for field in FIELDS},
                "required": list(FIELDS),
                "additionalProperties": False,
            },
        }
    },
    "required": ["responses"],
    "additionalProperties": False,
}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, data):
    path = Path(path)
    stream = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    )
    tmp = Path(stream.name)
    try:
        with stream:
            json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def digest(value):
    canonical = json.dumps(value, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def by_id(items, label):
    result = {}
    for item in items:
        key = item["id"]
        if not isinstance(key, str) or not key or key in result:
            raise ValueError(f"{label} IDs must be nonempty and unique: {key!r}")
        result[key] = item
    return result


def check_study(study):
    if not study["profiles"] or not study["concepts"]:
        raise ValueError("Provide profiles and concepts.")
    by_id(study["profiles"], "Profile")
    by_id(study["concepts"], "Concept")
    for kind in ("control", "weak"):
        if sum(concept["kind"] == kind for concept in study["concepts"]) != 1:
            raise ValueError(f"Provide exactly one {kind} concept.")
    anchors = study["anchor_sets"]
    if not anchors or any(
        len(group) != 5 or any(not item.strip() for item in group) for group in anchors
    ):
        raise ValueError("Each anchor set needs five nonempty statements.")


def make_prompt(study, concept, panel, seed, profile_id=None):
    profiles = [
        profile if panel == "full" else {"id": profile["id"]}
        for profile in study["profiles"]
        if profile_id is None or profile["id"] == profile_id
    ]
    random.Random(seed).shuffle(profiles)
    payload = {
        "audience": study["audience"],
        "context": study["context"],
        "message": concept["text"],
        "profiles": profiles,
    }
    return INSTRUCTIONS + "\n\n" + json.dumps(payload, ensure_ascii=False, indent=2)


def validate_responses(study, rows, concept_id):
    expected = set(by_id(study["profiles"], "Profile"))
    actual = set(by_id(rows, f"{concept_id} response"))
    if actual != expected:
        missing, extra = sorted(expected - actual), sorted(actual - expected)
        raise ValueError(f"{concept_id}: missing profiles {missing}, unexpected {extra}.")
    for row in rows:
        if any(
            not isinstance(row.get(field), str) or not row[field].strip() for field in FIELDS
        ):
            raise ValueError(f"{concept_id}/{row['id']}: each response field needs text.")


def collect_one(prompt, model, directory):
    return model_json(prompt, model, directory, RESPONSE_SCHEMA)["responses"]


def model_json(prompt, model, directory, schema_definition):
    schema = directory / "schema.json"
    save(schema, schema_definition)
    output = directory / "response.json"
    command = [
        "codex", "exec", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check",
        "-s", "read-only", "-m", model, "-c", 'model_reasoning_effort="low"',
        "--output-schema", str(schema), "-o", str(output), "-",
    ]
    reply = subprocess.run(
        command, input=prompt, text=True, capture_output=True, timeout=180, cwd=directory
    )
    if reply.returncode != 0:
        details = reply.stderr.strip().splitlines()[-4:]
        raise ValueError(f"Model call failed (exit {reply.returncode}). " + " ".join(details))
    return load(output)


def capture(study, model, panel, seed, jobs, previous):
    groups = {}
    if previous:
        if previous["model"] != model or previous["panel"] != panel or previous["seed"] != seed:
            raise ValueError("Reused responses must use the same model, panel and seed.")
        groups = by_id(previous["groups"], "Saved concept")

    def collect(concept):
        key = concept["id"]
        prompt = make_prompt(study, concept, panel, seed)
        fingerprint = digest(prompt)
        existing = groups.get(key)
        if existing and existing["prompt_sha256"] == fingerprint:
            validate_responses(study, existing["responses"], key)
            print(f"{key}: reused", file=sys.stderr, flush=True)
            return existing
        with tempfile.TemporaryDirectory(prefix="creative-panel-") as directory:
            rows = collect_one(prompt, model, Path(directory))
        validate_responses(study, rows, key)
        print(f"{key}: collected {len(rows)} responses", file=sys.stderr, flush=True)
        return {
            "id": key,
            "prompt_sha256": fingerprint,
            "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "responses": sorted(rows, key=lambda row: row["id"]),
        }

    concepts = study["concepts"][:]
    random.Random(seed).shuffle(concepts)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(collect, concepts))
    return {
        "model": model, "panel": panel, "seed": seed,
        "groups": sorted(results, key=lambda group: group["id"]),
    }


def check_capture(study, collected):
    groups = by_id(collected["groups"], "Collected concept")
    if set(groups) != set(by_id(study["concepts"], "Concept")):
        raise ValueError("Capture concept IDs do not match the study.")
    for concept in study["concepts"]:
        key = concept["id"]
        panel, seed = collected["panel"], collected["seed"]
        if collected.get("isolation") == "profile":
            prompts = {
                profile["id"]: digest(make_prompt(study, concept, panel, seed, profile["id"]))
                for profile in study["profiles"]
            }
            fingerprint = digest(prompts)
        else:
            fingerprint = digest(make_prompt(study, concept, panel, seed))
        if groups[key]["prompt_sha256"] != fingerprint:
            raise ValueError(f"{key}: stimulus, profiles or prompt changed. Collect fresh responses.")
        validate_responses(study, groups[key]["responses"], key)
    return groups


def pmf(similarities):
    """Maier et al., Appendix A.5, with epsilon 0 and temperature 1."""
    if len(similarities) != 5 or any(not math.isfinite(value) for value in similarities):
        raise ValueError("SSR needs five finite similarities per anchor set.")
    minimum = min(similarities)
    weights = [value - minimum for value in similarities]
    total = sum(weights)
    return [weight / total for weight in weights] if total else [0.2] * 5


def expected_rating(distribution):
    return sum(rating * probability for rating, probability in enumerate(distribution, start=1))


def flatten(study, groups):
    for concept in study["concepts"]:
        for response in sorted(groups[concept["id"]]["responses"], key=lambda row: row["id"]):
            yield concept["id"], response


def similarity_input_digest(study, groups):
    return digest([study["anchor_sets"], list(flatten(study, groups))])


def embed(study, groups, encoder="minilm"):
    from sentence_transformers import SentenceTransformer

    embedding, revision = ENCODERS[encoder]
    model = SentenceTransformer(embedding, revision=revision, device="cpu")
    anchors = [anchor for group in study["anchor_sets"] for anchor in group]
    rows = list(flatten(study, groups))
    intents = [response["intent"] for _, response in rows]
    paragraphs = [
        " ".join(response[field] for field in ("reaction", "obstacle", "intent"))
        for _, response in rows
    ]
    vectors = model.encode(anchors + intents + paragraphs, normalize_embeddings=True)
    similarities = vectors[len(anchors):] @ vectors[:len(anchors)].T
    return {
        "sha256": similarity_input_digest(study, groups),
        "embedding": embedding,
        "revision": revision,
        "intent": similarities[:len(rows)].tolist(),
        "full_response": similarities[len(rows):].tolist(),
    }


def per_concept(study, rows, values):
    n_sets = len(study["anchor_sets"])
    if len(rows) != len(values) or any(len(row) != 5 * n_sets for row in values):
        raise ValueError("The similarity cache has the wrong number of rows or anchors.")
    concepts = {concept["id"]: [] for concept in study["concepts"]}
    for (concept_id, _), row in zip(rows, values):
        distributions = [pmf(row[index:index + 5]) for index in range(0, len(row), 5)]
        concepts[concept_id].append(distributions)
    return concepts


def score(study, groups, cache):
    if cache["sha256"] != similarity_input_digest(study, groups):
        raise ValueError("The responses or anchors changed. Recompute the similarity cache.")
    rows = list(flatten(study, groups))
    intent = per_concept(study, rows, cache["intent"])
    full = per_concept(study, rows, cache["full_response"])
    control = next(concept["id"] for concept in study["concepts"] if concept["kind"] == "control")
    report = []
    for concept in study["concepts"]:
        key = concept["id"]
        pmfs = [pmf for respondent in intent[key] for pmf in respondent]
        distribution = [mean(category) for category in zip(*pmfs)]
        report.append({
            "id": key, "name": concept["name"], "kind": concept["kind"],
            "n": len(intent[key]), "mean": expected_rating(distribution),
            "pmf": distribution,
            "per_anchor_mean": [
                mean(expected_rating(pmf) for pmf in group) for group in zip(*intent[key])
            ],
            "paired_delta": mean(
                mean(expected_rating(pmf) for pmf in row)
                - mean(expected_rating(pmf) for pmf in baseline)
                for row, baseline in zip(intent[key], intent[control])
            ),
            "legacy_input_mean": mean(
                expected_rating(pmf) for respondent in full[key] for pmf in respondent
            ),
        })
    return sorted(report, key=lambda item: (-item["mean"], item["id"]))


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("collect", help="Collect fresh responses using signed-in Codex.")
    generate.add_argument("study")
    generate.add_argument("--out", required=True)
    generate.add_argument("--model", default="gpt-6-luna")
    generate.add_argument("--panel", choices=("full", "light"), default="full")
    generate.add_argument("--seed", type=int, default=97, help="Local shuffle seed only.")
    generate.add_argument("--jobs", type=int, default=3, choices=range(1, 7))
    generate.add_argument("--reuse", help="Reuse unchanged concepts from an earlier capture.")
    replay = commands.add_parser("score", help="Score live or saved responses.")
    replay.add_argument("study")
    replay.add_argument("capture")
    replay.add_argument("--cache", help="Score from a saved similarity file without dependencies.")
    replay.add_argument("--encoder", choices=ENCODERS, default="minilm", help="Encoder for fresh scoring.")
    replay.add_argument("--save-cache", help="Write the computed similarity file for offline replay.")
    replay.add_argument("--out", help="Save the full score report as JSON.")
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        study = load(args.study)
        check_study(study)
        if args.command == "collect":
            previous = load(args.reuse) if args.reuse else None
            save(args.out, capture(study, args.model, args.panel, args.seed, args.jobs, previous))
            return
        collected = load(args.capture)
        groups = check_capture(study, collected)
        cache = load(args.cache) if args.cache else embed(study, groups, args.encoder)
        result = score(study, groups, cache)
        if args.save_cache:
            save(args.save_cache, cache)
        if args.out:
            save(args.out, result)
    except (ValueError, KeyError, TypeError, OSError, ImportError, subprocess.TimeoutExpired) as error:
        cli.exit(1, f"Panel error: {error}\n")
    print(f"Synthetic try-this-week intent (1–5). {collected['model']}, {collected['panel']} panel.")
    print(f"{'Concept':36} {'n':>3} {'Mean':>6} {'vs ctrl':>8} {'Full text':>10}")
    for item in result:
        label = f"{item['name']} [{item['kind']}]"
        print(
            f"{label:36} {item['n']:3} {item['mean']:6.3f} "
            f"{item['paired_delta']:+8.3f} {item['legacy_input_mean']:10.3f}"
        )
    control = next(item for item in result if item["kind"] == "control")
    weak = next(item for item in result if item["kind"] == "weak")
    if weak["mean"] >= control["mean"]:
        print("Check failed: the weak control matched or beat the citation control.")
    for group in groups.values():
        intents = {response["intent"].strip() for response in group["responses"]}
        if len(intents) == 1 and len(group["responses"]) > 1:
            print(f"Check failed: {group['id']} returned identical intent for every profile.")


if __name__ == "__main__":
    main()
