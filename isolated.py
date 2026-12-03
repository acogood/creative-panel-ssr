"""Generate and collect a panel in separate model sessions. Run with --help."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

from panel import (
    FIELDS, RESPONSE_SCHEMA, by_id, check_study, digest, load, make_prompt, model_json,
    save, validate_responses,
)


PROFILE_FIELDS = (
    "field_and_project", "current_writing", "schedule", "feedback", "source_workflow", "ai_practice",
)
PROFILE_SCHEMA = {
    "type": "object",
    "properties": {field: {"type": "string"} for field in PROFILE_FIELDS},
    "required": list(PROFILE_FIELDS),
    "additionalProperties": False,
}
PROFILE_PROMPT = """Create one fictional, self-contained profile of a PhD student at a U.S.
university who is writing or revising an English-language dissertation chapter. Use
the assigned facts as fixed facts. Give each field one short, concrete sentence.
Describe a plausible dissertation project in the assigned field, the task they are
working on this week, their writing time, what feedback they get, how they work
with sources and what AI help they currently use or would decline within the
assigned permission. Use first person. Make the current task consistent with
their stage. Leave any details you've been given explicit in the profile. Do not
invent a named university or a real person, refer to these instructions or other
profiles, guess demographic attributes, recommend tools, or use tools yourself.
Use plain English. Write a total of roughly 65 to 100 words."""


def profile_jobs(design):
    return {
        assignment["id"]: PROFILE_PROMPT + "\n\n" + json.dumps(assignment, ensure_ascii=False)
        for assignment in design["assignments"]
    }


def collect_jobs(prompts, workspace, model, jobs, schema, validator):
    workspace.mkdir(parents=True, exist_ok=True)

    def run(key, prompt):
        expected = digest([model, prompt, schema])
        checkpoint = workspace / f"{key}.json"
        if checkpoint.exists():
            existing = load(checkpoint)
            if existing["sha256"] == expected:
                validator(key, existing["value"])
                return existing["value"]
        for attempt in range(2):
            try:
                with tempfile.TemporaryDirectory(prefix="q6-cell-") as directory:
                    result = model_json(prompt, model, Path(directory), schema)
                validator(key, result)
                save(checkpoint, {"sha256": expected, "value": result})
                return result
            except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as error:
                if attempt:
                    raise ValueError(f"{key}: {error}") from error

    results = {}
    failures = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        pending = {pool.submit(run, key, prompt): key for key, prompt in prompts.items()}
        for future in as_completed(pending):
            key = pending[future]
            try:
                results[key] = future.result()
            except ValueError as error:
                failures.append(str(error))
                print(error, file=sys.stderr, flush=True)
            done = len(results) + len(failures)
            if done % 10 == 0 or done == len(prompts):
                print(f"{done}/{len(prompts)} processed, {len(failures)} failed", file=sys.stderr, flush=True)
    if failures:
        raise ValueError(f"{len(failures)} calls failed. Reuse this checkpoint directory to retry.")
    return results


def check_profile(key, result):
    if set(result) != set(PROFILE_FIELDS) or any(not item.strip() for item in result.values()):
        raise ValueError(f"{key}: missing or empty profile fields")
    count = sum(len(item.split()) for item in result.values())
    if not 40 <= count <= 145:
        raise ValueError(f"{key}: implausible profile length ({count} words)")


def profiles(args):
    design = load(args.input)
    prompts = profile_jobs(design)
    if args.smoke:
        prompts = dict(list(prompts.items())[:args.smoke])
    results = collect_jobs(prompts, Path(args.checkpoint), args.model, args.jobs, PROFILE_SCHEMA, check_profile)
    study = {
        key: design[key] for key in ("audience", "context", "concepts", "anchor_sets")
    }
    study["profiles"] = [
        {**slot, **results[slot["id"]]} for slot in design["assignments"] if slot["id"] in results
    ]
    check_study(study)
    save(args.out, study)


def responses(args):
    study = load(args.input)
    check_study(study)
    profile_ids = [profile["id"] for profile in study["profiles"]]
    if args.profile_ids:
        requested = set(args.profile_ids.split(","))
        if not requested.issubset(profile_ids):
            raise ValueError("Repeat profile IDs must exist in the study.")
        profile_ids = [key for key in profile_ids if key in requested]
    study["profiles"] = [profile for profile in study["profiles"] if profile["id"] in profile_ids]
    if args.subset_study:
        save(args.subset_study, study)
    elif args.profile_ids:
        raise ValueError("Save the subset study so the repeat can be replayed.")

    previous_groups = {}
    if args.reuse:
        previous = load(args.reuse)
        if args.smoke or previous.get("isolation") != "profile" or previous["model"] != args.model:
            raise ValueError("Reuse needs a full isolated capture from the same model.")
        previous_groups = by_id(previous["groups"], "Saved concept")

    reused = {}
    fresh = []
    fingerprints = {}
    for concept in study["concepts"]:
        concept_id = concept["id"]
        per_profile = {
            key: make_prompt(study, concept, "full", args.seed, key) for key in profile_ids
        }
        fingerprint = digest({key: digest(prompt) for key, prompt in per_profile.items()})
        fingerprints[concept_id] = fingerprint
        existing = previous_groups.get(concept_id)
        if existing and existing["prompt_sha256"] == fingerprint:
            validate_responses(study, existing["responses"], concept_id)
            reused[concept_id] = existing
        else:
            fresh.extend((concept_id, key, prompt) for key, prompt in per_profile.items())

    pairs = [(concept_id, key, prompt, digest([concept_id, key])) for concept_id, key, prompt in fresh]
    random.Random(args.seed).shuffle(pairs)
    prompts = {cell_id: prompt for _, _, prompt, cell_id in pairs}
    cell_profiles = {cell_id: profile_id for _, profile_id, _, cell_id in pairs}
    if args.reuse:
        print(f"Reused {len(reused)} pitches. Collecting {len(prompts)} new replies.", file=sys.stderr, flush=True)

    def check_row(key, result):
        rows = result["responses"]
        if len(rows) != 1 or rows[0]["id"] != cell_profiles[key]:
            raise ValueError(f"{key}: expected one row for the supplied profile")
        if any(not isinstance(rows[0][field], str) or not rows[0][field].strip() for field in FIELDS):
            raise ValueError(f"{key}: every response field needs text")

    if args.smoke:
        prompts = dict(list(prompts.items())[:args.smoke])
    results = collect_jobs(prompts, Path(args.checkpoint), args.model, args.jobs, RESPONSE_SCHEMA, check_row)
    if args.smoke:
        save(args.out, results)
        return
    rows_by_concept = {key: [] for key in fingerprints}
    for concept_id, _, _, cell_id in pairs:
        rows_by_concept[concept_id].append(results[cell_id]["responses"][0])
    collected_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    groups = [
        reused.get(key) or {
            "id": key, "prompt_sha256": fingerprint, "collected_at": collected_at,
            "responses": sorted(rows_by_concept[key], key=lambda row: row["id"]),
        }
        for key, fingerprint in fingerprints.items()
    ]
    save(args.out, {
        "model": args.model, "panel": "full", "seed": args.seed, "isolation": "profile",
        "groups": groups,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("profiles", "responses"):
        command = commands.add_parser(name)
        command.add_argument("input", type=Path)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--model", default="gpt-6-luna")
        command.add_argument("--jobs", type=int, default=8, choices=range(1, 17))
        command.add_argument("--smoke", type=int)
        if name == "responses":
            command.add_argument("--seed", type=int, default=174)
            command.add_argument("--profile-ids", help="Comma-separated subset for a repeat run")
            command.add_argument("--subset-study", type=Path)
            command.add_argument("--reuse", type=Path, help="Reuse replies for unchanged pitches")
    args = parser.parse_args()
    try:
        {"profiles": profiles, "responses": responses}[args.command](args)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"Panel error: {error}\n")


if __name__ == "__main__":
    main()
