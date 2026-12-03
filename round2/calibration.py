"""Check anchor scales on fixed intent sentences before scoring the panel."""

import argparse
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panel import ENCODERS, expected_rating, load, pmf, save


PROBES = {
    "no": [
        "I'll stick to what I already do and leave this alone.",
        "This is a pass for me.",
        "No thanks, I won't be using it on my draft.",
        "I'm not going to test it this week.",
        "I will avoid that workflow for now.",
        "I'll keep using my current method instead.",
        "There is no reason for me to open it this week.",
        "I'd skip this even if I had time this week.",
    ],
    "unsure": [
        "Maybe, if I have a spare afternoon.",
        "I'm on the fence about it.",
        "I'd need to see what the upload involves before I decide.",
        "I haven't made up my mind yet.",
        "It depends on what my supervisor says.",
        "I'm still debating whether it's worth a try.",
        "I could see myself trying it, but I'm unsure.",
        "I'd have to think about whether I'd use it.",
    ],
    "yes": [
        "I'll give this a go on my chapter tomorrow.",
        "I'll open Jenni and test this on an excerpt.",
        "Yes, I'm going to do this before Friday.",
        "I'm ready to try it with my current draft.",
        "I'll try that with a paper at my next writing session.",
        "Count me in. I'll give it a shot today.",
        "I plan to use this for the next paragraph I write.",
        "I want to take it for a spin on the draft I'm working on.",
    ],
}


EXPERIMENTAL = [
    [
        "Skip, pass, stay with my current workflow, no intention to use.",
        "Doubtful, skeptical, unlikely.",
        "Maybe, unsure, on the fence, undecided, it depends.",
        "Likely, interested, willing.",
        "Yes, try, use, test, experiment, give it a shot, give it a go, take it for a spin.",
    ],
    [
        "Pass on it, avoid it, stick with my current method, no thanks, leave it alone.",
        "Unlikely, not keen, doubtful, leaning against it.",
        "Undecided, unsure, conditional, maybe, reservation, need to think.",
        "Open to it, interested, probably, leaning toward using it.",
        "I'll test it on my draft, ready to try, going to give it a go, start using it right away.",
    ],
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design")
    parser.add_argument("out")
    parser.add_argument("--encoder", choices=ENCODERS, default="minilm")
    args = parser.parse_args()
    from sentence_transformers import SentenceTransformer

    embedding, revision = ENCODERS[args.encoder]
    model = SentenceTransformer(embedding, revision=revision, device="cpu")
    probes = [phrase for phrases in PROBES.values() for phrase in phrases]
    embeddings = model.encode(probes, normalize_embeddings=True)
    tested = []
    for anchors in load(args.design)["anchor_sets"] + EXPERIMENTAL:
        similarities = embeddings @ model.encode(anchors, normalize_embeddings=True).T
        values = [expected_rating(pmf(row)) for row in similarities.tolist()]
        by_class = {
            name: dict(zip(phrases, values[index * len(phrases):(index + 1) * len(phrases)]))
            for index, (name, phrases) in enumerate(PROBES.items())
        }
        means = {name: mean(scores.values()) for name, scores in by_class.items()}
        gap = min(by_class["yes"].values()) - max(by_class["no"].values())
        tested.append({
            "embedding": embedding, "revision": revision,
            "anchors": anchors, "scores": by_class, "means": means, "yes_no_gap": gap,
            "passed": means["no"] < means["unsure"] < means["yes"] and gap > 0,
        })
    save(args.out, tested)
    for index, result in enumerate(tested, 1):
        print(index, result["passed"], {k: round(v, 3) for k, v in result["means"].items()},
              f"gap {result['yes_no_gap']:+.3f}")


if __name__ == "__main__":
    main()
