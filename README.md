# Creative Panel SSR

Screen ad ideas with a fictional audience before producing the ads. This Python CLI gives each profile one pitch and asks whether they would try the workflow that week. It saves the answers and uses semantic similarity rating (SSR) to score them on a 1–5 scale. Read the answers to find objections worth testing with real users.

## Replay the example

Run this from the repository root. It uses saved replies and similarity scores to replay both runs. Once NumPy is installed, it runs offline without model credentials.

```sh
uv run --with numpy python round2/calibrated/titan_replay.py \
  round2/calibrated/titan-similarities.json.gz --out /tmp/creative-panel-comparison.json
```

It prints the top three for calibrated MiniLM and the Titan configurations and saves the full comparison. To recompute the local MiniLM scores from scratch, follow the [calibration commands](round2/calibrated/README.md#reproduce-the-comparison).

The original single-anchor-set MiniLM replay uses only the Python 3.10+ standard library.

```sh
python3 round2/stability.py round2/study.json round2/responses.json \
  round2/similarities.json /tmp/creative-panel-report.json \
  --anchor 4 --blind round2/intent-codes.json
```

Replay the repeat with `responses-repeat.json`, `similarities-repeat.json` and `intent-codes-repeat.json` in `round2/`. The command prints each score and writes the result as JSON. Run `python3 -m unittest -v` to check the calculation, replay and edited-pitch workflow.

## Example results

I’d test **“Read your chapter in six lines”** against the citation video first. Both the outline and synthesis pitches made the top three in both runs. I chose the outline because the viewer can watch a student spot a misplaced definition and move it. The scores leave room for either idea to do better in a live ad.

The table shows the first MiniLM run on December 3, 2026. Each score is the mean across 24 fictional PhD profiles on a 1–5 scale. Repeating the exercise with the same profiles changed which pitch came first. [Compare both runs and the benchmarks](round2/calibrated/README.md#replay-of-both-original-runs)

| Pitch | First-run mean (1–5) |
|---|---:|
| Would you use that word in your defense? | 3.377 |
| Read your chapter in six lines | 3.356 |
| Four authors. What’s your point? | 3.317 |
| Before you save another paper, name the gap | 3.307 |
| The paper you remember but can’t name | 3.282 |
| Where did you fix it? | 3.270 |
| Which result is the paper about? | 3.175 |
| Your discussion is repeating your results | 3.123 |
| Citations in seconds (benchmark) | 3.275 |
| A better way to write (weak control) | 3.139 |

Calibration improved the ordering of clear yes and unsure replies from 44% to 86% of 308 pairs on the held-out set. Amazon Titan was close on that check and separated refusals from hesitation less reliably. With Titan, “Where did you fix it?” made both top threes. Use the panel to choose what to test and use the live ads to measure response. [Calibration and both replays](round2/calibrated/README.md) · [Method and scoring errors](METHOD.md#what-the-checks-caught)

## Try a change

Copy the study, load the six calibrated anchor sets and edit the `text` of one concept. Keep its `id`. Generating new replies requires a signed-in Codex CLI and access to the selected model. With `--reuse`, this example collects 24 new replies and keeps the 216 replies to unchanged pitches.

```sh
mkdir -p work
python3 - <<'PY'
import json
from pathlib import Path

study = json.loads(Path("round2/study.json").read_text())
anchors = json.loads(Path("round2/calibrated/anchors.json").read_text())
study["anchor_sets"] = anchors["six_trial_sets"]
Path("work/study.json").write_text(json.dumps(study, indent=2) + "\n")
PY
# Edit one concept's text in work/study.json.
python3 isolated.py responses work/study.json --out work/responses.json \
  --checkpoint work/checkpoints --reuse round2/responses.json
```

Run the scoring command below for the new replies. The first run may download the pinned encoder from Hugging Face.

```sh
uv run --with sentence-transformers==5.5.1 python panel.py score \
  work/study.json work/responses.json --encoder multilingual-minilm \
  --save-cache work/similarities.json --out work/report.json
```

The scoring command prints the mean across the six anchor sets. The saved cache lets you replay the scores with `panel.py score` and `--cache work/similarities.json`. For the PhD example, `python3 isolated.py profiles --help` shows how to generate a panel from `round2/design.json`. You can also edit profiles directly in a copy of the study.
