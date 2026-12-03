# Creative Panel SSR

Screen ad ideas with a fictional audience before producing the ads. This Python CLI gives each profile one pitch and asks whether they would try the workflow that week. It saves the answers and uses semantic similarity rating (SSR) to score them on a 1–5 scale. Read the answers to find objections worth testing with real users.

## Replay the example

Run these commands from the repository root with Python 3.10 or later. The included responses and similarity cache make the replay work offline with the standard library.

```sh
python3 round2/stability.py round2/study.json round2/responses.json \
  round2/similarities.json /tmp/creative-panel-report.json \
  --anchor 4 --blind round2/intent-codes.json
```

Replay the repeat with `responses-repeat.json`, `similarities-repeat.json` and `intent-codes-repeat.json` in `round2/`. The command prints each score and writes the result as JSON. Run `python3 -m unittest -v` to check the calculation, replay and edited-pitch workflow.

## Example results

Two runs on December 3, 2026 tested eight ideas, a quick-citation benchmark and a weak generic pitch for an academic writing assistant. Each score is the mean SSR out of 5 for 24 simulated replies per pitch per run. Both runs used the same fictional profiles. “Clear yes” is a separate, blind reading of how many replies said they would try the workflow that week.

| Pitch | SSR, run 1 | SSR, run 2 | Clear yes, run 1 / run 2 |
|---|---:|---:|---:|
| Read your chapter in six lines | 3.375 | 3.362 | 5 / 5 |
| Would you use that word in your defense? | 3.403 | 3.315 | 10 / 8 |
| Four authors. What’s your point? | 3.288 | 3.376 | 5 / 2 |
| Which result is the paper about? | 3.282 | 3.335 | 1 / 3 |
| Before you save another paper, name the gap | 3.276 | 3.289 | 5 / 2 |
| The paper you remember but can’t name | 3.386 | 3.174 | 1 / 2 |
| Where did you fix it? | 3.253 | 3.244 | 3 / 2 |
| Your discussion is repeating your results | 3.141 | 3.165 | 3 / 6 |
| Citations in seconds (benchmark) | 3.494 | 3.502 | 3 / 3 |
| A better way to write (weak control) | 3.230 | 3.248 | 2 / 2 |

“Read your chapter in six lines” was the only new idea in the top three in both runs. I would test it against the citation benchmark first. The terminology pitch drew the most clear yes answers. The retrieval pitch moved from second to seventh among the new ideas. Use the scores to narrow a list for a live test. [First run](round2/stability.json) · [Repeat](round2/stability-repeat.json) · [Method and checks](METHOD.md)

## Try a change

Copy `round2/study.json` and edit the `text` of one concept. Keep its `id`. Generating new replies requires a signed-in Codex CLI and access to the selected model. With `--reuse`, this example collects 24 new replies and keeps the 216 replies to unchanged pitches.

```sh
mkdir -p work
cp round2/study.json work/study.json
# Edit one concept's text in work/study.json.
python3 isolated.py responses work/study.json --out work/responses.json \
  --checkpoint work/checkpoints --reuse round2/responses.json
```

To score the new replies, install the optional embedding dependency in a virtual environment. The first run may download the pinned encoder from Hugging Face.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install sentence-transformers==5.3.0
.venv/bin/python panel.py score work/study.json work/responses.json \
  --encoder multilingual-minilm --save-cache work/similarities.json
python3 round2/stability.py work/study.json work/responses.json \
  work/similarities.json work/report.json --anchor 4
```

The first scoring command creates the embeddings and prints the mean across all anchor sets as a diagnostic. The second prints the report for the anchor set that passed the example’s checks. For the PhD example, `python3 isolated.py profiles --help` shows how to generate a panel from `round2/design.json`. You can also edit profiles directly in a copy of the study.
