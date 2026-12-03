# Method and checks

Use the panel to compare messages and read the reasons behind the scores. Keep a familiar benchmark and a weak pitch in the same format as the candidates. Give every profile the same question about an action they could take this week.

## Panel and prompts

The example covers 24 fictional U.S. PhD students writing or revising a dissertation chapter in English. NSF data informed plausible ages and fields. The panel covers four broad fields and three writing stages, with two profiles per field and stage. It also varies writing language, time and AI-use constraints. These are coverage choices. The example gives every profile equal weight. [Panel assignments](round2/design.json) · [NSF age table](https://ncses.nsf.gov/pubs/nsf25349/assets/data-tables/tables/nsf25349-tab003-007.pdf) · [NSF graduate enrollment](https://ncses.nsf.gov/surveys/graduate-students-postdoctorates-s-e/2024)

`gpt-6-luna` generated each profile in a separate call from its own assignment. It also answered each pitch in a fresh call at low reasoning effort. That prompt contains one profile, one pitch and the same three questions about reaction, intent and obstacle. The second run used the same profiles and pitches in a different call order. Each run collected 240 replies across the ten pitches. [Study](round2/study.json) · [First replies](round2/responses.json) · [Repeat replies](round2/responses-repeat.json)

## How scoring works

SSR compares the intent sentence with five anchor phrases. It subtracts the smallest cosine similarity from the five values and normalizes the differences into weights that sum to one. The score is the weighted mean of ratings 1 through 5. The report averages those scores across profiles. This implements the default mapping in the paper’s Appendix A.5. The paper evaluated consumer product concepts. This example applies the method to an action a writer could take that week. [Maier et al., Appendix A.5](https://arxiv.org/html/2510.08338v3) · [Authors’ implementation](https://github.com/pymc-labs/semantic-similarity-rating)

## What the checks caught

- **An explicit refusal outranked a yes.** With the original MiniLM encoder and anchor set 3, “No thanks, I won’t be using it on my draft” scored 3.98 out of 5. “Yes, I’m going to do this before Friday” scored 1.66. Across five anchor sets and two encoders, only set 4 with multilingual MiniLM put every clear yes above every clear no on the 24 probe sentences and ordered the mean scores for no, unsure and yes. I fixed that combination before reading the panel answers. [Original encoder](round2/calibration.json) · [Multilingual encoder](round2/calibration-multilingual.json)
- **The order moved on replay with new model answers.** The citation benchmark beat the weak pitch in both runs. Some candidates moved several places. A second model, `gpt-6.1-sol`, coded the shuffled intent sentences as yes, unsure or no without seeing the pitches or scores. The report also resamples the same 24 profile rows 4,000 times per run to show how the order changes with the profile mix. Treat those frequencies as a check on this panel’s stability. [Blind reading](round2/read_intents.py) · [Ranking sensitivity](round2/stability.py)
- **Edited inputs need fresh answers.** The replay checks a fingerprint of each input prompt. A pitch edit makes the old replies to that pitch stale. The collector can reuse the unchanged pitches and request the missing replies. The tests cover this path and the scoring equation. [Tests](test_panel.py)

The panel gives creative hypotheses and examples of objections. A live test measures what customers do.
