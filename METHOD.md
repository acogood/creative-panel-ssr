# Method and checks

Use the panel to compare messages and read the reasons behind the scores. Keep a familiar benchmark and a weak pitch in the same format as the candidates. Give every profile the same question about an action they could take this week.

## Panel and prompts

The example covers 24 fictional U.S. PhD students writing or revising a dissertation chapter in English. NSF data informed plausible ages and fields. The panel covers four broad fields and three writing stages, with two profiles per field and stage. It also varies writing language, time and AI-use constraints. These are coverage choices. The example gives every profile equal weight. [Panel assignments](round2/design.json) · [NSF age table](https://ncses.nsf.gov/pubs/nsf25349/assets/data-tables/tables/nsf25349-tab003-007.pdf) · [NSF graduate enrollment](https://ncses.nsf.gov/surveys/graduate-students-postdoctorates-s-e/2024)

`gpt-6-luna` generated each profile in a separate call from its own assignment. It also answered each pitch in a fresh call at low reasoning effort. That prompt contains one profile, one pitch and the same three questions about reaction, intent and obstacle. The second run used the same profiles and pitches in a different call order. Each run collected 240 replies across the ten pitches. [Study](round2/study.json) · [First replies](round2/responses.json) · [Repeat replies](round2/responses-repeat.json)

## How scoring works

SSR compares the intent sentence with five anchor phrases per set. Within each set, it subtracts the smallest cosine similarity and normalizes the differences into weights that sum to one. It averages the distributions across sets and reports the weighted mean on the 1–5 scale across profiles. The paper evaluated purchase intent for consumer product concepts. This example uses six sets about trying a writing workflow that week. [Maier et al., Appendix A.4.3](https://arxiv.org/html/2510.08338v3) · [Trial-intent anchors](round2/calibrated/anchors.json)

## What the checks caught

- **An explicit refusal outranked a yes.** With the original MiniLM encoder and anchor set 3, “No thanks, I won’t be using it on my draft” scored 3.98 out of 5. “Yes, I’m going to do this before Friday” scored 1.66. Across five anchor sets and two encoders, only set 4 with multilingual MiniLM put every clear yes above every clear no on the 24 probe sentences and ordered the mean scores for no, unsure and yes. I fixed that combination before reading the panel answers. [Original encoder](round2/calibration.json) · [Multilingual encoder](round2/calibration-multilingual.json)
- **An unsure reply scored 4.24 out of 5.** It said the writer was unsure about trying the tool that week. I found this by reading the intent separately from the score. For calibration, an assistant labeled 121 shuffled synthetic replies without pitch names, profile details or scores. I selected the encoder and anchors on 67 replies and checked them on 54 replies from separate profiles. Clear yes ranked above unsure in 86% of 308 held-out pairs, up from 44% with the original scorer. [Labels and results](round2/calibrated/README.md)
- **The order depended on the encoder.** Both calibrated MiniLM runs put the outline and synthesis pitches in the top three. Titan put terminology and corrections in both of its top threes using the same replies and anchors. MiniLM gave better agreement with the held-out intent labels. The 4,000 paired profile resamples measure how sensitive the ranks are to this panel’s mix. The close scores helped narrow the list for live testing. [Both replays](round2/calibrated/results-with-titan.json)
- **Edited inputs need fresh answers.** The replay checks a fingerprint of each input prompt. A pitch edit makes the old replies to that pitch stale. The collector can reuse the unchanged pitches and request the missing replies. The tests cover this path and the scoring equation. [Tests](test_panel.py)

The panel gives creative hypotheses and examples of objections. A live test measures what customers do.
