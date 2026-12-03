# SSR calibration improved intent scoring and modestly improved top-three overlap

Six trial-intent anchor sets with multilingual MiniLM improved the distinction between an explicit plan and an uncertain reply. The two SSR top threes shared two candidates, up from one. The order across all eight candidates became less consistent. The three highest two-run means still belong to terminology, outline and synthesis. They span 0.006 points on the 1–5 scale.

## The annotation and comparison

I sampled replies from both December 3, 2026 runs, with three replies per run and pitch within each of two profile groups. I sampled with seed 62031 and removed duplicate text, giving priority to the evaluation group. I supplemented the calibration group with 26 unique replies that used positive, negative or uncertain wording so it had enough examples of clear intent. The 67 calibration sentences and 54 held-out sentences come from separate sets of 12 synthetic profiles. I read and labeled each sampled intent sentence in the chat with the old model codes, pitch, profile and SSR score hidden. The annotations came from an AI assistant and the text came from synthetic respondents. [Labeled responses](labels.csv)

The label answers whether the writer would personally try the workflow that week. A firm refusal for the week is **no**. An open condition, such as needing permission or waiting for the right task, is **unsure**. An explicit plan to try with an allowed input, such as a public source, is **yes**. For example, “I would try it with public sources” signals a plan with a bounded input, while “I would try it if I can use public sources” leaves the decision open. The held-out set contains 18 no, 22 unsure and 14 yes replies.

The six-config comparison crosses the two pinned MiniLM encoders with the current Q6 anchor set, the two agreement sets in the authors' public README, and six new five-point sets adapted to trying a workflow. Every configuration uses the paper's minimum subtraction, per-set normalization and distribution averaging at `T = 1`, `epsilon = 0`. The paper used `text-embedding-3-small` and six purchase-intent sets. The paper describes those sets and gives examples. I could verify the two public README sets in the authors' implementation. This comparison uses its default local encoder and separately tests the paper's six-set construction with trial-intent wording. The paper's API encoder requires credentials unavailable in this run. [Anchor text](anchors.json) · [Paper, Appendix A.4.3 and C.1](https://arxiv.org/html/2510.08338v3) · [Authors' public implementation](https://github.com/pymc-labs/semantic-similarity-rating)

## Held-out results

Pairwise AUC is the share of pairs for which the score puts the stronger intent first, with half credit for ties. I selected the encoder and anchors by averaging the two adjacent-class AUCs on the 67 calibration sentences. For the classification check, I also fitted two score thresholds on that group, maximizing mean recall across the three labels. I then evaluated the fixed settings on the 54 held-out sentences. The thresholds are for diagnosing classification. The pitch replay averages the original 1–5 expected SSR scores from each configuration.

| Encoder and anchors | Calibration AUC, mean of adjacent pairs | Held-out no vs unsure AUC | Held-out unsure vs yes AUC | Held-out adjacent AUC, mean | Held-out mean recall |
|---|---:|---:|---:|---:|---:|
| Multilingual MiniLM + Q6 set 4 | 0.768 | 0.904 | 0.435 | 0.670 | 53.7% |
| MiniLM + Q6 set 4 | 0.520 | 0.624 | 0.247 | 0.435 | 37.9% |
| MiniLM + authors' README sets | 0.708 | 0.768 | 0.679 | 0.723 | 62.4% |
| Multilingual MiniLM + authors' README sets | 0.840 | 0.783 | 0.883 | 0.833 | 63.1% |
| MiniLM + six trial-intent sets | 0.641 | 0.884 | 0.851 | 0.867 | 66.0% |
| **Multilingual MiniLM + six trial-intent sets** | **0.853** | **0.934** | **0.857** | **0.896** | **74.4%** |

The selected configuration increased the mean score for yes relative to unsure from −0.016 to +0.319 points on the held-out sentences. At the fitted thresholds it recovered all 14 yes replies and 14 of 18 no replies. It correctly labeled 10 of 22 unsure replies and called nine of them yes. These checks cover one annotator and a small set of synthetic language.

## Replay of both original runs

Each score is a mean of 24 original replies from one run. The two runs use the same profiles. The top-three comparison covers the eight new angles. The citation benchmark and weak control sit outside that ranking.

| New angle | Previous run one | Previous run two | Calibrated run one | Calibrated run two | Calibrated two-run mean |
|---|---:|---:|---:|---:|---:|
| Would you use that word in your defense? | 3.403 | 3.315 | 3.377 | 3.272 | 3.324 |
| Read your chapter in six lines | 3.375 | 3.362 | 3.356 | 3.291 | 3.323 |
| Four authors. What’s your point? | 3.288 | 3.376 | 3.317 | 3.320 | 3.318 |
| Before you save another paper, name the gap | 3.276 | 3.289 | 3.307 | 3.248 | 3.278 |
| Where did you fix it? | 3.253 | 3.244 | 3.270 | 3.262 | 3.266 |
| The paper you remember but can’t name | 3.386 | 3.174 | 3.282 | 3.241 | 3.262 |
| Which result is the paper about? | 3.282 | 3.335 | 3.175 | 3.244 | 3.209 |
| Your discussion is repeating your results | 3.141 | 3.165 | 3.123 | 3.295 | 3.209 |
| Citations in seconds (benchmark) | 3.494 | 3.502 | 3.275 | 3.376 | 3.326 |
| A better way to write (weak control) | 3.230 | 3.248 | 3.139 | 3.259 | 3.199 |

Outline and synthesis were in both calibrated top threes. Terminology led the first run, while discussion placed second in the repeat. Spearman rank correlation across the eight concepts fell from 0.405 to 0.238. Across 4,000 paired profile resamples (seed 62501), the number of shared top-three angles rose from 1.21 to 1.41 on average. The full top three matched in 1.6% of baseline draws and 3.7% of calibrated draws. The citation benchmark still beat the weak control in both runs and stayed close to the top three angles on the two-run mean. Use the existing video as the live control and keep the three challengers on the shortlist. [Full results](results.json)

## Reproduce the comparison

From the project directory, score the two pinned local encoders on the saved replies.

```bash
uv run --with sentence-transformers==5.5.1 python q6/round2/calibrated/compare.py
```

To include the paper's encoder with the available anchor sets, run with `OPENAI_API_KEY` set. The API receives the synthetic intent sentences and anchors.

```bash
uv run --with sentence-transformers==5.5.1 --with openai python q6/round2/calibrated/compare.py \
  --openai --out q6/round2/calibrated/results-with-openai.json
```

## AWS Bedrock comparison

I used Amazon Titan Text Embeddings V2 in `us-east-1` through AWS CloudShell. The account already had access to Titan. Cohere Embed v4 showed no active model agreement. Titan processed 295 distinct synthetic intent sentences and 45 anchor phrases in 340 requests, using 6,476 input tokens in the completed run. It returned 1,024-dimensional normalized vectors. The replay uses the same labels, anchor sets, scoring formula and 24 replies per pitch per run as the local comparison. [AWS Titan model](https://docs.aws.amazon.com/bedrock/latest/userguide/titan-embedding-models.html) · [Similarity export](titan-similarities.json.gz)

| Metric with six trial-intent sets | Multilingual MiniLM | Titan V2 |
|---|---:|---:|
| Calibration AUC, mean of adjacent pairs, 67 replies | 0.853 | 0.833 |
| Held-out AUC, mean of adjacent pairs, 54 replies | 0.896 | 0.813 |
| Held-out AUC, no vs unsure, 18 no and 22 unsure | 0.934 | 0.775 |
| Held-out AUC, unsure vs yes, 22 unsure and 14 yes | 0.857 | 0.851 |
| Held-out mean recall across three intent labels | 74.4% | 66.5% |
| Top-three candidates shared across the two runs | 2 | 2 |
| Spearman rank correlation across the eight concepts | 0.238 | 0.381 |

| Position | Titan run one | Titan run two |
|---|---|---|
| 1 | Would you use that word in your defense? (3.539) | Would you use that word in your defense? (3.466) |
| 2 | Where did you fix it? (3.462) | Your discussion is repeating your results (3.458) |
| 3 | Four authors. What’s your point? (3.457) | Where did you fix it? (3.452) |

Titan and MiniLM separated yes from unsure at similar rates. MiniLM distinguished refusal from uncertainty more reliably and still leads on the preselected calibration metric. Titan ranked the terminology and corrections angles in both top threes. The two-run mean placed terminology and outline in the top three with both encoders. Synthesis came third with MiniLM and fourth with Titan, while corrections rose to second with Titan. The live shortlist still uses MiniLM and pitch evidence. The corrections angle is a plausible backup to test if a clear demo is available. [All scores and bootstrap results](results-with-titan.json)

Replay the saved Titan similarities locally with NumPy. The script checks that the export matches the exact responses and anchors before it scores them.

```bash
uv run --with numpy python q6/round2/calibrated/titan_replay.py \
  q6/round2/calibrated/titan-similarities.json.gz
```
