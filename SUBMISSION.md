# Decision Index Vision submission instructions

Display name: **Jev-CLP-0.8B-v1.0**. Track: **vision**. This is an author-supplied contextual
similarity engine, not a stock generative VLM engine.

After company approval, upload the model directory contents to a private Hub model
repository, and this code directory unchanged to private company Git / GitHub.
Grant maintainers access to the model, code and results. Never post credentials
in a public PR. Coordinate access separately with maintainers.

Run the exact commands in README and upload the complete exported run directory
to a Hub **dataset**. `vision-scores.json` must say `complete=true`; preserve
`results.jsonl` or its lossless gzip unchanged so reviewers can rescore it.
Upload environment, run configuration and verification reports as well. Do not
upload benchmark images, suite rows, shard `rows.jsonl`, or training data.

Open a PR to apolinario/decision-index adding a **vision** entry to
`submissions/README.md`. Include the following actual values in the PR; they are
deployment metadata, not code changes:

1. Display name `Jev-CLP-0.8B-v1.0` and private Hub model link + immutable model revision.
2. Results dataset link + revision and run path containing `vision-scores.json`.
3. Private inference code link + immutable Git commit and access instructions.
4. Engine `jev_clp.engine:VisionEngine`; kit commit `25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d`.
5. Exact command, device, chunk/batch, worker count and rank count used for that run.
6. BF16 / SDPA / right padding / no truncation; native image processing with
   min_pixels=784 and max_pixels=1638400 (lower training cap lifted).
7. Declared limits from README; actual `effective_image_budget` from the run.
8. Hardware and software versions; indicate throughput versus serial latency.
9. Author Public Vision Index; no private or accepted Full result is claimed.

The maintainers run the private half and measure admission latency themselves.
On one RTX PRO 6000, median, mean and p80 request latency must each be <=1000 ms.
For their serial run set chunk=1/workers=1 with the same engine/model/prompt/budget.
Batch size 4 is the author quality-run setting, not a request to replace that test.

No external account, upload, Git push or leaderboard submission is performed by
this preparation. Repository commits/revisions become available only after upload.

## Training-data disclosure to accompany submission

The model author personally spent an afternoon labeling camera-motion directions
in hongchi/wild6dv2 videos. The training subset contains 1,384 source videos,
expanded to 5,536 examples using two frame-pair selections and both temporal
orders. After visually reviewing the videos, the author currently considers
them likely to come from different source videos than the BLINK evaluation
examples. Because the public BLINK data lacks an item-to-original-video mapping,
source-video disjointness has not been fully verified.
