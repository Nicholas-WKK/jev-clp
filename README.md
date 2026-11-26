# Jev-CLP-0.8B-v1.0

**Jev Decision Model with Contrastive Learning and Pretraining**  
中文：Jev：基于对比学习与预训练的决策模型。

This is the inference release of the v5.7 two-epoch experiment. Code and complete
merged model weights are reviewed and distributed separately. This repository
can be transferred unchanged from the company Git service to a private GitHub
repository. Model location, suite location and output location are runtime inputs;
no company filesystem, account name or future Hub namespace is required in source.

## Status and measured results

The original author run scores **61.43992716 Public Vision Index**,
with `complete=true`, 12,210/12,210 successful requests and all 11 benchmarks.
It used 8 NVIDIA A100-SXM4-40GB GPUs, batch size 4 per GPU, BF16 and SDPA.
This is an author self-test, not an accepted leaderboard result or a private score.
Vision Full is 50% public + 50% private; maintainers evaluate the private half.
The index is chance-corrected and is **not accuracy**.

| Benchmark | Rows | Accuracy (%) | Skill × 100 |
|---|---:|---:|---:|
| CV-Bench | 2038 | 78.4102 | 64.3835 |
| BLINK | 961 | 82.4142 | 72.7749 |
| RealWorldQA | 589 | 65.1952 | 43.1214 |
| CharXiv | 532 | 67.2932 | 56.3910 |
| InfographicVQA | 244 | 87.7049 | 83.6066 |
| Mind2Web | 973 | 86.6393 | 82.1857 |
| Winoground | 800 | 76.3750 | 52.7500 |
| KIE (CORD+FUNSD) | 2465 | 94.8073 | 91.4510 |
| Moderation (Hateful Memes) | 1213 | 67.2712 | 34.5425 |
| R-Bench-M | 665 | 42.1053 | 30.5159 |
| MMMU-Pro vision | 1730 | 21.7919 | 10.2996 |

Exact original scores are in `metrics/original-vision-scores.json`.
Release verification scores and comparison are stored in `metrics/` when complete.
BF16 arithmetic and different batch grouping/hardware may produce small numerical
differences; consult the release comparison rather than assuming bitwise parity.

## Installation

Use Python 3.10 and a compatible NVIDIA CUDA environment. Tested versions are in
`requirements.txt` (PyTorch 2.13.0+cu129, Transformers 5.15.0). Install matching CUDA
PyTorch/torchvision wheels before the remaining requirements. CUDA extensions may
need compilation against the installed PyTorch and CUDA toolkit.

```bash
cd /path/to/this/code-repository
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pip install 'decision-index[vision] @ git+https://github.com/apolinario/decision-index.git@25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d'
```

The official kit is a separate dependency pinned to the original run's commit;
we do not vendor or modify its source. Run from an activated environment. Shell
launchers intentionally do not depend on a company-specific activation script.

## Obtain the separately approved model

Extract the model archive and use the directory containing `config.json` and
`model.safetensors`. These are complete merged weights; no LoRA merge, training
checkpoint, external base weights or original project checkout is needed.
`metrics/checkpoint-sha256.json` identifies the original checkpoint files.

After private Hub upload, either download a pinned revision first, or pass its
repository ID to the engine. Authenticate with an account authorized to read it;
never put access tokens in source, Git history or README.

```bash
hf auth login
hf download "$MODEL_REPO" --revision "$MODEL_REVISION" --local-dir ./models/Jev-CLP-0.8B-v1.0
export MODEL_DIR=./models/Jev-CLP-0.8B-v1.0
```

`MODEL_REPO` and `MODEL_REVISION` are supplied at deployment time after approval.
They are not unresolved source-code settings. The engine also accepts
`--model "$MODEL_REPO" --option revision="$MODEL_REVISION"` directly.

## Official public evaluation

Build your own suite using the official instructions and accept gated-source
terms first. The suite itself must remain private; do not put its images or rows
in this code repository. Verify it before running.

```bash
decision-index suite rebuild --vision --work work
decision-index vision verify --dir work/vision
bash run_public.sh "$MODEL_DIR" work/vision runs/Jev-CLP-0.8B-v1.0
```

This calls the **official `vision pipeline`** using
`--engine jev_clp.engine:VisionEngine --chunk 4 --workers 1`, with
`--option device=cuda:0 --option max_pixels=1638400`. Scoring and response
validation are performed by the official kit. Do not skip suite verification.

To preserve the original eight-rank row assignment and per-rank batch grouping:

```bash
NPROC=8 BATCH_SIZE=4 bash run_public_distributed.sh "$MODEL_DIR" work/vision runs/Jev-CLP-0.8B-v1.0-8gpu
```

The distributed harness invokes the same official runner, response validator and
vision scorer on deterministic rank-strided rows and merges them in suite order.
For official single-request execution use `BATCH_SIZE=1 bash run_public.sh ...`.
Both `__call__(state, questions, images=(), prompt=None)` and `batch(payloads)`
are implemented. No server is required. The leaderboard's serial RTX PRO 6000
latency admission test remains the maintainers' responsibility; A100 throughput
must not be advertised as that latency qualification.

To export a complete run for the separate private results dataset (without suite
images or shard gold rows):

```bash
python scripts/export_run.py runs/Jev-CLP-0.8B-v1.0 /path/to/new-results-export
```

The results file is compressed losslessly and is otherwise untouched.

## Fixed inference settings and method

`inference-settings.json` is the machine-readable reference. The engine loads
BF16 weights with SDPA, right padding, `min_pixels=784`, `max_pixels=1638400`.
The saved training processor's lower 1 MP cap is overridden at runtime to 1.6 MP.
The official image cap preserves aspect ratio; the native processor then forms
its patches. Actual pixel/token budgets are recorded in result environments.

Each request uses the same instruction:
`Represent the image and question to match the correct answer.`
The user message contains state/question markers, ordered images, the question,
and every candidate in its original order between candidate markers, followed
by the decide marker. Control-token-like text is escaped. One backbone forward
produces L2-normalized candidate-end and decide vectors. BF16 dot products give
the scores; argmax chooses the answer and float32 softmax returns a probability
for every supplied option. No candidate filtering, deduplication, generation,
fitted temperature, benchmark-name routing or answer-key access is used.
For image-rendered choices the supplied letter criteria are scored. The official
generation readout hint is logged but does not alter this fixed embedding prompt.

Declared limits: one choice question, empty state, 2–12 options, at most 8 images,
and 262,144 input tokens. Requests exceeding limits return
`Unsupported`; text is never truncated. Release tokenization disables the
training collator's historical `longest_first` flag. The release comparison checks
the effect of this portability/compliance change on the full public suite.

## Training summary and provenance

The model combines prior contrastive pretraining with two epochs of contextual
candidate/decide fine-tuning on 108,450 examples, LoRA rank 8 / alpha 16,
learning rate 2e-4, seed 20261023. The final LoRA weights are already merged.
The training collection includes Wild6Dv2 manual camera-direction pairs and
SugarCrepe/ARO examples. The model author personally spent an afternoon labeling
the camera-motion direction of the videos. The training subset uses 1,384 videos,
expanded to 5,536 examples using two frame-pair selections and both temporal orders.
After visually reviewing the videos, the author currently considers them likely
to come from different source videos than the BLINK evaluation examples. BLINK Multi-view Reasoning cites Wild6D; whether the
Wild6Dv2 collection shares original videos with it has **not been established**.
We do not claim that source-video overlap has been ruled out. Training data and
the pretraining pipeline are not distributed as part of this inference release.

## Submission and private access

See `SUBMISSION.md`, including its training-data disclosure to accompany the PR. Grant the maintainers access to the private model, private
code and result dataset, and communicate exact immutable revisions. Repository
names and external URLs are selected after company approval; supplying them to
the submission does not require editing this reviewed inference repository.
The intended display name is `Jev-CLP-0.8B-v1.0`; the Hub repository ID and kit run directory
are independent identifiers. The engine also reports this display name in responses.

## Authorization and official references

Private evaluation authorization is in `LICENSE`; no general open-source license
is granted. Public release or a broader license requires separate company approval.
Third-party dependencies retain their own licenses; see `NOTICE.md`.

- [Official Vision submission rules](https://github.com/apolinario/decision-index/blob/main/docs/vision.md#submitting)
- [Pinned Vision specification](https://github.com/apolinario/decision-index/blob/25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d/docs/vision.md)
- [Custom engine contract](https://github.com/apolinario/decision-index/blob/25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d/docs/engines.md#writing-your-own)

## Verified release reproduction

The separately packaged checkpoint and isolated installed inference package were
run through the official runner/validator/scorer on all 12,210 public rows.
Public Vision Index: **61.43992716**, `complete=true`.
The original index was 61.43992716; delta:
+0.0000000000. Choices identical:
12210/12,210. All benchmark metrics identical:
True. All payload/image hashes match.
Maximum observed input length: 3,397 tokens; truncation disabled.
Maximum processed image size: 1,638,400 pixels.
Details: `metrics/release-vision-scores.json` and `metrics/release-comparison.json`.
Serial RTX PRO 6000 latency and private Full score remain unmeasured.
