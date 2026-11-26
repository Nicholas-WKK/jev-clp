"""Evaluate this experiment on all eleven public vision benchmarks."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import decision_index
DEFAULT_KIT = str(Path(decision_index.__file__).resolve().parents[1])
EXCLUDED_BENCHMARKS = ()
SCORE_SCOPE = "public_vision_11_benchmarks"


def verify_parallel(suite):
    """Same upstream digests and ordering; overlap network-filesystem reads."""
    from concurrent.futures import ThreadPoolExecutor
    from decision_index.vision import build
    from decision_index.vision.rows import verify
    original = build.images_digest

    def digest(root, items):
        files = sorted({p for it in items for p in it["images"] + ([it["clip_image"]] if it.get("clip_image") else [])})
        with ThreadPoolExecutor(max_workers=16) as pool:
            hashes = list(pool.map(lambda f: build.sha256_file(Path(root) / f), files))
        return hashlib.sha256("".join(f"{f} {sha}\n" for f, sha in zip(files, hashes)).encode()).hexdigest()

    build.images_digest = digest
    try:
        return verify(suite)
    finally:
        build.images_digest = original


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def subset_rows(rows):
    return [r for r in rows if r["benchmark"] not in EXCLUDED_BENCHMARKS]


def score_subset(rows, preds):
    """Keep official skill/clipping/weights, with the excluded benchmark absent."""
    from decision_index.vision import spec
    from decision_index.vision.score import score
    panel = [b["name"] for b in spec.BENCHMARKS if b["name"] not in EXCLUDED_BENCHMARKS]
    rows = subset_rows(rows)
    result = score(rows, preds)
    result.update(
        score_scope=SCORE_SCOPE,
        score_label="Public Vision (all 11 benchmarks)",
        excluded_benchmarks=list(EXCLUDED_BENCHMARKS),
        included_benchmarks=panel,
        total_rows=len(rows),
        total_weight=sum(b["weight"] for b in spec.BENCHMARKS if b["name"] in panel),
        complete=set(result["benchmarks"]) == set(panel) and result["missing_rows"] == 0,
        official_public_complete=result["complete"],
    )
    return result


def merge_and_score(out, rows, rows_path):
    from decision_index.vision.rows import read_rows
    from decision_index.vision.score import predictions
    wanted = {r["id"]: r["_evaluation"]["payload_sha256"] for r in rows}
    merged = {}
    for file in sorted((out / "shards").glob("rank-*/results.jsonl")):
        for line in file.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            rid = r["run_id"]
            if rid not in wanted or r["payload_sha256"] != wanted[rid]:
                raise ValueError(f"Unexpected/stale result in {file}: {rid}")
            merged[rid] = r
    with (out / "results.jsonl").open("w") as f:
        for row in rows:
            if row["id"] in merged:
                f.write(json.dumps(merged[row["id"]], ensure_ascii=False) + "\n")
    # Smoke predictions still use ALL rows of the eleven-benchmark panel as denominator.
    scores = score_subset(read_rows(rows_path), predictions(out / "results.jsonl"))
    statuses = dict(collections.Counter(r["status"] for r in merged.values()))
    scores["run_status_counts"] = statuses
    scores["selected_rows"] = len(rows)
    scores["evaluation_method"] = "Contextual candidate/decide readout matching v7 training prompts in the JEV framework; see run-config.json and shard environment.json"
    write_json(out / "vision-scores.json", scores)
    budgets = [json.loads(p.read_text()) for p in sorted((out / "shards").glob("rank-*/environment.json"))]
    write_json(out / "environment.json", {"engine": "jev_clp.engine:VisionEngine", "engine_options": budgets[0].get("engine_options", {}) if budgets else {}, "model_source": budgets[0].get("model_source", {}) if budgets else {}, "hardware": [e.get("gpu") for e in budgets], "shards": budgets, "latency": "Multi-GPU batch throughput; not the board's serial RTX PRO 6000 latency qualification.",
        "effective_image_budget": {
            "max_image_pixels": max((e.get("effective_image_budget", {}).get("max_image_pixels", 0) for e in budgets), default=0),
            "max_image_tokens": max((e.get("effective_image_budget", {}).get("max_image_tokens") or 0 for e in budgets), default=0)}})
    print(json.dumps(scores, indent=2), flush=True)
    return scores


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kit", default=DEFAULT_KIT)
    ap.add_argument("--suite", required=True, help="Verified shared vision suite")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="evalresult/public-11")
    ap.add_argument("--batch", type=int, default=4, help="Image questions per GPU batch")
    ap.add_argument("--per-benchmark", type=int, help="Smoke only: N rows per benchmark, including its most-image row")
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()
    if a.batch < 1 or (a.per_benchmark is not None and a.per_benchmark < 1):
        ap.error("Batch sizes and per-benchmark must be positive")
    sys.path.insert(0, str(Path(a.kit).resolve()))
    from decision_index.vision.rows import read_rows
    from decision_index.vision.run import run
    from decision_index.vision import spec
    local_suite = Path("work/vision")
    suite = Path(a.suite or (local_suite if (local_suite / "vision-rows.jsonl").is_file()
                            else Path(a.kit) / "work/vision")).resolve()
    rows_path = suite / "vision-rows.jsonl"
    all_rows = read_rows(rows_path)
    evaluation_rows = subset_rows(all_rows)
    rows = evaluation_rows
    if a.per_benchmark:
        chosen = set()
        for b in spec.BENCHMARKS:
            group = [r for r in evaluation_rows if r["benchmark"] == b["name"]]
            # Exercise multi-image inputs as well as every benchmark.
            ordered = sorted(group, key=lambda r: -len(r["images"]))
            chosen.update(r["id"] for r in ordered[:a.per_benchmark])
        rows = [r for r in evaluation_rows if r["id"] in chosen]
    out = Path(a.out).resolve()
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    config = {"kit": str(Path(a.kit).resolve()), "kit_commit": subprocess.check_output(
        ["git", "-C", a.kit, "rev-parse", "HEAD"], text=True).strip(),
        "suite": str(suite), "model": str(Path(a.model).resolve()),
        "rows_sha256": hashlib.sha256(rows_path.read_bytes()).hexdigest(),
        "engine_sha256": hashlib.sha256((Path(__file__).resolve().parents[1] / "jev_clp/engine.py").read_bytes()).hexdigest(),
        "training_collator_sha256": hashlib.sha256(Path(__file__).resolve().parents[1].joinpath("jev_clp/collator.py").read_bytes()).hexdigest(),
        "model_name": "Jev-CLP-0.8B-v1.0", "truncation": False, "min_pixels": 28 * 28, "world_size": world, "batch": a.batch,
        "per_benchmark": a.per_benchmark, "max_pixels": 1638400,
        "score_scope": SCORE_SCOPE, "excluded_benchmarks": list(EXCLUDED_BENCHMARKS),
        "evaluation_rows": len(evaluation_rows),
        "method": "Training state/question/option/decide markers; candidates encoded in the same prompt; normalized candidate-end/decide hidden states and dot products; MMMU-Pro uses image-rendered options and letter candidates, up to 12 choices."}
    if a.score_only:
        saved = json.loads((out / "run-config.json").read_text())
        for k in ("rows_sha256", "suite", "per_benchmark", "score_scope", "excluded_benchmarks"):
            if saved.get(k) != config[k]:
                raise ValueError(f"Score selection differs from existing run: {k}")
        merge_and_score(out, rows, rows_path)
        return
    import torch.distributed as dist
    if world > 1:
        dist.init_process_group("gloo")
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        cfg = out / "run-config.json"
        if cfg.exists() and json.loads(cfg.read_text()) != config:
            raise ValueError("Run configuration changed; use a new --out directory to avoid mixing predictions")
        print("Verifying all suite files against official pins (16 parallel image reads)...", flush=True)
        report = verify_parallel(suite)
        write_json(out / "verify.json", report)
        if not report["ok"]:
            raise ValueError(f"Official suite verification failed; inspect {out / 'verify.json'}")
        # Require exact benchmark panel/counts, beyond the kit's verify checks.
        actual = dict(collections.Counter(r["benchmark"] for r in all_rows))
        expected = {k: v["rows"] for k, v in spec.pins()["benchmarks"].items()}
        if actual != expected or len({r["id"] for r in all_rows}) != len(all_rows):
            raise ValueError("Unexpected benchmark counts or duplicate row IDs")
        write_json(cfg, config)
        print(f"Evaluating {len(rows)}/{len(evaluation_rows)} rows; excluded: {EXCLUDED_BENCHMARKS}", flush=True)
    if world > 1:
        dist.barrier()
    shard_dir = out / "shards" / f"rank-{rank:03d}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_rows = shard_dir / "rows.jsonl"
    with shard_rows.open("w") as f:
        for r in rows[rank::world]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if rows[rank::world]:
        run("jev_clp.engine:VisionEngine", dict(model=a.model,
            device=f"cuda:{os.environ.get('LOCAL_RANK', '0')}", max_pixels=1638400),
            suite, shard_dir, rows_path=shard_rows, chunk=a.batch, workers=1)
    if world > 1:
        dist.barrier()
    if rank == 0:
        scores = merge_and_score(out, rows, rows_path)
        if scores["run_status_counts"].get("error", 0):
            raise RuntimeError("Some rows errored; rerun identical command to retry, or inspect results.jsonl")
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
