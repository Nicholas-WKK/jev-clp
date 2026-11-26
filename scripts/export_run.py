"""Copy the untouched complete public run files for upload as a private Hub dataset."""
import argparse
import gzip
import json
import shutil
from pathlib import Path

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir",type=Path)
    ap.add_argument("output_dir",type=Path)
    a=ap.parse_args()
    scores=json.loads((a.run_dir/"vision-scores.json").read_text())
    if not scores.get("complete"):
        raise ValueError("Refusing to export an incomplete public run")
    if a.output_dir.exists():
        raise FileExistsError("Use a new export directory to avoid mixing runs")
    a.output_dir.mkdir(parents=True)
    for name in ("vision-scores.json","environment.json","run-config.json","verify.json","status.json"):
        if (a.run_dir/name).exists():
            shutil.copy2(a.run_dir/name,a.output_dir/name)
    with (a.run_dir/"results.jsonl").open("rb") as src, gzip.open(a.output_dir/"results.jsonl.gz","wb") as dst:
        shutil.copyfileobj(src,dst)
    print(a.output_dir)

if __name__=="__main__":
    main()
