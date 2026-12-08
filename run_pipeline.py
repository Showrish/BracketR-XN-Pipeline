"""Run the whole BracketR XN pipeline: PDFs -> crops -> SMILES -> validated, scored compounds.

    python run_pipeline.py --pdf-dir data/papers --out out/run \
        --answer-key "data/ground_truth_SMILES_confirmed_1,2,4,6,16,19.csv"

The three modules need different software (stage 3's MolScribe needs PyTorch, the
others do not), so each stage is started in its own environment, using the
interpreter commands in ``pipeline_config.yaml``. Stages exchange only files:

    stage 1-2  PDFs  ->  stage12/manifest.csv + crops/                       (Jirapa)
    stage 3    manifest  ->  stage3/predictions_<tool>.csv + markush_compounds.csv   (Showrish)
    stage 4-5  stage 3 files  ->  stage45/combined_predictions.csv + evaluation.csv  (Hinal)

A short record of the run (commands, times, counts, scores) is written to
``<out>/pipeline_run.json``. The run stops at the first stage that fails,
because every later stage depends on its files.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parent
DEFAULT_CONFIG = REPO / "pipeline_config.yaml"
STAGES = ("detect", "recognize", "evaluate")

# Files each stage must leave behind for the next one
EXPECTED = {
    "detect": ["stage12/manifest.csv"],
    "recognize": ["stage3/predictions_molscribe.csv", "stage3/markush_compounds.csv"],
    "evaluate": ["stage45/combined_predictions.csv"],
}


def load_config(path: Path) -> Dict:
    import yaml  # PyYAML is already needed by stages 1-2 and 3
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def stage_commands(args: argparse.Namespace, cfg: Dict, out: Path) -> Dict[str, List[str]]:
    """The command line for each stage, built from the arguments and the config."""
    python = cfg["python"]
    pdf_args = ["--pdf", *args.pdf] if args.pdf else ["--pdf-dir", args.pdf_dir]
    pdf_dir = str(Path(args.pdf[0]).parent) if args.pdf else args.pdf_dir

    detect = [*python["stage1_2"], "-m", "stage1_2_detection.cli", *pdf_args, "--out", str(out / "stage12")]
    if cfg["stage1_2"].get("overlay"):
        detect.append("--overlay")

    recognize = [*python["stage3"], "-m", "stage3_recognition.cli", "--manifest", str(out / "stage12" / "manifest.csv"),
                 "--out", str(out / "stage3"), "--pdf-dir", pdf_dir, "--tools", *cfg["stage3"]["tools"]]

    evaluate = [*python["stage4_5"], "-m", "stage4_5_evaluation.cli", "--stage3", str(out / "stage3"),
                "--out", str(out / "stage45"), "--min-confidence", str(cfg["stage4_5"]["min_confidence"])]
    if args.answer_key:
        evaluate += ["--answer-key", args.answer_key]
    return {"detect": detect, "recognize": recognize, "evaluate": evaluate}


def run_stage(name: str, command: List[str], log_path: Path) -> Dict:
    """Run one stage, showing its output live and keeping a copy in a log file."""
    print(f"\n=== {name}: {' '.join(command)}", flush=True)
    env = {**os.environ, "MPLBACKEND": "Agg"}   # notebooks set a plotting backend MolScribe cannot load
    start = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=REPO, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        code = process.wait()
    return {"command": command, "returncode": code, "seconds": round(time.time() - start, 1), "log": str(log_path)}


def _read_json(path: Path) -> Optional[Dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def collect_results(out: Path) -> Dict:
    """Headline numbers from each stage's own summary files."""
    results: Dict = {}
    manifest = out / "stage12" / "manifest.csv"
    if manifest.exists():
        with open(manifest, newline="", encoding="utf-8") as handle:
            labels = [row["label"] for row in csv.DictReader(handle)]
        results["stage1_2_regions"] = {label: labels.count(label) for label in sorted(set(labels))}
    stage3 = _read_json(out / "stage3" / "summary.json")
    if stage3:
        results["stage3"] = {"tools": stage3.get("tools"), "markush": stage3.get("markush")}
    stage45 = _read_json(out / "stage45" / "summary.json")
    if stage45:
        results["stage4_5"] = stage45
    evaluation = out / "stage45" / "evaluation.csv"
    if evaluation.exists():
        with open(evaluation, newline="", encoding="utf-8") as handle:
            results["evaluation"] = list(csv.DictReader(handle))
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pdf", nargs="+", help="one or more PDF files")
    source.add_argument("--pdf-dir", help="folder of PDFs")
    parser.add_argument("--out", required=True, help="output folder for this run")
    parser.add_argument("--answer-key", help="CSV with paperID, canonical_SMILES (enables scoring)")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="pipeline_config.yaml")
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES),
                        help="run only some stages, e.g. --stages evaluate to rescore saved outputs")
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    args = parser.parse_args(argv)

    cfg = load_config(Path(args.config))
    out = Path(args.out).resolve()
    (out / "logs").mkdir(parents=True, exist_ok=True)
    commands = stage_commands(args, cfg, out)

    record: Dict = {"inputs": args.pdf or args.pdf_dir, "answer_key": args.answer_key, "stages": {}}
    for name in [s for s in STAGES if s in args.stages]:
        if args.dry_run:
            print(" ".join(commands[name]))
            continue
        result = run_stage(name, commands[name], out / "logs" / f"{name}.log")
        missing = [p for p in EXPECTED[name] if not (out / p).exists()]
        result["missing_outputs"] = missing
        record["stages"][name] = result
        if result["returncode"] != 0 or missing:
            print(f"\nStage '{name}' failed (exit code {result['returncode']}, missing {missing}). "
                  f"See {result['log']}. Later stages need its files, so the run stops here.")
            record["results"] = collect_results(out)
            (out / "pipeline_run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
            return 1

    if args.dry_run:
        return 0
    record["results"] = collect_results(out)
    (out / "pipeline_run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"\nDone. Stage outputs in {out}; run record in {out / 'pipeline_run.json'}")
    micro = [r for r in record["results"].get("evaluation", []) if r.get("paper_id") == "__micro__"]
    if micro:
        m = micro[0]
        print(f"Against the answer key: TP {m['tp']}, FP {m['fp']}, FN {m['fn']}, "
              f"precision {float(m['precision']):.3f}, recall {float(m['recall']):.3f}, F1 {float(m['f1']):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
