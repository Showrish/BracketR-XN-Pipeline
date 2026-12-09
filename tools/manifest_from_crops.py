"""Turn a folder of ready-made crops into a manifest in Jirapa's stage 1-2 format, so stages 3 and 4-5 can read them.

Used for the second run in the 3.1 report: the 270 crops that Jirapa Bangvak made with DECIMER
Segmentation from the six course papers in Phase 1 (her run_decimer.py). The crops must follow the stage 1-2
layout, which run_decimer.py also used:

    <stage12>/crops/paper_<id>/p<page:03d>_c<index:02d>.png

    python tools/manifest_from_crops.py out/decimer_crops_run/stage12
    python run_pipeline.py --pdf-dir data/papers --out out/decimer_crops_run \
        --answer-key "data/ground_truth_SMILES_confirmed_1,2,4,6,16,19.csv" --stages recognize evaluate

Every crop is labelled molecule. Boxes are left empty because the crops carry no page position.
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

COLUMNS = ["paper_id", "crop_id", "crop_path", "source_pdf", "page", "x", "y", "width", "height",
           "dpi", "label", "gate_score", "reason", "markush_evidence", "detector"]
CROP_NAME = re.compile(r"p(\d{3})_c(\d{2})")


def build_manifest(stage12: Path, dpi: int = 300, detector: str = "decimer",
                   reason: str = "phase1_decimer_segmentation") -> int:
    crops = [p for p in stage12.glob("crops/paper_*/*.png") if CROP_NAME.fullmatch(p.stem)]
    crops.sort(key=lambda p: (int(p.parent.name.split("_", 1)[1]), p.stem))
    rows = []
    for png in crops:
        paper = png.parent.name.split("_", 1)[1]
        page = int(CROP_NAME.fullmatch(png.stem).group(1))
        rows.append({"paper_id": paper, "crop_id": png.stem, "crop_path": png.relative_to(stage12).as_posix(),
                     "source_pdf": f"{paper}.pdf", "page": page, "x": "", "y": "", "width": "", "height": "",
                     "dpi": dpi, "label": "molecule", "gate_score": "", "reason": reason,
                     "markush_evidence": "", "detector": detector})
    with open(stage12 / "manifest.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage12", help="folder that contains crops/paper_<id>/ (the manifest is written here)")
    parser.add_argument("--dpi", type=int, default=300, help="resolution the pages were rendered at (Phase 1: 300)")
    parser.add_argument("--detector", default="decimer", help="value for the detector column")
    args = parser.parse_args(argv)
    count = build_manifest(Path(args.stage12), args.dpi, args.detector)
    print(f"Wrote {count} rows to {Path(args.stage12) / 'manifest.csv'}")
    return 0 if count else 1


if __name__ == "__main__":
    raise SystemExit(main())
