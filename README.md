# BracketR-XN-Pipeline

Extract molecular structures from scientific PDFs, recognize SMILES, and evaluate
against known structures.

Built by team BracketR (Jirapa Bangvak, Showrish Reddy Sampath and Hinal Sachpara)
for the XN project in AAI 6630 Applied Computer Vision at Northeastern University,
Fall 2026. No model is trained or fine-tuned anywhere in the pipeline: stages 1–2
use image processing and a rule-based molecule gate, stage 3 runs the pretrained
MolScribe and DECIMER models as they are, and stages 4–5 use RDKit.

| Module | Owner | Responsibility |
|---|---|---|
| [stage1_2_detection](stage1_2_detection/README.md) | Jirapa | PDF rendering, segmentation, molecule filtering |
| [stage3_recognition](stage3_recognition/README.md) | Showrish | MolScribe/DECIMER recognition and Markush enumeration |
| [stage4_5_evaluation](stage4_5_evaluation/README.md) | Hinal | SMILES validation, combining predictions, evaluation |

Data flow: PDF → crops + manifest → recognition/Markush CSVs → validated and
combined predictions → paper-level precision, recall, and F1.

```mermaid
flowchart TD
    pdf(["Paper PDF"])
    s12["Stages 1–2 · Jirapa<br/>detection and<br/>molecule gate"]
    s3a["Stage 3a · Showrish<br/>MolScribe, DECIMER"]
    s3b["Stage 3b · Showrish<br/>Markush branch"]
    s4["Stage 4 · Hinal<br/>validate and combine"]
    s5["Stage 5 · Hinal<br/>precision, recall, F1"]
    key(["Course answer key"])

    pdf --> s12
    s12 -->|"molecule crops"| s3a
    s12 -->|"markush crops"| s3b
    s3a -->|"scaffolds"| s3b
    s3a -->|"predictions_*.csv"| s4
    s3b -->|"markush_compounds.csv"| s4
    s4 -->|"combined_predictions.csv"| s5
    key -.-> s5

    classDef jirapa fill:#fbe3bd,stroke:#c9861e,color:#1a1a1a
    classDef showrish fill:#d4e3f3,stroke:#1f4e79,color:#1a1a1a
    classDef hinal fill:#d8eed7,stroke:#3a7d44,color:#1a1a1a
    classDef io fill:#ececec,stroke:#7f7f7f,color:#1a1a1a
    class s12 jirapa
    class s3a,s3b showrish
    class s4,s5 hinal
    class pdf,key io
```

Each module README documents its environment, CLI, schemas, and testing evidence.
See the stage 4–5 README to run evaluation on the saved stage 3 outputs without
rerunning recognition models.

## Results on the six course papers

The full chain on the six course papers (IDs 1, 2, 4, 6, 16 and 19): stages 1–2 at
default settings, stage 3 with MolScribe, and stages 4–5 at the default 0.2
confidence cutoff. A structure counts once per paper, and only if its canonical
SMILES matches the course answer key.

**Where structures are lost**

| Step | Output |
|---|---:|
| Stage 1: candidate regions found on 104 pages | 513 |
| Stage 2: crops that passed the molecule gate | 52 |
| Stage 3: MolScribe readings (48 valid SMILES) | 52 |
| Stage 4: unique structures kept after validation | 28 |
| Stage 5: structures matching the answer key | 17 of 220 |

Stage 4 received 66 rows (52 readings plus 14 Markush rows) and kept 29. It dropped
4 invalid SMILES, 7 readings below the confidence cutoff, 14 unresolved Markush rows
and 12 unresolved scaffolds.

**Scores by paper**

| Paper | Crops | Predicted | Answer key | Matched | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 12 | 10 | 17 | 9 | 90.0% | 52.9% | 66.7% |
| 2 | 12 | 6 | 34 | 5 | 83.3% | 14.7% | 25.0% |
| 4 | 10 | 1 | 60 | 0 | 0.0% | 0.0% | 0.0% |
| 6 | 2 | 1 | 1 | 0 | 0.0% | 0.0% | 0.0% |
| 16 | 9 | 8 | 4 | 1 | 12.5% | 25.0% | 16.7% |
| 19 | 7 | 2 | 104 | 2 | 100.0% | 1.9% | 3.8% |
| **All six** | **52** | **28** | **220** | **17** | **60.7%** | **7.7%** | **13.7%** |

"Predicted" counts unique structures after validation. The totals row sums the counts
across papers before computing the rates, the same way as `evaluation.csv`.

How to read it:

- When the pipeline names a structure, it is usually right (60.7% precision), but it
  finds very few of them (7.7% recall).
- Paper 1 shows the chain working as designed: 9 of its 10 predicted structures are
  correct.
- Papers 4 and 19 hold 164 of the 220 answer-key structures but gave only 17 crops
  between them. They account for 162 of the 203 missed structures.

Saved outputs: `stage4_5_evaluation/examples/course_validation_output/` (scores) and
`stage3_recognition/examples/course_run_output/` (stage 3 readings).

## Run the whole pipeline

Each stage has its own environment, so the stages run one after another from the
repository root. The six course PDFs and the answer key come from the course's
`Dataset_2.zip` and are not included here.

```bash
git clone https://github.com/Showrish/BracketR-XN-Pipeline.git
cd BracketR-XN-Pipeline
sudo apt-get install -y poppler-utils        # macOS: brew install poppler

# Course PDFs and answer key, unzipped to data/Dataset/
unzip -q Dataset_2.zip -x "__MACOSX/*" -d data
PAPERS=data/Dataset
KEY="data/Dataset/ground_truth_SMILES_confirmed_1,2,4,6,16,19.csv"

# Stages 1–2: find drawings and keep the molecules (Python 3.10+)
pip install -r stage1_2_detection/requirements.txt
python -m stage1_2_detection.cli --pdf-dir "$PAPERS" --out out/stage12 --overlay

# Stage 3: read each crop as SMILES and run the Markush branch (a GPU helps)
conda env create -f stage3_recognition/envs/stage3_molscribe.yml
conda run -n xn-stage3-molscribe python -m stage3_recognition.cli \
    --manifest out/stage12/manifest.csv --out out/stage3 --pdf-dir "$PAPERS"

# Stages 4–5: validate, combine and score against the answer key
python3 -m venv .venv-evaluation
source .venv-evaluation/bin/activate
pip install -r stage4_5_evaluation/requirements.txt
python -m stage4_5_evaluation.cli --stage3 out/stage3 --answer-key "$KEY" --out out/stage45
```

Per-paper scores land in `out/stage45/evaluation.csv`. To reproduce the results above
without running any model, score the saved stage 3 outputs instead (same `KEY`, in the
stage 4–5 environment):

```bash
python -m stage4_5_evaluation.cli --stage3 stage3_recognition/examples/course_run_output \
    --answer-key "$KEY" --out out/stage45
```

Google Colab: `stage3_recognition/notebooks/run_stage3_colab.ipynb` (T4 GPU runtime)
clones this repo, builds the stage 3 environment and can run stages 1–3 on the course
papers.

## Tests

```bash
python -m pytest stage1_2_detection/tests -q                                    # 43 tests: 42 pass, 1 expected failure
conda run -n xn-stage3-molscribe python -m pytest stage3_recognition/tests -q   # 30 tests, stand-in recognizer, no GPU
python -m pytest stage4_5_evaluation/tests -q                                   # 8 tests
```

The expected failure is a known false positive: a honeycomb of hexagons passes the
molecule gate, because the gate checks geometry, not chemistry.

## What limits the numbers

- **Detection sets the ceiling.** Only 52 crops reached recognition for 220
  structures, which matches the course paper's finding that segmentation, not
  recognition, is the main bottleneck (Gulluoglu et al., 2026). Stage 1–2 keeps
  every rejected region for audit, and the 106 regions rejected as coloured figures,
  the second most common reason, are the first place to look for missed structures.
- **The Markush branch built no compounds on these papers.** No crop was labelled
  `markush`, because most figures have no text layer and the OCR fallback
  (`use_ocr_fallback`) is off by default. Paper 19's R-group tables were found in the
  text layer, but no scaffold crop came from those pages. The 14 readings that came
  back as scaffolds were flagged instead of guessed.
- **Unexpanded scaffolds are not scored.** Stage 4 drops scaffolds that stage 3b
  could not expand (12 rows here), although the answer key lists some scaffolds
  itself, so even correct scaffold readings, such as paper 19's B9, go uncounted.
- **The confidence cutoff is not tuned.** At 0.85 instead of 0.2, precision rises to
  89.5% with the same 17 matches. That comparison uses the answer key itself, so it
  stays exploratory until there is a separate validation split, and 0.2 remains the
  default.
- **DECIMER was not run for these results.** It is wired in as a second opinion, but
  the course run used MolScribe only, and stage 4's DECIMER fallback is tested on
  controlled inputs only.
- **These are compound-set scores per paper,** not box-level or image-level scores,
  and a valid SMILES can still describe the wrong molecule.

Each module README lists its own limitations in more detail.
