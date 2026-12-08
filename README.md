# BracketR-XN-Pipeline

Extracts molecular structures from scientific PDFs as SMILES and scores them against a hand-checked answer key. Built for the XN project in AAI 6630 Applied Computer Vision (Northeastern University) by group BracketR.

| Module | Owner | Responsibility |
|---|---|---|
| [stage1_2_detection](stage1_2_detection/README.md) | Jirapa Bangvak | render PDF pages, find candidate regions, gate them into molecule / markush / not_molecule |
| [stage3_recognition](stage3_recognition/README.md) | Showrish Reddy Sampath | read each crop as SMILES with MolScribe (DECIMER optional), expand Markush scaffolds from R-group tables |
| [stage4_5_evaluation](stage4_5_evaluation/README.md) | Hinal Dharmeshbhai Sachpara | validate and clean SMILES with RDKit, combine tools, score against the answer key |
| `run_pipeline.py` | group | runs all three modules end to end with one command |

## How the pipeline works

```
paper.pdf
  └─ stage 1-2  render pages at 300 dpi, detect regions, gate each region
        └─ stage12/manifest.csv + crops/paper_<id>/pNNN_cNN.png
             └─ stage 3  MolScribe reads every molecule crop and Markush scaffolds are expanded from R-group tables
                   └─ stage3/predictions_molscribe.csv + markush_compounds.csv
                        └─ stage 4-5  RDKit validation, largest fragment, label cleanup, confidence filter, combine, score
                              └─ stage45/combined_predictions.csv (final SMILES) + evaluation.csv (precision, recall, F1)
```

The modules never import each other. They exchange the files above, with the columns agreed in our Assignment 1.4 plan, so each one can be tested alone and each runs in its own environment. This matters because stage 3 needs PyTorch, and the stages pin library versions that clash.

| Hand-off | File | Key columns |
|---|---|---|
| 1-2 → 3 | `stage12/manifest.csv` | `paper_id, crop_id, crop_path, source_pdf, page, x, y, width, height, dpi, label, gate_score` |
| 3 → 4-5 | `stage3/predictions_<tool>.csv` | `paper_id, page, crop_id, tool, predicted_smiles, confidence, runtime_sec, error` |
| 3 → 4-5 | `stage3/markush_compounds.csv` | `paper_id, page, crop_id, compound_label, smiles, method` |
| output | `stage45/combined_predictions.csv`, `evaluation.csv` | final SMILES per crop, and per-paper TP, FP, FN, precision, recall, F1 |

Every row keeps `paper_id, page, crop_id`, so each final SMILES can be traced back to its box on the page.

## Run it end to end

### On Google Colab (recommended)

Open [`notebooks/run_full_pipeline_colab.ipynb`](notebooks/run_full_pipeline_colab.ipynb) in Colab (File > Open notebook > GitHub), choose a T4 GPU, and click **Runtime > Run all**. It asks for the course papers (`Dataset_2.zip`), installs everything, runs the whole pipeline with one command, shows the results, and downloads them. A full run on the six papers takes about 20 minutes, more than half of it setup.

On Colab, stage 3 runs in its own Python 3.10 virtual environment made with `uv`, because MolScribe needs older library versions than Colab's Python. The notebook writes a small config file that points `run_pipeline.py` at that environment, so nothing in the code changes between Colab and a local machine.

### On your own machine

Three environments, one per module (each module's README has details):

```bash
# stages 1-2 and 4-5: plain Python 3.10+ with pip
pip install -r stage1_2_detection/requirements.txt -r stage4_5_evaluation/requirements.txt
# stage 3: conda environment with PyTorch and MolScribe (a GPU is recommended)
conda env create -f stage3_recognition/envs/stage3_molscribe.yml
# system package used by stages 1-2 and 3
sudo apt-get install -y poppler-utils          # macOS: brew install poppler
```

Then, from the repository root:

```bash
python run_pipeline.py --pdf-dir data/papers --out out/run \
    --answer-key "data/ground_truth_SMILES_confirmed_1,2,4,6,16,19.csv"
```

- `--pdf a.pdf b.pdf` runs chosen PDFs instead of a folder.
- Without `--answer-key`, stages 4-5 still validate and combine the SMILES but do not score them.
- `--stages evaluate` reruns only scoring on saved outputs, and `--dry-run` prints the three commands.
- Which interpreter runs each stage is set in `pipeline_config.yaml`, along with stage options such as the confidence cutoff.

Each stage can also be run on its own with the command in its README.

### What a run writes

```
out/run/
├── stage12/     manifest.csv, crops/, rejected/, overlays/ (pages with boxes drawn), summary.json
├── stage3/      predictions_molscribe.csv, markush_compounds.csv, markush_scaffolds.csv, prepared/, summary.json
├── stage45/     validated_predictions.csv, combined_predictions.csv, evaluation.csv, summary.json
├── logs/        one log per stage
└── pipeline_run.json   commands, run times, counts per stage and the headline scores
```

## Results on the six course papers

From the end-to-end run on all six course papers (220 unique answer-key structures), scored with unique structures per paper:

| Paper | Structures in answer key | Final predictions | Correct | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| 1 | 17 | 10 | 9 | 0.90 | 0.53 | 0.67 |
| 2 | 34 | 6 | 5 | 0.83 | 0.15 | 0.25 |
| 4 | 60 | 1 | 0 | 0.00 | 0.00 | 0.00 |
| 6 | 1 | 1 | 0 | 0.00 | 0.00 | 0.00 |
| 16 | 4 | 8 | 1 | 0.13 | 0.25 | 0.17 |
| 19 | 104 | 2 | 2 | 1.00 | 0.02 | 0.04 |
| All (summed counts) | 220 | 28 | 17 | 0.61 | 0.08 | 0.14 |

When the pipeline gives an answer it is usually right, but it finds few of the molecules. Most structures never reach recognition: stage 1-2 keeps 52 crops for 220 molecules. The group report discusses these results and compares them with our Phase 1 benchmarks.

## Known issues and next steps

- **Detection limits recall.** 52 crops for 220 molecules. Most papers draw many molecules per figure, and the conservative gate rejects some of them. Loosening the gate or trying DECIMER Segmentation as the detector (an option in stage 1-2) is the biggest lever.
- **R-group tables rarely reach the Markush branch.** Stage 3 reads paper 19's tables correctly (35 rows across pages 4–6), but no scaffold crop came from those pages, so no compounds were built from them on the course papers. It works end to end on the synthetic test case (4 of 4 compounds).
- **Unexpanded scaffolds are dropped.** The answer key lists 5 scaffolds itself, and MolScribe read 3 of them correctly, but stage 4-5 drops scaffolds that were not expanded. Keeping them would add up to 3 correct structures.
- **Valid but wrong readings.** Valid SMILES can still be the wrong molecule. The confidence cutoff (0.2) removes most junk, and stage 3's confidence for its correct readings in paper 1 was about 0.90.
- **Single recognizer in practice.** DECIMER is supported as a second opinion but was not part of the course run, so tool disagreement is not used yet.
- **Course PDFs are not in the repo** (copyright). Put them in `data/papers/` or upload them in the Colab notebook.
