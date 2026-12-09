# BracketR-XN-Pipeline

Extracts molecular structures from scientific PDFs as SMILES and scores them against a hand-checked answer key. Built for the XN project in AAI 6630 Applied Computer Vision (Northeastern University) by group BracketR.

| Module | Owner | Responsibility |
|---|---|---|
| [stage1_2_detection](stage1_2_detection/README.md) | Jirapa Bangvak | render PDF pages, find candidate regions, gate them into molecule / markush / not_molecule |
| [stage3_recognition](stage3_recognition/README.md) | Showrish Reddy Sampath | read each crop as SMILES with MolScribe (DECIMER optional), expand Markush scaffolds from R-group tables |
| [stage4_5_evaluation](stage4_5_evaluation/README.md) | Hinal Dharmeshbhai Sachpara | validate and clean SMILES with RDKit, combine tools, score against the answer key |
| `run_pipeline.py` | group | runs all three modules end to end with one command |
| `tools/manifest_from_crops.py` | group | turns a folder of ready-made crops into a stage 1-2 manifest (used for the second run) |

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

The modules never import each other. They exchange the files above, with the columns Jirapa drafted in our Assignment 1.4 plan, so each one can be tested alone and each runs in its own environment. This matters because stage 3 needs PyTorch, and the stages pin library versions that clash.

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

### Stages 3 to 5 on ready-made crops (the second run)

Because the stages only exchange files, stages 3 and 4-5 can read crops made by another detector. The second run in our group report used the 270 crops that Jirapa Bangvak made with DECIMER Segmentation from the six course papers in Phase 1. Those crops are not in the repository (they are cut from the licensed PDFs).

```bash
python tools/manifest_from_crops.py out/decimer_crops_run/stage12      # crops in stage12/crops/paper_<id>/
python run_pipeline.py --pdf-dir data/papers --out out/decimer_crops_run \
    --answer-key "data/ground_truth_SMILES_confirmed_1,2,4,6,16,19.csv" --stages recognize evaluate
```

On Colab, [`notebooks/run_decimer_crops_colab.ipynb`](notebooks/run_decimer_crops_colab.ipynb) does the same. It asks for `Dataset_2.zip` and `phase1_decimer_crops.zip` (the crops plus their manifest).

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

Both runs are scored on the unique structures of each paper against the answer key (220 unique structures).

**First run: the whole pipeline with our detector (52 crops)**

| Paper | Structures in answer key | Final predictions | Correct | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| 1 | 17 | 10 | 9 | 0.90 | 0.53 | 0.67 |
| 2 | 34 | 6 | 5 | 0.83 | 0.15 | 0.25 |
| 4 | 60 | 1 | 0 | 0.00 | 0.00 | 0.00 |
| 6 | 1 | 1 | 0 | 0.00 | 0.00 | 0.00 |
| 16 | 4 | 8 | 1 | 0.13 | 0.25 | 0.17 |
| 19 | 104 | 2 | 2 | 1.00 | 0.02 | 0.04 |
| All (summed counts) | 220 | 28 | 17 | 0.61 | 0.08 | 0.14 |

**Second run: stages 3 to 5 on Jirapa's 270 DECIMER Segmentation crops from Phase 1**

| Paper | Structures in answer key | Final predictions | Correct | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| 1 | 17 | 21 | 17 | 0.81 | 1.00 | 0.89 |
| 2 | 34 | 29 | 10 | 0.34 | 0.29 | 0.32 |
| 4 | 60 | 52 | 13 | 0.25 | 0.22 | 0.23 |
| 6 | 1 | 0 | 0 | 0.00 | 0.00 | 0.00 |
| 16 | 4 | 11 | 0 | 0.00 | 0.00 | 0.00 |
| 19 | 104 | 48 | 36 | 0.75 | 0.35 | 0.47 |
| All (summed counts) | 220 | 161 | 76 | 0.47 | 0.35 | 0.40 |

With our own detector the pipeline is precise but finds few molecules, because stage 1-2 keeps 52 crops for 220 molecules. Given Jirapa's DECIMER Segmentation crops, the same stages 3-5 find 76 structures, including all 17 in paper 1 and 18 compounds built from paper 19's R-group table. Jirapa's Phase 1 DECIMER run found 51 on the same crops (precision 0.24, recall 0.23, F1 0.23). The group report discusses both runs and compares them with our Phase 1 benchmarks.

## Known issues and next steps

- **Our detector limits recall.** 52 crops for 220 molecules. On Jirapa's 270 DECIMER Segmentation crops the same stages 3-5 find 76 structures instead of 17. Next step: use the DECIMER Segmentation option Jirapa built into stage 1-2 (`--backend decimer`). It has only been tested with a stand-in model, and the real model needs its own Python 3.10 and TensorFlow environment.
- **Scaffold-and-table regions are rejected as text.** With our detector, a scaffold drawing and its R-group table fall into one region that the gate rejects, so no compounds are built. When the drawing arrives alone, as in Jirapa's DECIMER crop of paper 19, page 6, stage 3 reads the table and builds 18 of the 19 compounds, all exact.
- **Unexpanded scaffolds are dropped.** The answer key lists 5 scaffolds itself, and MolScribe read 3 of them correctly, but stage 4-5 drops scaffolds that were not expanded. Keeping them would add up to 3 correct structures.
- **Valid but wrong readings.** Valid SMILES can still be the wrong molecule. The confidence cutoff (0.2) removes most junk, and every correct reading had a confidence above 0.84. A cutoff of 0.8 would remove a third of the second run's false positives without losing a correct answer, but confident misreadings of large molecules (paper 4) would remain.
- **Single recognizer in practice.** DECIMER is supported as a second opinion but was not part of the course run, so tool disagreement is not used yet.
- **Course PDFs are not in the repo** (copyright), and neither are crops made from them. Put the PDFs in `data/papers/` or upload them in the Colab notebook.
