# One Image Model for Cross-Cultural Emotion in 28 Languages

Systems and paper for [ArtEmotion-28](https://github.com/artemotion-28/artemotion-28) (SemEval-2027 Task 12) by Samuel Oyeneye, AIMS South Africa.

**[Read the paper](paper/main.pdf)** · [Slides](docs/slides.pdf)

One linear image model on frozen vision features, with weights that differ by language, is used in all three subtasks:

- **ST1** (emotion of a caption): its evidence is added to three text classifiers (XLM-R, AfroXLMR, TF-IDF).
- **ST2** (sentiment divergence): its predictions are corrected with other languages' responses by kriging.
- **ST3** (image only): it is the whole system.

## Development results

Scored with the official scorers on the 86 development paintings.

| Subtask | Metric | Official baseline | This system |
|---|---|---:|---:|
| ST1 text-only | macro-F1 ↑ | 0.549 | **0.593** |
| ST1 multimodal | macro-F1 ↑ | 0.535 | **0.599** |
| ST2 | log loss (bits) ↓ | 0.795 | **0.693** |
| ST3 | cultural contrast ↑ | 0.449 | **0.478** |

The ST1 gain from adding the painting (+0.006) and the ST3 improvement are not statistically significant. The paper gives confidence intervals. The official test phase is in January 2027.

## Contents

| Folder | What is in it |
|---|---|
| [`notebooks/`](notebooks) | The four Colab notebooks, with their outputs |
| [`results/`](results) | Scores, per-language tables, fusion weights and figures from the final run |
| [`submissions/`](submissions) | Development-phase Codabench ZIPs, and a script that makes one for every run |
| [`paper/`](paper) | LaTeX source and PDF |
| [`docs/`](docs) | Slides and a report on the earlier ST1 experiments |

| Notebook | Purpose |
|---|---|
| [01](notebooks/01_st1_official_baseline.ipynb) | Reproduces the official ST1 baseline and trains the XLM-R checkpoint |
| [02](notebooks/02_st1_frozen_features.ipynb) | Fast ST1 baseline: small classifiers on frozen features, 20% of the training data |
| [03](notebooks/03_st1_lora_ablations.ipynb) | Continues an earlier LoRA run: longer training, fusion ablations and ViT LoRA |
| [04](notebooks/04_final_system_all_subtasks.ipynb) | **Final systems for ST1, ST2 and ST3**, significance tests and figures |

## Reproducing the results

1. Run notebook 01 in Colab. Full fine-tuning takes several hours on a GPU.
2. Run notebook 04 on a T4. It downloads the task data and expects the XLM-R checkpoints from step 1 on your Google Drive. Check the paths in its first cells.

Notebooks 02 and 03 are only needed for the earlier experiments in Appendix C of the paper. Notebook 03 starts from a LoRA checkpoint whose training notebook is not included here; the [report](docs/st1_lora_experiments_report.md) describes that run. Model checkpoints are too large for this repository and are not included.

## Data and licences

The annotations, paintings and official baseline code come from the [task repository](https://github.com/artemotion-28/artemotion-28) and are not copied here in full. Annotations, including the example captions in `results/`, are CC BY 4.0 by the ArtEmotion-28 organisers and build on [ArtELingo-28](https://aclanthology.org/2024.emnlp-main.1165/). Paintings belong to their rights holders. Two notebook outputs that displayed paintings were removed from this copy.
