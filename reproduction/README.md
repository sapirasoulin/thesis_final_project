# Sentence-Level Rewrite Detection in Ancient Greek

Research scripts and reproducibility checks accompanying the MSc thesis by Sapir Asoulin. The thesis studies supervised rewrite detection in Against Apion and retrospective review prioritization in NICO.

## Repository map

| Path | Contents |
| --- | --- |
| `evidence/02/` | Primary grouped training and evaluation, Greek rewrite experiment, source-restricted check, model selection, external refit and statistical analysis |
| `evidence/02/input/THESIS_NEW_RESEARCH_V1_20261021/` | Historical prerequisite scripts for cross-fitting, contextual features and the archived ranker diagnostic |
| `evidence/03/` | Additional grouped repetitions, source compositions, contextual ablations, NICO ranking and feature-family scoring diagnostics |
| `evidence/NICO_ANCIENT_GREEK_SEMANTIC_EXPERIMENT_20261029/` | Greek semantic retrieval runner and original run instructions |
| `pilot/`, `pilot_uh/` | Lexical reference-text pilots |
| `checks/` | Independent recalculation of saved-score metrics, chapter and length checks, and the BookMean order |
| [xlmr_matched/](xlmr_matched/) | Supplementary XLM-R comparison on the §6.1 folds, original training runner and aggregate results |

## Inputs and running

The inputs for the saved-score checks and model runs are in the separately distributed `Sapir_Asoulin_Restricted_Reproduction_Final.zip` examination package. Keep local input copies outside version control. Work in an extraction copy when running training scripts, which write outputs beside their inputs. Extract the two primary archives under `evidence/02` and `evidence/03` and the semantic experiment and results in separate directories under `evidence`. Normalize backslash separators in the semantic results ZIP when extracting on Unix. Follow the package README and `evidence/02/REPRODUCE_V2_README.md` for run order and required input files.

For the three audit scripts, use the Python, pandas, SciPy and scikit-learn versions in `manifests/round2_audit_environment.txt`. From the directory containing the populated `evidence/` tree, run:

```sh
python checks/replay_nico_and_cv.py
python checks/recompute_chapter_and_nico.py
python checks/verify_group_and_book_order.py
```

The source-composition, NICO audit and historical feature-family scripts accept `THESIS_V2_DIR` and `THESIS_RESULTS_DIR` for the unpacked primary archive and output directory. Create the output directory before running them. For lexical pilots, place the checked reference snapshots from the examination package in the relative locations specified in the pilot report. The semantic model and run-specific environments are documented in the manifests and original experiment guide.

## Scope

The saved-score checks reproduce reported evaluation summaries and do not train models. The primary refitted models, historical ranking evidence, and semantic retrieval are separate protocols. Not all historical assets were available, including the complete executable 32-configuration feature-family study and the raw generated-English API responses. See the examination package for provenance and data-access details.
