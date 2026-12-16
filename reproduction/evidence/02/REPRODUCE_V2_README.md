# Reproduction instructions — New MSc thesis research V2 (22 October 2026)

**Scope:** This package contains a **new research pipeline**, not proof that the missing original historical Stage1 cross-fit code was recovered. All NICO results are retrospective because benchmark outcomes had been seen previously. Do not present historical and new results as one experiment.

## Minimum environment
Use Python 3.13+ or a compatible environment with numpy, pandas, scipy and scikit-learn (tested with the installed versions recorded in `V2_FINAL_REFIT_MANIFEST_BEFORE_LABELS.json`). `openpyxl` is optional for inspecting the original external workbook; the deterministic label-free canonical NICO CSV is already provided. Extract the ZIP preserving paths; run scripts from any working directory (scripts use their own parent directory).

## Reproduction sequence
1. The V1 input folder includes `NEW_STAGE1_05A_SCORES.csv` — already recomputed with fresh grouped 3-fold training under the V1 protocol. To recreate these, execute `python input/THESIS_NEW_RESEARCH_V1_20261021/new_stage1_crossfit.py <stage1_input_zip> input/THESIS_NEW_RESEARCH_V1_20261021`. The original Stage1 input ZIP was supplied during the research and is represented here as extracted files under `input/THESIS_STAGE1_CANONICAL_INPUTS_20261020_180304`.
2. Run `python run_nested_v2.py 0`, then `python run_nested_v2.py 1`, ... through `python run_nested_v2.py 4`. Each outer fold writes its own independent outputs (`*_FOLD_N.csv`), including new group cross-fitting membership and inner prediction tables. Training uses no external NICO labels or scores.
3. Run `python finish_statistics.py`. This builds aggregate CSVs, grouped paired bootstrap, within-structural-group permutation tests and the **final model selection lock** `V2_FINAL_CANDIDATE_LOCK_BEFORE_NEW_EXTERNAL.json` based only on inner CV.
4. Run `python refit_and_external.py`. A new 3-fold cross-fitted Stage1 feature for all 1,874 development rows is generated; Stage3 is trained from scratch; external predictions are written without labels **before** the retrospective label file is loaded for evaluation. The canonical label-free NICO CSV sits in `input/`.
5. Run `python new_stage2_evaluation.py` to repeat the independent 5-fold grouped Greek Rewrite experiments.
6. Run `python against_apion_same_source.py`, then `python apion_statistics.py` for single-source checks.
7. Run `python quality_gate.py` to confirm assignment coverage and provenance checks.

Other data are reference artifacts saved in the `input/` tree. Key reproducibility evidence: `V2_FINAL_CANDIDATE_LOCK_BEFORE_NEW_EXTERNAL.json`, `V2_FINAL_REFIT_MANIFEST_BEFORE_LABELS.json`, `V2_QUALITY_GATE.json`, `V2_SPLIT_ASSIGNMENTS.csv`, `V2_FULL_DEVELOPMENT_CROSSFIT_ASSIGNMENTS.csv`, `V2_NICO_PREDICTIONS_BEFORE_LABELS.csv`, and `V2_APION_SAME_SOURCE_OOF.csv`.

## Important cautions
- `V2_OUTER_METRICS.csv` measures nested-selected Stage3 on development outer folds; `V2_NICO_RETROSPECTIVE_METRICS.json` contains the separate final-development refit and external ranking. They are **different experiments**.
- The training corpus has severe source–label confounding: Josephus Life entirely negative, Nicolaus Life entirely positive. Use the within-Apion results to contextualize, but never claim they prove language causality.
- Unmatched NICO items are not proven negatives.
- Report bootstrap CIs and the group-mean control, even when they weaken model superiority claims.
- Reproducing floating-point logits to the last bit can depend on installed library versions; compare fold assignments, metric values and saved hashes rather than merely trusting a manifest status string.

**Note:** Individual `run_nested_v2.py N` executions also emit temporary aggregate-looking working filenames; these contain only that single processed outer fold. **Ignore these working artifacts.** The canonical five-fold aggregates are the `V2_*` files made by `finish_statistics.py` and the `*_FOLD_N` files. They are the files actually packaged here.
