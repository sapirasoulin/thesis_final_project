# XLM-R on the thesis rewrite-detection folds

This supplementary experiment trains the XLM-R architecture from [EXP-A v2](https://github.com/sapirasoulin/thesis_final_project/commit/992be217d5ff4bdb8ce7480734f9a7cfc18ad0d4) from base weights on the five outer folds used in thesis §6.1. The evaluation set contains 795 expert-labelled Greek sentences from *Against Apion*. The bilingual run adds English examples to training. The primary comparator uses the preserved Lemma-only predictions for the same Greek sentences and folds.

| Metric | Lemma-only | Bilingual XLM-R |
| --- | ---: | ---: |
| Mean-fold ROC-AUC | 0.902 | 0.838 |
| Mean-fold AP | 0.743 | 0.663 |
| Pooled ROC-AUC over 12 mixed chapters | 0.851 | 0.762 |
| Equal-chapter ROC-AUC | 0.912 | 0.906 |

The exploratory fixed-prediction chapter bootstrap interval for the equal-chapter difference (XLM-R minus Lemma-only) is [−0.073, 0.051] at 95%. See the [run summary](comparison_summary.json) for exact values, results by fold, and file checksums. This experiment concerns the rewrite classifier. NICO review prioritization uses the separately documented [CandidateRanker](../../model/).

## Run with the restricted inputs

Use the existing Windows Python 3.12 CUDA environment and offline XLM-R base model directory. The completed run recorded PyTorch 2.6.0+cu124. The other Python dependencies include transformers, numpy, pandas, scikit-learn and openpyxl. The supplied run log records no exact versions for those libraries.

The restricted directory or ZIP supplied to the runner must contain these files:

- `STAGE2_INTERNAL_LOCKED_RAW.csv`
- `V2_STAGE2_GROUPED_FOLD_ASSIGNMENTS.csv`
- `V2_STAGE2_GROUPED_PREDICTIONS.csv`

From this directory in PowerShell, set `$thesisInputs` to the actual directory or ZIP and `$englishInputs` to the actual path of the separate English training ZIP. Check the Greek folds and baseline first, then run the recorded bilingual configuration:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Run-Matched.ps1 -ThesisZip $thesisInputs -CheckOnly
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Run-Matched.ps1 -ThesisZip $thesisInputs -EnglishZip $englishInputs -BatchSize 8
```

This runner uses `%LOCALAPPDATA%\XLMR_Training\.venv-cuda` and `%LOCALAPPDATA%\XLMR_Training\xlmr-base-local`. It writes results under `%LOCALAPPDATA%\XLMR_Training\matched-bilingual-batch8`. Repeating the same command resumes from completed selections and folds. The Python entry point also accepts explicit model and output directories.

For each outer fold, the runner selects 1–5 epochs by average precision on an inner Greek group split and refits from XLM-R base weights on the full outer training partition. The run used batch size 8 and seed 20261024. It selected 1, 3, 1, 5 and 2 epochs across the folds. A separate Greek-only control is available through `-GreekOnly`. The reported run is bilingual.

## Run boundary and archival notes

The scripts preserve the reported run's training logic. Its log records a learning-rate-scheduler warning in the mixed-precision fits. The code advances the scheduler on each batch even when the gradient scaler skips an optimizer update. Any scheduler change would define a separate run.

The runner saves aggregate and sentence-level held-out scores. Fitted weights are not serialized. Keep input workbooks, annotation data, fold-level sentence records and `comparison_oof_private.csv` in restricted storage. This directory contains the executable source and aggregate results.
