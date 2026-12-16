# Final NICO CandidateRanker

- [Refit and retrospective evaluation entry point](../reproduction/evidence/02/refit_and_external.py)
- The restricted package contains the original pre-evaluation lock and refit manifest.
- [Run order and required inputs](../reproduction/evidence/02/REPRODUCE_V2_README.md)

Stage 1 fits lexical affinity on the development corpus and generates out-of-fold training scores using three grouped folds (seed 20261021). The final stage is `LR_C3`, class-weighted logistic regression with 32 affinity, group aggregation and streak features. The refit scores 4,072 NICO sentences before joining the retrospective flags. It recovered 187 of 359 documented matches at K=1,000. GroupMean is a distinct control with 208 matches at that budget. The archived historical candidate ranker recovered 185.

The archived run saved the selection lock, manifest and predictions. The refit script reconstructs the fitted estimators from the locked inputs; it does not write a serialized checkpoint. The Against Apion Lemma-only classifier and the XLM-R notebooks are separate from the NICO pipeline.

A rerun with Python 3.12.16 and scikit-learn 1.8.0 reproduced 187 matches for CandidateRanker and 208 for GroupMean at K=1,000. The CandidateRanker top 1,000 shared 999 sentences with the archived run. The prediction file was not byte-identical to the archived run made with Python 3.13.5.
