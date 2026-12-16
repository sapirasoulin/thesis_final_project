# Sentence-Level Rewrite Detection in Ancient Greek

MSc thesis by Sapir Asoulin.

| Path | Contents |
| --- | --- |
| [model/](model/) | Final NICO CandidateRanker specification, refit entry point and result provenance |
| [experiments/](experiments/) | Experiment index, grouped rewrite evaluation, ranking controls and supplementary analyses |
| [reproduction/](reproduction/) | Research scripts and run instructions |

The original notebooks in the repository root are retained for the XLM-R experiments. The April 2026 EXP-A update on `final_model` changes the Greek labels treatment and sets five epochs. The thesis's final NICO CandidateRanker is the separately locked, two-stage lexical-affinity and logistic-ranking pipeline documented under `model/`. The current Against Apion rewrite-classification evaluation is a separate experiment.

Training text, annotations, sentence-level predictions and fitted parameters are distributed only as authorized for examination. See the [reproduction instructions](reproduction/README.md) for the inputs required to rerun the code.
