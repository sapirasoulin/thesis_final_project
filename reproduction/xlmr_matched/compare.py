"""Matched Against Apion comparison using the archived Section 6.1 outer folds."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

KEY = "internal_row_id"
META = ["target", "structural_group", "cv_group"]
RAW = "STAGE2_INTERNAL_LOCKED_RAW.csv"
FOLDS = "V2_STAGE2_GROUPED_FOLD_ASSIGNMENTS.csv"
PRED = "V2_STAGE2_GROUPED_PREDICTIONS.csv"
SEED = 20261024


def find_inputs(path):
    wanted = {RAW, FOLDS, PRED}
    found = {}
    def remember(name, data):
        if name in found and found[name] != data:
            raise ValueError(f"Multiple versions of {name}. Supply only the final files.")
        found[name] = data
    def scan(z, depth):
        for member in z.namelist():
            name = member.replace("\\", "/").rsplit("/", 1)[-1]
            if name in wanted:
                remember(name, z.read(member))
            elif depth and name.lower().endswith(".zip"):
                with ZipFile(io.BytesIO(z.read(member))) as nested:
                    scan(nested, depth - 1)
    if path.is_dir():
        for name in wanted:
            for candidate in path.rglob(name):
                remember(name, candidate.read_bytes())
    else:
        with ZipFile(path) as archive:
            scan(archive, 2)
    missing = wanted - found.keys()
    if missing:
        raise ValueError(f"Missing archived inputs: {', '.join(sorted(missing))}")
    return found


def load_locked(path):
    files = find_inputs(path)
    raw, folds, pred = [pd.read_csv(io.BytesIO(files[n]), dtype={KEY: str}) for n in (RAW, FOLDS, PRED)]
    lemma = pred.loc[pred.representation.eq("LEMMA")].rename(columns={"fold": "outer_fold"})
    match = [KEY, "outer_fold", *META]
    joined = raw.merge(folds[[*match, "reviewed_category"]], on=[KEY, "reviewed_category", *META],
                       validate="one_to_one")
    joined = joined.merge(lemma[[*match, "score"]], on=match, validate="one_to_one")
    if len(raw) != 795 or len(folds) != 795 or len(lemma) != 795 or len(joined) != 795:
        raise ValueError("The locked files must align one-to-one over all 795 sentences.")
    if sorted(joined.outer_fold.unique()) != list(range(5)) or joined.target.sum() != 141:
        raise ValueError("Unexpected fold design or label counts.")
    if not joined.target.eq(joined.reviewed_category.eq(3).astype(int)).all():
        raise ValueError("Unexpected target mapping.")
    for col in ("cv_group", "structural_group", "text_sha256"):
        if joined[col].isna().any() or joined.groupby(col).outer_fold.nunique().max() != 1:
            raise ValueError(f"Outer-fold overlap or missing identifier: {col}")
    stats = summarize(joined.rename(columns={"score": "lemma"}), "lemma")
    if not all(abs(stats[k] - v) < 0.0005 for k, v in {
        "mean_fold_auc": 0.902, "mean_fold_ap": 0.743,
        "mixed_pooled_auc": 0.851, "equal_chapter_auc": 0.912
    }.items()):
        raise ValueError(f"Saved Lemma-only scores do not reproduce Section 6.1: {stats}")
    hashes = {n: hashlib.sha256(b).hexdigest() for n, b in files.items()}
    return joined.rename(columns={"Text": "text", "target": "y", "score": "lemma"}).assign(lang="gr"), hashes, stats


def summarize(df, score):
    label = "y" if "y" in df else "target"
    groups = list(df.groupby("outer_fold"))
    chapter = [g for _, g in df.groupby("structural_group") if g[label].nunique() == 2]
    if len(groups) != 5 or len(chapter) != 12:
        raise ValueError(f"Expected five folds and 12 mixed chapters, got {len(groups)}, {len(chapter)}")
    return {
        "mean_fold_auc": float(np.mean([roc_auc_score(g[label], g[score]) for _, g in groups])),
        "mean_fold_ap": float(np.mean([average_precision_score(g[label], g[score]) for _, g in groups])),
        "mixed_pooled_auc": float(roc_auc_score(pd.concat(chapter)[label], pd.concat(chapter)[score])),
        "equal_chapter_auc": float(np.mean([roc_auc_score(g[label], g[score]) for g in chapter])),
    }


def inner_split(outer_train, fold):
    outer_train = outer_train.sort_values(KEY).reset_index(drop=True)
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED + fold)
    for a, b in cv.split(outer_train, outer_train.y, outer_train.cv_group):
        train, val = outer_train.iloc[a], outer_train.iloc[b]
        if train.y.nunique() == val.y.nunique() == 2:
            if set(train.text_sha256) & set(val.text_sha256):
                raise ValueError("Text overlap in inner split.")
            return train, val
    raise ValueError("No valid inner training/validation split.")


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def run(args, data, hashes, baseline):
    import torch
    from sklearn.preprocessing import StandardScaler
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    from architecture import XLMR_StyleChar_Adv, build_style_matrix, build_char_matrix, MultiBranchDS, LANG2ID
    from english import load_english

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this runner.")
    if not all((args.model / n).is_file() for n in ("model.safetensors", "tokenizer.json", "config.json")):
        raise ValueError("Supply the verified offline XLM-R base model directory.")
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    english = load_english(args.english_zip) if args.english_zip else None
    with (args.model / "model.safetensors").open("rb") as handle:
        model_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    signature = {"inputs": hashes, "model_sha256": model_hash, "mode": "bilingual" if english is not None else "greek_only",
                 "torch": str(torch.__version__), "seed": SEED, "batch_size": args.batch_size, "max_epochs": 5}
    if args.english_zip:
        signature["english_zip_sha256"] = hashlib.sha256(args.english_zip.read_bytes()).hexdigest()
    print(json.dumps(signature), flush=True)

    def collate(batch):
        tok = tokenizer([b["text"] for b in batch], padding=True, truncation=True,
                        max_length=256, return_tensors="pt")
        return (tok.to(device),
                torch.as_tensor(np.stack([b["style"] for b in batch]), device=device),
                torch.as_tensor(np.stack([b["char"] for b in batch]).astype(np.float32), device=device),
                torch.tensor([b["y"] for b in batch], device=device),
                torch.tensor([b["lang_id"] for b in batch], device=device))

    def fit(train_gr, evaluation, epochs, seed, select=False):
        torch.manual_seed(seed)
        train = pd.concat([english, train_gr], ignore_index=True) if english is not None else train_gr
        style = StandardScaler()
        train_style = style.fit_transform(build_style_matrix(train)).astype(np.float32)
        eval_style = style.transform(build_style_matrix(evaluation)).astype(np.float32)
        weights = train.groupby(["lang", "y"]).y.transform("size").rdiv(1).to_numpy()
        sampler = WeightedRandomSampler(weights, len(train), replacement=True)
        train_loader = DataLoader(MultiBranchDS(train, train_style, build_char_matrix(train)),
                                  batch_size=args.batch_size, sampler=sampler, collate_fn=collate)
        eval_loader = DataLoader(MultiBranchDS(evaluation, eval_style, build_char_matrix(evaluation)),
                                 batch_size=args.batch_size, collate_fn=collate)
        model = XLMR_StyleChar_Adv(str(args.model), train_style.shape[1], 4096).to(device)
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01, foreach=False)
        count = 5 * len(train_loader)
        scheduler = get_linear_schedule_with_warmup(optimizer, int(0.05 * count), count)
        scaler = torch.amp.GradScaler("cuda")
        best_epoch, best_ap = 0, -1.0

        @torch.no_grad()
        def predict():
            model.eval()
            result = []
            for tokens, stylistic, chars, _, _ in eval_loader:
                logits, _ = model(tokens, stylistic, chars, grl_alpha=0.0)
                result.extend(logits.float().softmax(dim=1)[:, 1].cpu().tolist())
            return result

        for epoch in range(1, epochs + 1):
            model.train()
            for step, (tokens, stylistic, chars, y, language) in enumerate(train_loader, 1):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    logits, lang_logits = model(tokens, stylistic, chars, grl_alpha=1.0)
                    loss = torch.nn.functional.cross_entropy(logits, y)
                    if english is not None:
                        loss = loss + 0.3 * torch.nn.functional.cross_entropy(lang_logits, language)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                if step % 100 == 0:
                    print(f"epoch {epoch}: {step}/{len(train_loader)} batches", flush=True)
            if select:
                ap = average_precision_score(evaluation.y, predict())
                if ap > best_ap:
                    best_epoch, best_ap = epoch, ap
                print(f"Inner epoch {epoch}: Greek AP {ap:.5f}", flush=True)
            else:
                print(f"Refit epoch {epoch}/{epochs} complete", flush=True)
        return best_epoch if select else predict()

    frames = []
    args.output.mkdir(parents=True, exist_ok=True)
    for fold in range(5):
        train = data.loc[data.outer_fold.ne(fold)]
        test = data.loc[data.outer_fold.eq(fold)].copy().sort_values(KEY)
        path = args.output / f"fold_{fold}.json"
        selected = args.output / f"fold_{fold}_selection.json"
        if path.exists():
            result = json.loads(path.read_text())
            if result["signature"] != signature or result["ids"] != test[KEY].tolist():
                raise ValueError(f"Stale fold file: {path}")
        else:
            if selected.exists():
                selection = json.loads(selected.read_text())
                if selection["signature"] != signature:
                    raise ValueError(f"Stale selection file: {selected}")
                epochs = selection["epochs"]
            else:
                a, b = inner_split(train, fold)
                print(f"Outer fold {fold}: selecting epoch by inner Greek AP", flush=True)
                epochs = fit(a, b, 5, SEED + fold, select=True)
                atomic_json(selected, {"signature": signature, "epochs": epochs})
            torch.cuda.empty_cache()
            print(f"Outer fold {fold}: refit on full outer training set for {epochs} epochs", flush=True)
            scores = fit(train, test, epochs, SEED + 100 + fold)
            result = {"signature": signature, "epochs": epochs, "ids": test[KEY].tolist(), "scores": scores}
            atomic_json(path, result)
            torch.cuda.empty_cache()
        test["xlmr"] = result["scores"]
        if not np.isfinite(test.xlmr).all():
            raise ValueError(f"Invalid probabilities in {path}")
        frames.append(test)
    joined = pd.concat(frames)
    metrics = summarize(joined, "xlmr")
    per_fold = []
    for fold, held_out in joined.groupby("outer_fold"):
        per_fold.append({"fold": int(fold), "epochs": json.loads((args.output / f"fold_{fold}.json").read_text())["epochs"],
                         "lemma_auc": roc_auc_score(held_out.y, held_out.lemma), "xlmr_auc": roc_auc_score(held_out.y, held_out.xlmr),
                         "lemma_ap": average_precision_score(held_out.y, held_out.lemma), "xlmr_ap": average_precision_score(held_out.y, held_out.xlmr)})
    chapter_deltas = np.array([roc_auc_score(g.y, g.xlmr)-roc_auc_score(g.y, g.lemma)
                               for _, g in joined.groupby("structural_group") if g.y.nunique() == 2])
    rng = np.random.default_rng(SEED)
    ci = np.quantile(rng.choice(chapter_deltas, (10000, 12), replace=True).mean(axis=1), [0.025, 0.975]).tolist()
    summary = {"protocol": signature, "lemma": baseline, "xlmr": metrics,
               "delta_xlmr_minus_lemma": {k: metrics[k] - baseline[k] for k in baseline},
               "by_outer_fold": per_fold, "equal_chapter_auc_delta_bootstrap_ci_exploratory": ci}
    atomic_json(args.output / "comparison_summary.json", summary)
    joined[[KEY, "outer_fold", "structural_group", "cv_group", "y", "lemma", "xlmr"]].to_csv(args.output / "comparison_oof_private.csv", index=False)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--thesis", type=Path, required=True)
    p.add_argument("--model", type=Path)
    p.add_argument("--english-zip", type=Path)
    p.add_argument("--output", type=Path, default=Path("matched-results"))
    p.add_argument("--batch-size", type=int, default=8, choices=(2, 4, 8))
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    if not args.check_only and args.model is None:
        p.error("--model is required for training")
    data, hashes, baseline = load_locked(args.thesis)
    print(json.dumps({"rows": len(data), "locked_lemma": baseline, "inputs": hashes}, indent=2), flush=True)
    if not args.check_only:
        run(args, data, hashes, baseline)
