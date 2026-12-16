#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent, inspectable nested-CV ablation + repeated split sensitivity.

This is a NEW implementation guided by the submitted thesis, NOT a byte-identical
replacement for original V2 code. Only empirical output generated from the locked
1,874-row source may be reported. The input SHA check prevents silent dataset drift.

Usage:
  python supervisor_nested_ablation_stability.py --research-dir INPUT --out-dir RESULTS
  python supervisor_nested_ablation_stability.py --research-dir INPUT --out-dir RESULTS --seeds 1107 2209 3313 4421 5531
"""
import argparse
import hashlib
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.sparse import hstack
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

CANONICAL_SHA256 = 'aefae09e5a6d35fbaceacb1406a0781dc15cf98d7dd03fc47fc2a4107ef57d87'
EXTERNAL_Q = 1000 / 4072
EXPECTED_FROZEN_SIZES = sorted([485, 359, 363, 315, 352])
STAGE1_FILENAME = 'STAGE1_INTERNAL_LOCKED_WITH_LEMA_POS.csv'
FROZEN_FILENAME = 'V2_OUTER_PREDICTIONS.csv'
FAMILIES = ['stage1', 'group_mean', 'stage1_groupagg', 'stage1_runstreak', 'full']
GROUP_COLUMNS = [
    x for w in (1, 2, 4) for x in
    (f'ctx_prev_{w}', f'ctx_next_{w}', f'ctx_diff_prev_{w}', f'ctx_diff_next_{w}',
     f'ctx_mean_w{w}', f'ctx_max_w{w}')
] + ['ctx_group_percentile']
RUN_COLUMNS = [f'run_q{q}_{stat}' for q in (75, 85, 95)
               for stat in ('length', 'max', 'mean', 'position')]
ALL_FEATURES = ['stage1_score'] + GROUP_COLUMNS + RUN_COLUMNS
FEATURE_SELECTOR = {
    'stage1_groupagg': ['stage1_score'] + GROUP_COLUMNS,
    'stage1_runstreak': ['stage1_score'] + RUN_COLUMNS,
    'full': ALL_FEATURES,
}
CANDIDATES = ['LR_C0.3', 'LR_C1', 'LR_C3', 'HGB_7', 'HGB_15']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def find_one(root, basename, expected_hash=None):
    matches = list(root.rglob(basename))
    if not matches:
        raise FileNotFoundError(f'Missing required {basename} within {root}')
    if expected_hash:
        valid = [m for m in matches if sha256(m) == expected_hash]
        if valid:
            return valid[0]
    if len(matches) == 1:
        return matches[0]
    raise RuntimeError(f'Ambiguous {basename}: ' + ', '.join(map(str, matches)))


def load_data(root, allow_mismatch=False):
    p = find_one(root, STAGE1_FILENAME, CANONICAL_SHA256)
    found_sha = sha256(p)
    if found_sha != CANONICAL_SHA256 and not allow_mismatch:
        raise RuntimeError('Dataset SHA-256 mismatch; refusing to claim original V2 data. '
                           f'Expected {CANONICAL_SHA256}, found {found_sha}.')
    df = pd.read_csv(p, low_memory=False, encoding='utf-8-sig')
    required = {'internal_row_id','cv_group','structural_group','target',
                'source_row','Text','Lema','Pos'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'Locked dataset lacks columns: {sorted(missing)}')
    if df['internal_row_id'].isna().any() or df['internal_row_id'].duplicated().any():
        raise ValueError('Missing or duplicate internal_row_id in locked table')
    if df['cv_group'].isna().any() or df['structural_group'].isna().any():
        raise ValueError('Missing group identity in locked table')
    if df['target'].isna().any() or set(df['target'].astype(int).unique()) != {0, 1}:
        raise ValueError('Expected binary targets {0,1}')
    df['target'] = df['target'].astype(int)
    for col in ('Text', 'Lema', 'Pos'):
        df[col] = df[col].fillna('').astype(str)
    df['internal_row_id'] = df['internal_row_id'].astype(str)
    df['cv_group'] = df['cv_group'].astype(str)
    df['structural_group'] = df['structural_group'].astype(str)
    df['source_row'] = pd.to_numeric(df['source_row'], errors='coerce')
    if df['source_row'].isna().any():
        raise ValueError('source_row should be numeric in the locked file')
    if found_sha == CANONICAL_SHA256:
        if len(df) != 1874 or df['target'].sum() != 635 or df['cv_group'].nunique() != 159:
            raise AssertionError('Canonical file unexpected row/positive/group counts')
    return df.reset_index(drop=True), p, found_sha


def vectorizer_configs():
    return (
        ('Text', {'analyzer': 'word', 'ngram_range': (1, 2), 'min_df': 2,
                  'max_df': .98, 'max_features': 30000, 'sublinear_tf': True, 'lowercase': True}),
        ('Text', {'analyzer': 'char', 'ngram_range': (3, 5), 'min_df': 2,
                  'max_features': 30000, 'sublinear_tf': True, 'lowercase': True}),
        ('Lema', {'analyzer': 'word', 'ngram_range': (1, 3), 'min_df': 2,
                  'max_features': 15000, 'sublinear_tf': True, 'lowercase': True}),
        ('Pos', {'analyzer': 'word', 'ngram_range': (1, 3), 'min_df': 2,
                 'max_features': 8000, 'sublinear_tf': True, 'lowercase': False}),
    )


def stage1_predict(train, test):
    if len(np.unique(train['target'])) < 2:
        raise ValueError('Stage1 training has only one class; examine grouped splits')
    xtrain, xtest = [], []
    for col, cfg in vectorizer_configs():
        v = TfidfVectorizer(**cfg)
        xtrain.append(v.fit_transform(train[col]))
        xtest.append(v.transform(test[col]))
    mt = hstack(xtrain, format='csr'); mv = hstack(xtest, format='csr')
    model = LogisticRegression(C=1, penalty='l2', solver='liblinear',
                               class_weight='balanced', max_iter=3000)
    model.fit(mt, train['target'].values)
    return model.predict_proba(mv)[:, 1]


def stage1_full_feature_count(df):
    """Diagnostic only: compare the count to the V2 reported final 44,469 features."""
    return sum(TfidfVectorizer(**cfg).fit(df[col]).get_feature_names_out().shape[0]
               for col, cfg in vectorizer_configs())


def grouped_splits(df, n_splits, seed):
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    splits = list(sgkf.split(np.zeros(len(df)), df['target'].to_numpy(),
                             groups=df['cv_group'].to_numpy()))
    for tr, va in splits:
        if len(set(df.iloc[tr]['cv_group']) & set(df.iloc[va]['cv_group'])):
            raise AssertionError('cv_group crosses group boundary')
        if len(np.unique(df.iloc[tr]['target'])) < 2 or len(np.unique(df.iloc[va]['target'])) < 2:
            raise ValueError(f'Seed {seed} produced a single-class train/validation fold')
    return splits


def stage1_crossfit(df, n_splits, seed):
    # Retry seeds only for internal three-way scoring, record seed in metadata.
    for attempt in range(50):
        used_seed = int(seed) + attempt
        try:
            folds = grouped_splits(df, n_splits, used_seed)
            break
        except ValueError:
            continue
    else:
        raise RuntimeError('Unable to find valid internal group split in 50 trials')
    scores = np.full(len(df), np.nan)
    for tr, va in folds:
        scores[va] = stage1_predict(df.iloc[tr], df.iloc[va])
    if np.isnan(scores).any():
        raise AssertionError('Crossfitting left some examples without a prediction')
    return scores, used_seed


def features_from_scores(df, probabilities, thresholds):
    """Context is grouped *within the currently scored partition*, with no labels."""
    if len(df) != len(probabilities):
        raise ValueError('Probability length mismatch')
    arr = np.asarray(probabilities, dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError('Nonfinite Stage1 scores')
    mat = np.zeros((len(df), 32), dtype=float)
    mat[:, 0] = arr
    colpos = {c: j for j, c in enumerate(ALL_FEATURES)}
    for _, raw_indices in df.groupby('structural_group', sort=False).indices.items():
        indices = np.asarray(raw_indices, dtype=int)
        # source row is the within-group ordering per thesis Appendix B
        vals = df.iloc[indices][['source_row','internal_row_id']].copy()
        vals['_row_position'] = indices
        vals = vals.sort_values(['source_row','internal_row_id'], kind='stable')
        indices = vals['_row_position'].to_numpy(dtype=int)
        p = arr[indices]
        n = len(p)
        for w in (1, 2, 4):
            for i in range(n):
                prev = p[i-w] if i-w >= 0 else p[i]
                nex = p[i+w] if i+w < n else p[i]
                win = p[max(0,i-w):min(n,i+w+1)]
                values = (prev, nex, p[i]-prev, p[i]-nex, win.mean(), win.max())
                for v,col in zip(values,(f'ctx_prev_{w}',f'ctx_next_{w}',f'ctx_diff_prev_{w}',
                                         f'ctx_diff_next_{w}',f'ctx_mean_w{w}',f'ctx_max_w{w}')):
                    mat[indices[i], colpos[col]] = v
        mat[indices, colpos['ctx_group_percentile']] = rankdata(p, method='average') / n
        for q, thresh in zip((75,85,95),thresholds):
            active = p >= thresh
            start = 0
            while start < n:
                if not active[start]:
                    start += 1
                    continue
                end = start+1
                while end < n and active[end]:
                    end += 1
                seg = p[start:end]
                mat[indices[start:end], colpos[f'run_q{q}_length']] = end-start
                mat[indices[start:end], colpos[f'run_q{q}_max']] = seg.max()
                mat[indices[start:end], colpos[f'run_q{q}_mean']] = seg.mean()
                mat[indices[start:end], colpos[f'run_q{q}_position']] = np.arange(1,end-start+1)
                start=end
    if not np.isfinite(mat).all():
        raise AssertionError('Nonfinite ranker features')
    return mat


def candidate(name, seed):
    if name.startswith('LR_C'):
        return LogisticRegression(C=float(name[4:]), class_weight='balanced',
                                  solver='liblinear', max_iter=3000)
    leaves = int(name.split('_')[1])
    return HistGradientBoostingClassifier(max_leaf_nodes=leaves, learning_rate=0.05,
                                          max_iter=200, l2_regularization=1,
                                          random_state=int(seed))


def arr_by_features(feature_matrix, name):
    cols = FEATURE_SELECTOR[name]
    ix = [ALL_FEATURES.index(c) for c in cols]
    return feature_matrix[:,ix]


def k_for_n(n):
    return max(1,min(n,math.floor(n*EXTERNAL_Q+.5)))


def ranks(scores, row_ids):
    # Descending score, ascending internal_row_id in deterministic string order.
    ids = np.asarray(row_ids).astype(str)
    return np.lexsort((ids, -np.asarray(scores, dtype=float)))


def evaluate(scores, df):
    y = df['target'].to_numpy(dtype=int)
    k = k_for_n(len(df))
    chosen = ranks(scores, df['internal_row_id'].values)[:k]
    hit = int(y[chosen].sum())
    positive = int(y.sum())
    return {'k': k, 'n': len(df), 'positive': positive,
            'hits': hit, 'recall': hit/positive if positive else np.nan,
            'auc': roc_auc_score(y, scores) if len(np.unique(y))==2 else np.nan,
            'ap': average_precision_score(y, scores) if positive else np.nan,
            'ceiling': min(k,positive)/positive if positive else np.nan}


def group_mean_scores(df, p):
    return (pd.Series(p, index=df.index)
            .groupby(df['structural_group'], sort=False).transform('mean').to_numpy())


def find_frozen_folds(root, df):
    fmatches = list(root.rglob(FROZEN_FILENAME))
    if not fmatches:
        return None, 'Missing V2_OUTER_PREDICTIONS.csv; frozen evaluation skipped.'
    raw = pd.read_csv(fmatches[0], low_memory=False)
    id_candidates = ['internal_row_id','row_id','id']
    fold_candidates = ['outer_fold','fold','outer_fold_id','fold_id']
    idcol = next((c for c in id_candidates if c in raw.columns),None)
    foldcol = next((c for c in fold_candidates if c in raw.columns),None)
    if not idcol or not foldcol:
        return None, f'Cannot identify IDs/fold in {FROZEN_FILENAME}; columns={list(raw.columns)}'
    sub = raw[[idcol, foldcol]].copy().drop_duplicates()
    sub[idcol] = sub[idcol].astype(str)
    sub[foldcol] = pd.to_numeric(sub[foldcol], errors='coerce')
    if sub[foldcol].isna().any() or sub[idcol].duplicated().any():
        return None, 'Frozen fold assignments are not unique by internal row ID.'
    mapped = df[['internal_row_id']].merge(sub,left_on='internal_row_id',
                                           right_on=idcol,how='left',validate='one_to_one')
    if mapped[foldcol].isna().any() or len(sub) != len(df):
        return None, 'Frozen rows do not align one-to-one to locked development data.'
    foldvals = sorted(mapped[foldcol].unique())
    if len(foldvals) != 5:
        return None, f'Expected 5 outer folds, observed {foldvals}'
    folds = []
    for label in foldvals:
        va = np.flatnonzero(mapped[foldcol].values==label)
        tr = np.flatnonzero(mapped[foldcol].values!=label)
        if len(set(df.iloc[tr]['cv_group']) & set(df.iloc[va]['cv_group'])):
            return None, 'Frozen groups overlap! Aborting frozen arm.'
        folds.append((tr,va))
    sizes=sorted(len(va) for _,va in folds)
    if sizes != EXPECTED_FROZEN_SIZES:
        return None,f'Frozen fold sizes {sizes} differ from reported {EXPECTED_FROZEN_SIZES}.'
    return folds, f'Frozen assignments read from {fmatches[0]}'


def nested_one_repeat(df, repeat_name, outer_splits, seed, crossfit_folds,
                      inner_folds, max_outer, inner_out, fold_out, pred_out, selection_out, split_out):
    n = len(df)
    predictions = {x: np.full(n,np.nan) for x in FAMILIES}
    assigned = np.full(n,-1,dtype=int)
    nouter = len(outer_splits) if max_outer is None else min(max_outer,len(outer_splits))
    for fi,(outer_tr, outer_va) in enumerate(outer_splits[:nouter]):
        traindf=df.iloc[outer_tr].reset_index(drop=True)
        valdf=df.iloc[outer_va].reset_index(drop=True)
        print(f'[{repeat_name}] Outer {fi+1}/{nouter}: {len(traindf)} train / '
              f'{len(valdf)} validation, positive val={valdf.target.sum()}',flush=True)
        # Inner folds are fresh for this independent confirmatory follow-up,
        # not claimed identical to archived V2-selection splits.
        splitseed=seed + fi*10000 + 91
        for attempt in range(50):
            try:
                inner_splits=grouped_splits(traindf,inner_folds,splitseed+attempt)
                splitseed+=attempt
                break
            except ValueError:
                continue
        else:
            raise RuntimeError('Cannot form valid inner split; check group class distribution')
        eval_list=[]
        for ji,(inner_tr, inner_va) in enumerate(inner_splits):
            indf=traindf.iloc[inner_tr].reset_index(drop=True)
            ivdf=traindf.iloc[inner_va].reset_index(drop=True)
            s1_in,s1seed=stage1_crossfit(indf,crossfit_folds,seed+fi*10000+ji*1000+100)
            s1_v=stage1_predict(indf,ivdf)
            thresholds=np.quantile(s1_in,[.75,.85,.95])
            xm=features_from_scores(indf,s1_in,thresholds)
            xv=features_from_scores(ivdf,s1_v,thresholds)
            for arm in FEATURE_SELECTOR:
                for name in CANDIDATES:
                    model=candidate(name, seed+fi*1000+ji)
                    model.fit(arr_by_features(xm,arm),indf.target.values)
                    pred=model.predict_proba(arr_by_features(xv,arm))[:,1]
                    mt=evaluate(pred,ivdf)
                    inner_out.append({'repeat':repeat_name,'outer_fold':fi,'inner_fold':ji,
                                      'arm':arm,'candidate':name,'crossfit_seed':s1seed,
                                      'inner_split_seed':splitseed,**mt})
                    eval_list.append(inner_out[-1])
        pool=pd.DataFrame(eval_list)
        selections={}
        for arm in FEATURE_SELECTOR:
            zz=(pool[pool.arm==arm].groupby('candidate',as_index=False)
                  [['recall','ap','auc']].mean())
            zz=zz.sort_values(['recall','ap','auc','candidate'],
                              ascending=[False,False,False,True])
            chosen=zz.iloc[0]
            selections[arm]=chosen['candidate']
            selection_out.append({'repeat':repeat_name,'outer_fold':fi,'arm':arm,
                                  'selected':chosen['candidate'],
                                  'mean_inner_recall':chosen['recall'],
                                  'mean_inner_ap':chosen['ap'],
                                  'mean_inner_auc':chosen['auc']})
        s1_tr,s1seed=stage1_crossfit(traindf,crossfit_folds,seed+fi*10000+702)
        s1_val=stage1_predict(traindf,valdf)
        threshold=np.quantile(s1_tr,[.75,.85,.95])
        xt=features_from_scores(traindf,s1_tr,threshold)
        xv=features_from_scores(valdf,s1_val,threshold)
        these={'stage1':s1_val,'group_mean':group_mean_scores(valdf,s1_val)}
        for arm in FEATURE_SELECTOR:
            model=candidate(selections[arm],seed+fi)
            model.fit(arr_by_features(xt,arm),traindf.target.values)
            these[arm]=model.predict_proba(arr_by_features(xv,arm))[:,1]
        for arm,p in these.items():
            mt=evaluate(p,valdf)
            fold_out.append({'repeat':repeat_name,'outer_fold':fi,'arm':arm,
                             'outer_crossfit_seed':s1seed,'positive_ceiling':mt['ceiling'],**mt})
            predictions[arm][outer_va]=p
        assigned[outer_va]=fi
        split_out.extend([{'repeat':repeat_name,'outer_fold':fi,
                           'internal_row_id':df.iloc[int(idx)].internal_row_id,
                           'target':int(df.iloc[int(idx)].target),
                           'cv_group':df.iloc[int(idx)].cv_group,
                           'role':'validation'} for idx in outer_va])
    for idx in np.flatnonzero(assigned>=0):
        pred_out.append({'repeat':repeat_name,'outer_fold':int(assigned[idx]),
                         'internal_row_id':df.iloc[idx].internal_row_id,
                         'target':int(df.iloc[idx].target),
                         'cv_group':df.iloc[idx].cv_group,
                         'structural_group':df.iloc[idx].structural_group,
                         **{f'score_{a}':float(predictions[a][idx]) for a in FAMILIES}})


def summarize(fold_out):
    folds=pd.DataFrame(fold_out)
    output=[]
    for (repeat,arm),t in folds.groupby(['repeat','arm'],sort=False):
        output.append({'repeat':repeat,'arm':arm,'outer_folds':len(t),
                       'macro_recall':float(t.recall.mean()),
                       'pooled_recall':int(t.hits.sum())/int(t.positive.sum()),
                       'hits':int(t.hits.sum()),'positives':int(t.positive.sum()),
                       'review_slots':int(t.k.sum()),
                       'macro_auc':float(t.auc.mean()),
                       'macro_ap':float(t.ap.mean()),
                       'min_fold_recall':float(t.recall.min()),
                       'max_fold_recall':float(t.recall.max()),
                       'min_fold_ceiling':float(t.ceiling.min())})
    return pd.DataFrame(output)


def write_report(out_dir, summary, frozen_msg, data_sha, original_ok, rows, positives, groups):
    report=['# Supervisor follow-up: ablation and repeated grouped CV',
            '', '**Status:** new independent computational evaluation; not the original frozen V2 code.',
            '',f'- Locked dataset SHA-256: `{data_sha}`',
            f'- Canonical SHA match: **{original_ok}**',
            f'- Rows / positive targets / cv_groups: {rows} / {positives} / {groups}',
            f'- Original-fold retrieval: {frozen_msg}',
            '- Nested selection: five ranker candidates are compared inside each outer training set.',
            '- Stage1: freshly refit in each independent fit boundary; Stage3 training uses grouped OOF scores.',
            '- Four context comparisons: raw Stage1, Stage1+GroupAgg, Stage1+RunStreak, all 32; also group mean baseline.',
            '- Recall budget: round-half-up of (1000/4072) times each held-out fold size.',
            '- The repeated-split units are **reuses of the same 1,874 labelled sentences**. They are not independent external datasets.',
            '- Report both macro and pooled recall. Any inferential claim requires a separate preregistered protocol.',
            '- Some implementation choices (e.g. TF-IDF tokenization/char analyzer) must be reconciled to archived code.',
            '', '## Per-repeat results', '',
            '| Split | Arm | Macro recall | Pooled recall | Hits/positives | Review slots |',
            '|---|---|---:|---:|---:|---:|']
    for _,r in summary.iterrows():
        report.append(f'| {r["repeat"]} | {r["arm"]} | {r["macro_recall"]:.4f} | '
                      f'{r["pooled_recall"]:.4f} | {int(r["hits"])}/{int(r["positives"])} | '
                      f'{int(r["review_slots"])} |')
    report+=['','## Interpretation guardrails','',
             '1. A GroupAgg improvement does not establish semantic or causal rewriting detection.',
             '2. If full is no better than Stage1+GroupAgg, extra RunStreak complexity lacks demonstrated value.',
             '3. If results depend heavily on fold composition, explicitly report that rather than average it away.',
             '4. The source–label confound is NOT removed by CV, even when it is group-disjoint.',
             '5. These repeated internal folds are not a prospective, independently annotated NICO evaluation.',
             '6. Reconcile the locked-source checks and original V2 rankings before modifying the thesis.',
             '']
    (out_dir/'SUPERVISOR_RESULTS_DRAFT.md').write_text('\n'.join(report),encoding='utf-8')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--research-dir',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='*',default=[1107,2209,3313,4421,5531],
                   help='Five predeclared seeds for *additional* randomized grouped outer partitions')
    p.add_argument('--skip-frozen',action='store_true')
    p.add_argument('--skip-repeats',action='store_true')
    p.add_argument('--allow-hash-mismatch',action='store_true',help='Smoke tests only; not thesis results')
    p.add_argument('--stage1-folds',type=int,default=3)
    p.add_argument('--inner-folds',type=int,default=4)
    p.add_argument('--max-outer',type=int,default=None,help='Development smoke test only')
    args=p.parse_args()
    out=args.out_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    df,inputpath,digest=load_data(args.research_dir,args.allow_hash_mismatch)
    full_feature_count = stage1_full_feature_count(df)
    reported_feature_count = 44469
    if full_feature_count != reported_feature_count:
        print('RECONCILIATION WARNING: independently implemented Stage1 feature count '
              f'{full_feature_count} differs from frozen V2 manifest {reported_feature_count}. '
              'Inspect the original source code before using any metric in the thesis.',file=sys.stderr)
    frozen_msg='Frozen arm not requested.'
    inner_out, fold_out, pred_out, selection_out, split_out = [],[],[],[],[]
    if not args.skip_frozen:
        orig,msg=find_frozen_folds(args.research_dir,df)
        frozen_msg=msg
        if orig is not None:
            nested_one_repeat(df,'frozen_outer_new_inner',orig,20261021,args.stage1_folds,
                              args.inner_folds,args.max_outer,inner_out,fold_out,pred_out,
                              selection_out,split_out)
        else:
            print('NOTICE:',msg,file=sys.stderr)
    if not args.skip_repeats:
        for seed in args.seeds:
            splits=grouped_splits(df,5,int(seed))
            nested_one_repeat(df,f'random_{seed}',splits,int(seed),args.stage1_folds,
                              args.inner_folds,args.max_outer,inner_out,fold_out,pred_out,
                              selection_out,split_out)
    if not fold_out:
        raise RuntimeError('No experiment executed. Verify frozen file or include repeat seeds.')
    outputs={'OUTER_FOLD_METRICS.csv':fold_out,
             'INNER_SELECTION_CV.csv':inner_out,
             'SELECTED_CANDIDATES.csv':selection_out,
             'OOF_PREDICTIONS.csv':pred_out,
             'OUTER_SPLITS.csv':split_out}
    for name,content in outputs.items():
        pd.DataFrame(content).to_csv(out/name,index=False,encoding='utf-8-sig')
    summary=summarize(fold_out)
    summary.to_csv(out/'REPEAT_SUMMARY.csv',index=False,encoding='utf-8-sig')
    metadata={'status':'new independent implementation; not yet reconciled to original V2 code',
              'input_file':str(inputpath),'input_sha256':digest,
              'canonical_input_match':digest==CANONICAL_SHA256,
              'independent_full_stage1_feature_count':full_feature_count,
              'reported_original_stage1_feature_count':reported_feature_count,
              'stage1_feature_count_reconciled':full_feature_count==reported_feature_count,
              'frozen_outer_note':frozen_msg,
              'seeds_requested':args.seeds,
              'n_outer_folds':5, 'n_inner_selection_folds':args.inner_folds,
              'n_stage1_crossfit_folds':args.stage1_folds,
              'max_outer':args.max_outer,'budget_fraction':EXTERNAL_Q,
              'versions':{'python':platform.python_version(), 'numpy':np.__version__,
                          'pandas':pd.__version__,'scipy':scipy.__version__,
                          'sklearn':sklearn.__version__},
              'families':FAMILIES,'features':ALL_FEATURES}
    (out/'RUN_METADATA.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    write_report(out,summary,frozen_msg,digest,digest==CANONICAL_SHA256,
                 len(df),int(df.target.sum()),df.cv_group.nunique())
    print('\nCompleted. See',out/'SUPERVISOR_RESULTS_DRAFT.md',flush=True)
    print(summary[['repeat','arm','macro_recall','pooled_recall','hits','positives']].to_string(index=False))


if __name__=='__main__':
    main()
