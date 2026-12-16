"""Independent downstream quality-gate checks; read-only on prior research artifacts."""
from pathlib import Path
import json,hashlib,collections,zipfile
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
R=Path(__file__).resolve().parent
raw=pd.read_csv(R/'input'/'THESIS_STAGE1_CANONICAL_INPUTS_20261020_180304'/'07_INTERNAL_ONLY_REVALIDATION_V1'/'03_FEATURE_PREPROCESSING_LOCK'/'STAGE1_INTERNAL_LOCKED_WITH_LEMA_POS.csv',dtype={'internal_row_id':str})
inner=pd.read_csv(R/'input'/'THESIS_STAGE1_CANONICAL_INPUTS_20261020_180304'/'07_INTERNAL_ONLY_REVALIDATION_V1'/'02_SPLIT_LOCK'/'STAGE1_INNER_FOLD_ASSIGNMENTS_V2_BALANCED.csv',dtype={'internal_row_id':str})
outer=pd.read_csv(R/'V2_OUTER_PREDICTIONS.csv',dtype={'internal_row_id':str})
splits=pd.read_csv(R/'V2_SPLIT_ASSIGNMENTS.csv',dtype={'internal_row_id':str})
inner_pred=pd.read_csv(R/'V2_INNER_PREDICTIONS.csv',dtype={'internal_row_id':str})
stage2=pd.read_csv(R/'V2_STAGE2_GROUPED_FOLD_ASSIGNMENTS.csv',dtype={'internal_row_id':str})
outer['target']=outer.target.astype(int)
results={}
results['outer_unique_rows']=len(outer)==len(raw)==1874 and outer.internal_row_id.is_unique
results['outer_groups_unique_folds']=outer.groupby('cv_group').outer_fold.nunique().max()==1
results['inner_raw_assignment_coverage_per_outer']={}
results['inner_3way_crossfit_group_separated']={}
results['inner_3way_crossfit_complete']={}
for f in range(5):
  a=inner[inner.outer_fold==f]
  assert len(a)==len(raw)-len(outer[outer.outer_fold==f])
  results['inner_raw_assignment_coverage_per_outer'][str(f)]=bool(a.internal_row_id.is_unique and a.groupby('cv_group').inner_validation_fold.nunique().max()==1)
  for j in range(4):
    z=splits[(splits.outer_fold==f)&(splits.stage3_inner_fold==j)]
    tr=a[a.inner_validation_fold!=j]
    va=a[a.inner_validation_fold==j]
    assert set(tr.cv_group).isdisjoint(set(va.cv_group))
    assert len(z)==len(tr) and z.internal_row_id.is_unique and set(tr.internal_row_id)==set(z.internal_row_id)
    results['inner_3way_crossfit_complete'][f'{f}_{j}']=bool(z.groupby('cv_group').inner_crossfit_fold.nunique().max()==1)
    # Verify each of the three crossfit groups has zero group intersection with complementary model training groups.
    check=[]
    for v in range(3):
      left=set(z[z.inner_crossfit_fold==v].cv_group)
      right=set(z[z.inner_crossfit_fold!=v].cv_group)
      check.append(left.isdisjoint(right))
    results['inner_3way_crossfit_group_separated'][f'{f}_{j}']=all(check)
results['total_inner_retrain_model_assignments']=len(splits)
results['expected_inner_fold_models']=len(inner_pred.groupby(['outer_fold','stage3_inner_fold','candidate']))==100
results['inner_prediction_row_count']=len(inner_pred)
results['inner_predictions_unique']=inner_pred.groupby(['outer_fold','stage3_inner_fold','candidate']).internal_row_id.nunique().sum()==len(inner_pred)
results['outer_score_finite']=bool(np.isfinite(outer[['stage1_score','selected_stage3_score','group_mean_score','stage3_no_group_percentile_score']].to_numpy()).all())
results['stage2_row_coverage']=bool(len(stage2)==795 and stage2.internal_row_id.is_unique and stage2.groupby('cv_group').outer_fold.nunique().max()==1)
assert all(results['inner_3way_crossfit_group_separated'].values()) and all(results['inner_3way_crossfit_complete'].values())
assert all(results['inner_raw_assignment_coverage_per_outer'].values())
assert results['outer_unique_rows'] and results['outer_groups_unique_folds'] and results['stage2_row_coverage']
# Stage2 paired bootstrap: group-resample predictions pooled across heldout folds; exploratory.
preds=pd.read_csv(R/'V2_STAGE2_GROUPED_PREDICTIONS.csv')
wide=preds.pivot(index='internal_row_id',columns='representation',values='score')
meta=preds[preds.representation=='FULL'].set_index('internal_row_id')[['target','cv_group']]
joined=meta.join(wide)
idx=[z.index.to_numpy() for _,z in joined.groupby('cv_group')]
ids=joined.index.to_numpy(); loc={name:i for i,name in enumerate(ids)};groups=[np.array([loc[x] for x in ii],dtype=int) for ii in idx]
vals=joined[['target','FULL','LEMMA','TEXT','POS']].to_numpy(float)
rng=np.random.default_rng(20261025)
boots=[]
for i in range(2000):
 selected=rng.integers(len(groups),size=len(groups));indexes=np.concatenate([groups[int(j)] for j in selected]);s=vals[indexes]
 yy=s[:,0].astype(int)
 if len(np.unique(yy))!=2:continue
 boots.append({'full_minus_lemma_AP':float(average_precision_score(yy,s[:,1])-average_precision_score(yy,s[:,2])),'full_minus_lemma_AUC':float(roc_auc_score(yy,s[:,1])-roc_auc_score(yy,s[:,2])),'full_minus_text_AP':float(average_precision_score(yy,s[:,1])-average_precision_score(yy,s[:,3])),'full_minus_text_AUC':float(roc_auc_score(yy,s[:,1])-roc_auc_score(yy,s[:,3]))})
boots=pd.DataFrame(boots);boots.to_csv(R/'V2_STAGE2_GROUP_PAIRED_BOOTSTRAP.csv',index=False)
results['stage2_bootstrap_replicates']=len(boots)
results['stage2_bootstrap_ci95']={c:list(map(float,np.quantile(boots[c],[.025,.975]))) for c in boots.columns}
# Comparable old vs new external group mean using IDENTICAL definition.
p=R/'input'/'THESIS_STAGE2_STAGE3_EVIDENCE_20261020_230447'/'08_INTERNAL_VAL_OPTIMIZATION_V2'/'11_FINAL_EXTERNAL_EVALUATION'/'FINAL_EXTERNAL_PREDICTIONS.csv'
o=pd.read_csv(p)[['internal_row_id','stage1_score','target']]
d=pd.read_csv(R/'V2_NICO_PREDICTIONS_BEFORE_LABELS.csv').merge(o,on='internal_row_id',validate='one_to_one')
for field in ['stage1_score','new_stage1_score']:
 gm=d.groupby('structural_group')[field].transform('mean');x=d.assign(gm=gm).sort_values(['gm','internal_row_id'],ascending=[False,True],kind='stable')
 results['external_identically_defined_groupmean_'+field+'_top1000']=int(x.target.iloc[:1000].sum())
results['external_stage1_new_old_mean_abs_difference']=float(np.abs(d.stage1_score-d.new_stage1_score).mean())
results['status']='PASS' if all([results['outer_unique_rows'],results['outer_groups_unique_folds'],results['inner_predictions_unique'],results['stage2_row_coverage']]) else 'FAIL'
(R/'V2_QUALITY_GATE.json').write_text(json.dumps(results,ensure_ascii=False,indent=2,default=lambda o:bool(o) if isinstance(o,np.bool_) else (o.item() if isinstance(o,np.generic) else str(o))),encoding='utf-8')
print(json.dumps({'status':results['status'],'nested_assignments':results['total_inner_retrain_model_assignments'],'inner_candidate_predictions':results['inner_prediction_row_count'],'bootstrap_reps':len(boots),'stage2_ci':results['stage2_bootstrap_ci95'],'old_new_groupmeans':[results['external_identically_defined_groupmean_stage1_score_top1000'],results['external_identically_defined_groupmean_new_stage1_score_top1000']]},indent=2))
