"""V2 independent aggregation, paired group bootstrap and retrospective composition-preserving permutation null."""
import pathlib,json,hashlib
import numpy as np,pandas as pd
root=pathlib.Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
raw=pd.concat([pd.read_csv(root/f'OUTER_PRED_FOLD_{i}.csv',dtype={'internal_row_id':'string','cv_group':'string'}) for i in range(5)],ignore_index=True)
inner=pd.concat([pd.read_csv(root/f'INNER_CANDIDATE_METRICS_FOLD_{i}.csv') for i in range(5)],ignore_index=True)
sel=pd.concat([pd.read_csv(root/f'CANDIDATE_SELECTION_FOLD_{i}.csv') for i in range(5)],ignore_index=True)
outer=pd.concat([pd.read_csv(root/f'OUTER_METRICS_FOLD_{i}.csv') for i in range(5)],ignore_index=True)
splits=pd.concat([pd.read_csv(root/f'STAGE1_SPLITS_FOLD_{i}.csv') for i in range(5)],ignore_index=True)
innerpred=pd.concat([pd.read_csv(root/f'INNER_PRED_FOLD_{i}.csv') for i in range(5)],ignore_index=True)
assert raw.shape[0]==1874 and raw.internal_row_id.is_unique
assert inner.shape[0]==100 and inner.groupby(['outer_fold','stage3_inner_fold']).candidate.nunique().eq(5).all()
assert sel.shape[0]==25 and sel.groupby('outer_fold').selected.sum().eq(1).all()
assert len(splits)==sum((len(splits[splits.outer_fold==f])/4*3) for f in range(5)) if False else len(splits)>10000
assert splits.groupby(['outer_fold','stage3_inner_fold']).internal_row_id.nunique().shape[0]==20
assert splits.groupby(['outer_fold','stage3_inner_fold']).apply(lambda d:(d.cv_group.groupby(d.inner_crossfit_fold).nunique().sum())>=d.cv_group.nunique(),include_groups=False).all()
assert outer.shape[0]==30
assert (raw.groupby('cv_group').outer_fold.nunique()==1).all()
for name,df in [('V2_INNER_METRICS.csv',inner),('V2_SELECTION.csv',sel),('V2_OUTER_METRICS.csv',outer),('V2_SPLIT_ASSIGNMENTS.csv',splits),('V2_INNER_PREDICTIONS.csv',innerpred),('V2_OUTER_PREDICTIONS.csv',raw)]: df.to_csv(root/name,index=False)
score_map={'selected_stage3':'selected_stage3_score','stage1':'stage1_score','group_mean':'group_mean_score','late_position':'late_position_score','early_position':'early_position_score','stage3_no_group_percentile':'stage3_no_group_percentile_score'}
KF=1000/4072

def r_at_k(frame,score_col):
 p=frame[score_col].to_numpy(dtype=float);y=frame.target.to_numpy(dtype=int);ids=frame.internal_row_id.astype(str).to_numpy()
 k=max(1,min(len(y),int(np.floor(len(y)*KF+.5))))
 order=np.lexsort((ids,-p));return int(y[order[:k]].sum())/max(1,int(y.sum()))
byfold={f:raw[raw.outer_fold==f].reset_index(drop=True) for f in range(5)}
methods=list(score_map)
obs={k:float(outer.loc[outer.method==k,'recall'].mean()) for k in methods}
assert all(abs(np.mean([r_at_k(x,v) for x in byfold.values()])-obs[k])<1e-12 for k,v in score_map.items())

rng=np.random.default_rng(20261022)
boot=[];nvalid=0;nattempts=0
indexes={f:[z.index.to_numpy() for _,z in data.groupby('cv_group',sort=True)] for f,data in byfold.items()}
while nvalid<2000:
 nattempts+=1
 folds=[]
 for f in range(5):
  z=byfold[f]; groups=indexes[f]
  seq=rng.integers(0,len(groups),size=len(groups));ii=np.concatenate([groups[n] for n in seq]);sub=z.iloc[ii]
  if sub.target.sum()==0:break
  folds.append(sub)
 if len(folds)<5:continue
 means={name:float(np.mean([r_at_k(d,score_map[name]) for d in folds])) for name in methods}
 boot.append({'stage3_minus_stage1':means['selected_stage3']-means['stage1'],'stage3_minus_group_mean':means['selected_stage3']-means['group_mean'],'stage3_minus_without_percentile':means['selected_stage3']-means['stage3_no_group_percentile']})
 nvalid+=1
arr=pd.DataFrame(boot);arr.to_csv(root/'V2_GROUP_PAIRED_BOOTSTRAP.csv',index=False)
pair={}
for field in arr.columns:
 d=arr[field].to_numpy();a,b=np.quantile(d,[.025,.975]);pair[field]={'observed_difference':float({'stage3_minus_stage1':obs['selected_stage3']-obs['stage1'],'stage3_minus_group_mean':obs['selected_stage3']-obs['group_mean'],'stage3_minus_without_percentile':obs['selected_stage3']-obs['stage3_no_group_percentile']}[field]),'ci95':[float(a),float(b)],'bootstrap_two_sided_sign_p_exploratory':float(2*min((np.sum(d>=0)+1)/(len(d)+1),(np.sum(d<=0)+1)/(len(d)+1)))}

# Group-composition-preserving null: shuffle model scores within structural groups,
# preserving every group's score multiset, size and label composition. Retrospective.
perm_rng=np.random.default_rng(20261023)
null=[]
for rep in range(2000):
 rec=[]
 for f,z in byfold.items():
  vv=z.selected_stage3_score.to_numpy().copy()
  for _,grp in z.groupby('structural_group',sort=True):
   ix=grp.index.to_numpy();vv[ix]=vv[ix][perm_rng.permutation(len(ix))]
  d=z[['internal_row_id','target']].copy();d['score']=vv
  rec.append(r_at_k(d,'score'))
 null.append(float(np.mean(rec)))
pd.DataFrame({'permuted_mean_recall':null}).to_csv(root/'V2_GROUP_COMPOSITION_PERMUTATION_NULL.csv',index=False)
null=np.array(null)
nullresult={'observed_nested_selected_recall':obs['selected_stage3'],'null_mean_recall':float(null.mean()),'null_ci95':list(map(float,np.quantile(null,[.025,.975]))),'permutation_one_sided_p_ge_observed':float((np.sum(null>=obs['selected_stage3'])+1)/(len(null)+1)),'test':'Within validation structural group, shuffle Stage3 scores while preserving exact group composition, labels, and score multisets. Not a causal linguistic-signal attribution.'}
final_grid=inner.groupby('candidate')[['recall','AP','AUC']].mean().reset_index().sort_values(['recall','AP','AUC','candidate'],ascending=[False,False,False,True],kind='stable')
final=final_grid.iloc[0]['candidate']
final_grid.to_csv(root/'V2_FINAL_INNER_GRID.csv',index=False)
lock={'study':'NEW_RESEARCH_V2','selection_basis':'20 development-only inner validation fold results from 5 outer partitions, not outer outcomes or NICO','final_candidate':final,'selection_grid':final_grid.to_dict('records'),'hyperparameter_rule':'Highest mean inner Recall@relative K, then AP, then AUC, then candidate ID ascending','selected_outer_fold_candidates':sel[sel.selected][['outer_fold','candidate']].to_dict('records'),'primary_outer_results':obs,'statistics':{'bootstrap_replicates':2000,'bootstrap_attempts':nattempts,'paired_bootstrap':pair,'within_group_score_permutation':nullresult},'limitations':['This is retrospective exploratory research, not a new preregistered blinded external assessment.','NICO has partial positive annotations; nonmatches are unverified.','Percentile ablation fitted using each fold preselected champion; not independently nested-selected.','Existing nested CV split assignment comes from historical protocol, and may already have been influenced by past research decisions.','This is a new provenance-clean Stage1 cross-fitting pipeline, not identical historical Stage1 scores.'],'input_SHA256':{'outer_predictions':sha(root/'V2_OUTER_PREDICTIONS.csv'),'inner_metrics':sha(root/'V2_INNER_METRICS.csv'),'split_assignments':sha(root/'V2_SPLIT_ASSIGNMENTS.csv')},'code_sha256':sha(__file__)}
(root/'V2_FINAL_CANDIDATE_LOCK_BEFORE_NEW_EXTERNAL.json').write_text(json.dumps(lock,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps({'final_candidate':final,'outer_results':obs,'paired_bootstrap':pair,'within_group_null':nullresult},indent=2))
