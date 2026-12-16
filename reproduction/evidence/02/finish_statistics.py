"""Finalize already completed V2 five-fold nested model selection; label retrospective analyses."""
from pathlib import Path
import numpy as np,pandas as pd,json,hashlib
R=Path(__file__).resolve().parent
sh=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
pred=pd.read_csv(R/'V2_OUTER_PREDICTIONS.csv',dtype={'internal_row_id':str,'cv_group':str,'structural_group':str})
metrics=pd.read_csv(R/'V2_OUTER_METRICS.csv')
inner=pd.read_csv(R/'V2_INNER_METRICS.csv')
select=pd.read_csv(R/'V2_SELECTION.csv')
boot=pd.read_csv(R/'V2_GROUP_PAIRED_BOOTSTRAP.csv')
method_obs=metrics.groupby('method')[['recall','AP','AUC']].mean().to_dict('index')
score_map={'selected_stage3':'selected_stage3_score','stage1':'stage1_score','group_mean':'group_mean_score','stage3_no_group_percentile':'stage3_no_group_percentile_score'}
obs={k:float(method_obs[k]['recall']) for k in score_map}
boot_stats={}
for name,diff in [('stage3_minus_stage1',obs['selected_stage3']-obs['stage1']),('stage3_minus_group_mean',obs['selected_stage3']-obs['group_mean']),('stage3_minus_without_percentile',obs['selected_stage3']-obs['stage3_no_group_percentile'])]:
 vals=boot[name].to_numpy();p=2*min((np.count_nonzero(vals>=0)+1)/(len(vals)+1),(np.count_nonzero(vals<=0)+1)/(len(vals)+1))
 boot_stats[name]={'observed':float(diff),'bootstrap_CI95':list(map(float,np.quantile(vals,[.025,.975]))),'bootstrap_sign_p_exploratory':float(min(1.,p))}
# Fast array-based within-structural-group score permutation; no pandas ops inside resample loop
G=[];FRAC=1000/4072
for f,d in pred.groupby('outer_fold'):
 d=d.reset_index(drop=True)
 groups=[g.index.to_numpy(dtype=int) for _,g in d.groupby('structural_group',sort=True)]
 n=len(d); k=min(n,max(1,int(np.floor(n*FRAC+.5))))
 # stable tie order using fixed id secondary key; x argsort stable after ordering by row-ID
 idorder=np.argsort(d.internal_row_id.to_numpy(),kind='stable')
 G.append({'n':n,'k':k,'y':d.target.to_numpy(dtype=int),'p':d.selected_stage3_score.to_numpy(dtype=float),'groups':groups,'idorder':idorder,'npositive':int(d.target.sum())})
rng=np.random.default_rng(20261023)
RPT=2000
null=np.zeros(RPT)
for rep in range(RPT):
 rr=0.
 for d in G:
  s=d['p'].copy()
  for ii in d['groups']:
   if len(ii)>1: s[ii]=s[ii][rng.permutation(len(ii))]
  io=d['idorder'];rank=io[np.argsort(-s[io],kind='stable')]
  rr+=d['y'][rank[:d['k']]].sum()/d['npositive']
 null[rep]=rr/len(G)
pd.DataFrame({'permuted_mean_recall':null}).to_csv(R/'V2_GROUP_COMPOSITION_PERMUTATION_NULL.csv',index=False)
nullstat={'observed_nested_selected_recall':obs['selected_stage3'],'null_mean':float(null.mean()),'null_ci95':list(map(float,np.quantile(null,[.025,.975]))),'p_one_sided_ge_observed':float((np.count_nonzero(null>=obs['selected_stage3'])+1)/(RPT+1)),'scope':'Exploratory within-validation structural-group permutation; preserves group composition and all per-group score multisets. Tests ranking alignment within group but does not identify linguistic causal contribution.'}
final=inner.groupby('candidate')[['recall','AP','AUC']].mean().reset_index().sort_values(['recall','AP','AUC','candidate'],ascending=[False,False,False,True],kind='stable')
final.to_csv(R/'V2_FINAL_INNER_GRID.csv',index=False)
champ=str(final.iloc[0].candidate)
lock={'study':'NEW_RESEARCH_V2_20261022','status':'FINAL_DEVELOPMENT_MODEL_CHOICE_LOCKED_BEFORE_NEW_NICO_SCORING','final_model':champ,'final_candidate_selection_source':'Only 20 development inner validation partitions, no NICO labels/scores or outer validation metrics','final_inner_candidate_means':final.to_dict('records'),'selected_outer_fold_models':select.loc[select.selected,['outer_fold','candidate']].to_dict('records'),'outer_results':method_obs,'paired_group_bootstrap':{'n_valid':len(boot),'unit':'cv_group','confidence_intervals_and_sign_p':boot_stats},'within_group_composition_null':nullstat,'interpretation_limits':['Exploratory, historically informed research; not prospectively preregistered.','Model on external NICO must be evaluated as retrospective, not blind.','Unlabeled NICO rows not verified negatives.','Group-mean baseline is a strong competitor: outer stage3-minus-group-mean CI spans zero.','Final candidate selected using many correlated inner folds from same corpus; outer CV used for assessment only.'],'source_hashes':{'V2_INNER_METRICS.csv':sh(R/'V2_INNER_METRICS.csv'),'V2_OUTER_PREDICTIONS.csv':sh(R/'V2_OUTER_PREDICTIONS.csv'),'V2_SPLIT_ASSIGNMENTS.csv':sh(R/'V2_SPLIT_ASSIGNMENTS.csv'),'code_run_nested_v2':sh(R/'run_nested_v2.py'),'code_this':sh(__file__)}}
(R/'V2_FINAL_CANDIDATE_LOCK_BEFORE_NEW_EXTERNAL.json').write_text(json.dumps(lock,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'champion':champ,'outer_means':method_obs,'bootstrap':boot_stats,'within_group_null':nullstat},indent=2))
