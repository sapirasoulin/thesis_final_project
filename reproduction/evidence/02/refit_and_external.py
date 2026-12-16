"""New full-data Stage1 OOF + full-data Stage3 -> retrospective NICO. Uses locked V2 model choice.
No NICO labels or archived scores are read before all predictions have been persisted.
"""
from pathlib import Path
import pandas as pd,numpy as np,json,hashlib,sys,sklearn,platform
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
R=Path(__file__).resolve().parent
S=R/'input'/'THESIS_NEW_RESEARCH_V1_20261021'
sys.path.insert(0,str(S))
from new_stage1_crossfit import model_predict
from context_features import context
T=R/'input'/'THESIS_STAGE1_CANONICAL_INPUTS_20261020_180304'/'07_INTERNAL_ONLY_REVALIDATION_V1'
RAW=T/'03_FEATURE_PREPROCESSING_LOCK'/'STAGE1_INTERNAL_LOCKED_WITH_LEMA_POS.csv'
MAN=T/'05_UPSTREAM_SCORE_LOCK'/'05A_OUTER_UPSTREAM_SCORE_MANIFEST.json'
NICO=R/'input'/'NICO_CANONICAL_LABEL_FREE_TEXT_LEMA_POS.csv'
E=R/'input'/'THESIS_STAGE2_STAGE3_EVIDENCE_20261020_230447'/'08_INTERNAL_VAL_OPTIMIZATION_V2'/'12_FINAL_RESULTS_CLOSURE'/'FINAL_EXTERNAL_LABELS_ONLY.csv'
LOCK=R/'V2_FINAL_CANDIDATE_LOCK_BEFORE_NEW_EXTERNAL.json'
sh=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
lock=json.loads(LOCK.read_text());assert lock['final_model']=='LR_C3'
modelparams=json.loads(MAN.read_text(encoding='utf-8-sig'))
raw=pd.read_csv(RAW).fillna({'Text':'','Lema':'','Pos':''}).sort_values('internal_row_id').reset_index(drop=True)
ext=pd.read_csv(NICO).fillna({'Text':'','Lema':'','Pos':''})
assert len(raw)==1874 and len(ext)==4072 and raw.internal_row_id.is_unique and ext.internal_row_id.is_unique
# No labels or previous predictions available to fitting/scoring routine.
base_rows=raw.to_dict('records');ext_rows=ext.to_dict('records')
seed=20261021
sgkf=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=seed)
oof=np.full(len(raw),np.nan);splits=[];channels=[]
for f,(train_ids,val_ids) in enumerate(sgkf.split(np.zeros(len(raw)),raw.target,raw.cv_group)):
 train=raw.iloc[train_ids].copy();val=raw.iloc[val_ids].copy()
 assert set(train.cv_group).isdisjoint(val.cv_group) and set(train.text_sha256).isdisjoint(val.text_sha256)
 assert set(train.target)=={0,1} and set(val.target)=={0,1}
 p,d=model_predict(train.to_dict('records'),val.to_dict('records'),modelparams)
 oof[val_ids]=p
 for q in val.itertuples(): splits.append({'internal_row_id':q.internal_row_id,'crossfit_fold':f,'cv_group':q.cv_group,'target':int(q.target),'model_features':d})
 print('full-development Stage1 crossfit',f,len(train),len(val),d,flush=True)
assert np.isfinite(oof).all() and len(splits)==1874
ext1,featcount=model_predict(base_rows,ext_rows,modelparams)
print('full-development Stage1 model external features',featcount,flush=True)
# Train Stage3 on new full-data crossfit only. All context thresholds fitted on these development predictions.
features=['stage1_score']
for w in (1,2,4):features.extend([f'ctx_prev_{w}',f'ctx_next_{w}',f'ctx_diff_prev_{w}',f'ctx_diff_next_{w}',f'ctx_mean_w{w}',f'ctx_max_w{w}'])
features+=['ctx_group_percentile']
for q in (75,85,95):features += [f'run_q{q}_{k}' for k in ('length','max','mean','position')]
assert len(features)==32
thresholds=np.quantile(oof,[.75,.85,.95])
spec={'stage3':{'feature_columns':features},'run':{'frozen_thresholds':{str(q/100):float(t) for q,t in zip((75,85,95),thresholds)}}}
xtr=context(oof,base_rows,spec);xext=context(ext1,ext_rows,spec)
mdl=LogisticRegression(C=3.,solver='liblinear',class_weight='balanced',max_iter=3000,random_state=20260828).fit(xtr,raw.target.to_numpy(dtype=int))
ex3=mdl.predict_proba(xext)[:,1]
assert np.isfinite(ex3).all()
# Persist label-free predictions BEFORE any evaluation labels are loaded.
outputs=pd.DataFrame({'internal_row_id':ext.internal_row_id,'structural_group':ext.structural_group,'source_row':ext.source_row,'new_stage1_score':ext1,'new_stage3_score':ex3})
outputs.to_csv(R/'V2_NICO_PREDICTIONS_BEFORE_LABELS.csv',index=False)
pd.DataFrame({'internal_row_id':raw.internal_row_id,'target':raw.target,'cv_group':raw.cv_group,'new_full_development_stage1_oof':oof}).to_csv(R/'V2_FULL_DEVELOPMENT_STAGE1_OOF.csv',index=False)
pd.DataFrame(splits).to_csv(R/'V2_FULL_DEVELOPMENT_CROSSFIT_ASSIGNMENTS.csv',index=False)
training_manifest={'model_locked_sha256':sh(LOCK),'NICO_input_sha256':sh(NICO),'internal_data_sha256':sh(RAW),'final_crossfit_seed':seed,'final_crossfit_groups':'cv_group','final_crossfit_folds':3,'final_stage1_full_feature_count':int(featcount),'final_stage3_model':'LR_C3','stage3_feature_count':32,'training_quantiles':list(map(float,thresholds)),'external_labels_opened_before_predict':False,'historical_scores_used_as_features':False,'new_external_prediction_sha256':sh(R/'V2_NICO_PREDICTIONS_BEFORE_LABELS.csv'),'versions':{'python':platform.python_version(),'sklearn':sklearn.__version__},'code_sha256':sh(__file__),'labeling':'Retrospective evaluation; NICO was seen historically, not blind.'}
(R/'V2_FINAL_REFIT_MANIFEST_BEFORE_LABELS.json').write_text(json.dumps(training_manifest,indent=2),encoding='utf-8')
print('LABEL-FREE PREDICTIONS SAVED; NOW EVALUATING AGAINST PARTIAL KNOWN MATCHES',flush=True)
labels=pd.read_csv(E,dtype={'internal_row_id':str})
assert labels.internal_row_id.is_unique and set(labels.internal_row_id)==set(outputs.internal_row_id)
d=outputs.merge(labels,on='internal_row_id',validate='one_to_one')
assert int(d.target.sum())==359
# Baselines are label-free score constructions; score directions set a priori.
mean=d.groupby('structural_group').new_stage1_score.mean()
d['new_group_mean']=d.structural_group.map(mean)
pos=np.zeros(len(d),dtype=float)
for _,g in d.groupby('structural_group'):
 ii=sorted(g.index,key=lambda i:(int(d.at[i,'source_row']),d.at[i,'internal_row_id']))
 for j,i in enumerate(ii):pos[i]=(j+1)/len(ii)
d['late_position']=pos
d['early_position']=-pos
metrics={}
for method,col in [('New_Stage3','new_stage3_score'),('New_Stage1','new_stage1_score'),('Group_Mean','new_group_mean'),('Late_Position','late_position'),('Early_Position','early_position')]:
 ds=d.sort_values([col,'internal_row_id'],ascending=[False,True],kind='stable')
 metrics[method]={f'Top{K}':int(ds.target.iloc[:K].sum()) for K in [100,500,1000,1500,2000]}
 metrics[method]['RecallTop1000']=metrics[method]['Top1000']/359
 rank=ds[['internal_row_id',col]].copy();rank['method']=method;rank['rank']=np.arange(1,len(rank)+1)
 rank.to_csv(R/f'V2_NICO_RANKING_{method}.csv',index=False)
comparison={'status':'NEWLY_TRAINED_RETROSPECTIVE_NICO_NOT_BLIND','metrics_known_matches':metrics,'NICO_N':4072,'known_matches':359,'unknown_not_assumed_negative':3713,'expected_random_known_matches_top1000':359*1000/4072,'label_files_sha256':sh(E),'final_refit_manifest_sha256':sh(R/'V2_FINAL_REFIT_MANIFEST_BEFORE_LABELS.json')}
(R/'V2_NICO_RETROSPECTIVE_METRICS.json').write_text(json.dumps(comparison,indent=2),encoding='utf-8')
print(json.dumps(comparison,indent=2),flush=True)
