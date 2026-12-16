"""Three source-composition retrainings of V2 Stage1 and fixed LR_C3 Stage3 on NICO.
Explicitly retrospective. Uses ORIGINAL archived sklearn TF-IDF pipeline and Context function.
The model is NOT re-tuned within each arm; LR_C3 is reused from mixed model.
"""
import os
import sys, json, pathlib
from collections import defaultdict
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
R=pathlib.Path(os.environ.get('THESIS_V2_DIR', '/mnt/data/_source_v2'));OUT=pathlib.Path(os.environ.get('THESIS_RESULTS_DIR', '/mnt/data/THESIS_SUPERVISOR_RESULTS'));OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(R/'input'/'THESIS_NEW_RESEARCH_V1_20261021'))
from new_stage1_crossfit import model_predict
from context_features import context
m=json.loads(list(R.glob('**/05A_OUTER_UPSTREAM_SCORE_MANIFEST.json'))[0].read_text(encoding='utf-8-sig'))
raw=pd.read_csv(list(R.glob('**/STAGE1_INTERNAL_LOCKED_WITH_LEMA_POS.csv'))[0]).fillna({'Text':'','Lema':'','Pos':''}).sort_values('internal_row_id').reset_index(drop=True)
nico=pd.read_csv(R/'input/NICO_CANONICAL_LABEL_FREE_TEXT_LEMA_POS.csv').fillna({'Text':'','Lema':'','Pos':''})
assert len(raw)==1874 and len(nico)==4072
lab=pd.read_csv(list(R.glob('**/FINAL_EXTERNAL_LABELS_ONLY.csv'))[0],dtype={'internal_row_id':str})
archive=pd.read_csv(R/'V2_NICO_PREDICTIONS_BEFORE_LABELS.csv')
feat=['stage1_score']
for w in (1,2,4):feat += [f'ctx_prev_{w}',f'ctx_next_{w}',f'ctx_diff_prev_{w}',f'ctx_diff_next_{w}',f'ctx_mean_w{w}',f'ctx_max_w{w}']
feat+=['ctx_group_percentile']
for q in (75,85,95):feat.extend([f'run_q{q}_{stat}' for stat in ('length','max','mean','position')])
assert len(feat)==32
arms={'combined':raw,'life_only':raw[raw.source_dataset.isin(['josephus_life','nicolaus_life'])],'apion_only':raw[raw.source_dataset=='against_apion']}
ps=[];results=[];arm_metadata=[]
for name,table in arms.items():
 t=table.sort_values('internal_row_id').reset_index(drop=True);y=t.target.to_numpy(dtype=int);gr=t.cv_group.astype(str).to_numpy()
 print('Starting',name,len(t),'positive',sum(y),'groups',len(set(gr)),flush=True)
 cv=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=20261021)
 oof=np.full(len(t),np.nan);fl=[]
 for i,(tr,va) in enumerate(cv.split(np.zeros(len(t)),y,gr)):
  assert len(set(t.iloc[tr].cv_group)&set(t.iloc[va].cv_group))==0
  assert len(set(t.iloc[tr].text_sha256)&set(t.iloc[va].text_sha256))==0
  if len(set(y[tr]))<2 or len(set(y[va]))<2:raise ValueError(f'{name} invalid 3fold {i}: train+val must both contain classes')
  p,nf=model_predict(t.iloc[tr].to_dict('records'),t.iloc[va].to_dict('records'),m)
  oof[va]=p;fl.append({'fold':i,'val_n':len(va),'val_positive':int(y[va].sum()),'fit_features':nf})
 assert np.isfinite(oof).all()
 external,feature_count=model_predict(t.to_dict('records'),nico.to_dict('records'),m)
 thresholds=np.quantile(oof,[.75,.85,.95]);spec={'stage3':{'feature_columns':feat},'run':{'frozen_thresholds':{str(q/100):float(s) for q,s in zip((75,85,95),thresholds)}}}
 xt=context(oof,t.to_dict('records'),spec);xe=context(external,nico.to_dict('records'),spec)
 model=LogisticRegression(C=3,solver='liblinear',class_weight='balanced',max_iter=3000,random_state=20260828).fit(xt,y)
 stage3=model.predict_proba(xe)[:,1]
 gm=pd.DataFrame({'structural_group':nico.structural_group,'score':external}).groupby('structural_group').score.transform('mean').to_numpy()
 ps.append(pd.DataFrame({'internal_row_id':nico.internal_row_id,'arm':name,'stage1_score':external,'stage3_score':stage3,'group_mean_score':gm}))
 if name=='combined':
  delta_s1=np.max(np.abs(external-archive.new_stage1_score.to_numpy()))
  delta_s3=np.max(np.abs(stage3-archive.new_stage3_score.to_numpy()))
  print('COMBINED vs stored Stage1/Stage3 max abs deltas',delta_s1,delta_s3,flush=True)
  original_oof=pd.read_csv(R/'V2_FULL_DEVELOPMENT_STAGE1_OOF.csv')
  original_oof=original_oof.set_index('internal_row_id').loc[t.internal_row_id]
  d_oof=np.max(np.abs(oof-original_oof.new_full_development_stage1_oof.to_numpy()))
  print('COMBINED vs original OOF max abs delta',d_oof,'train quantiles',thresholds,flush=True)
  print('candidate first 10 delta', (stage3-archive.new_stage3_score.to_numpy())[:10],flush=True)
  assert delta_s1<1e-9 and d_oof<1e-9, 'Stage1 scores differ from V2' 
 arm_metadata.append({'arm':name,'train_n':len(t),'train_positive':int(y.sum()),'num_groups':len(set(gr)),'full_stage1_features':feature_count,'thresholds':thresholds.tolist(),'crossfit':fl})
 (OUT/f'NICO_SCORES_{name}_LABEL_FREE.csv').write_text(ps[-1].to_csv(index=False),encoding='utf-8')
 # Retrospective known-positive counts
 dd=ps[-1].merge(lab,on='internal_row_id',validate='one_to_one').merge(nico[['internal_row_id','structural_group']],on='internal_row_id',validate='one_to_one');assert int(dd.target.sum())==359
 for method,col in [('AffinityModel','stage1_score'),('CandidateRanker','stage3_score'),('Group mean','group_mean_score')]:
  dd=dd.sort_values([col,'internal_row_id'],ascending=[False,True],kind='stable')
  for k in [100,500,1000,1500,2000]:
   top=dd.iloc[:k];results.append({'training_arm':name,'method':method,'K':k,'hits':int(top.target.sum()),'positive_groups':top.loc[top.target==1,'structural_group'].nunique()})
 print('Completed',name, 'Top1000:', [(x['method'],x['hits']) for x in results if x['training_arm']==name and x['K']==1000],flush=True)
pd.DataFrame(results).to_csv(OUT/'NICO_THREE_TRAINING_ARMS_TOPK.csv',index=False,encoding='utf-8-sig')
(OUT/'NICO_THREE_TRAINING_ARMS_META.json').write_text(json.dumps({'status':'new retrospective source-composition comparison; each arm fixes Stage3 LR_C3 selected on combined model; not independent nested tuning','arms':arm_metadata},ensure_ascii=False,indent=2),encoding='utf-8')
print('FINISHED THREE ARMS',flush=True)
