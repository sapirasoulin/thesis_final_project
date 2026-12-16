"""New SAME-SOURCE Against Apion group-held-out diagnostic.
Uses source-specific positive and negative labels, fixed C=3 from previously locked V2 selection.
No fresh hyperparameter tuning on these same-source test folds. Retrospective robustness check.
"""
import sys,json,pathlib,hashlib,collections
import numpy as np,pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.linear_model import LogisticRegression
ROOT=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'input'/'THESIS_NEW_RESEARCH_V1_20261021'))
from context_features import context
from new_stage1_crossfit import model_predict
T=ROOT/'input'/'THESIS_STAGE1_CANONICAL_INPUTS_20261020_180304'/'07_INTERNAL_ONLY_REVALIDATION_V1'
raw=pd.read_csv(T/'03_FEATURE_PREPROCESSING_LOCK'/'STAGE1_INTERNAL_LOCKED_WITH_LEMA_POS.csv').fillna({'Text':'','Lema':'','Pos':''})
raw=raw.loc[raw.source_dataset=='against_apion'].sort_values('internal_row_id').reset_index(drop=True)
assert len(raw)==862 and int(raw.target.sum())==208 and raw.cv_group.nunique()==71
m=json.loads((T/'05_UPSTREAM_SCORE_LOCK'/'05A_OUTER_UPSTREAM_SCORE_MANIFEST.json').read_text(encoding='utf-8-sig'))
LOCK=json.loads((ROOT/'V2_FINAL_CANDIDATE_LOCK_BEFORE_NEW_EXTERNAL.json').read_text())
assert LOCK['final_model']=='LR_C3'
FEATURES=['stage1_score']
for w in (1,2,4):FEATURES.extend([f'ctx_prev_{w}',f'ctx_next_{w}',f'ctx_diff_prev_{w}',f'ctx_diff_next_{w}',f'ctx_mean_w{w}',f'ctx_max_w{w}'])
FEATURES+=['ctx_group_percentile']
for q in (75,85,95):FEATURES.extend([f'run_q{q}_{k}' for k in ('length','max','mean','position')])
FRAC=1000/4072

def design(df,score,thresholds):
 p={'stage3':{'feature_columns':FEATURES},'run':{'frozen_thresholds':{str(q/100):float(t) for q,t in zip((75,85,95),thresholds)}}}
 return context(np.asarray(score),df.to_dict('records'),p)

def recall(d,col):
 k=max(1,min(len(d),int(np.floor(len(d)*FRAC+.5))))
 z=d.sort_values([col,'internal_row_id'],ascending=[False,True],kind='stable');return int(z.target.iloc[:k].sum())/int(z.target.sum()),k,int(z.target.iloc[:k].sum())

cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=20261026)
folds=[];rows=[];crossfit_assign=[]
for fold,(ii,vv) in enumerate(cv.split(np.zeros(len(raw)),raw.target,raw.cv_group)):
 a=raw.iloc[ii].reset_index(drop=True);b=raw.iloc[vv].reset_index(drop=True)
 assert set(a.cv_group).isdisjoint(b.cv_group) and set(a.text_sha256).isdisjoint(b.text_sha256)
 assert set(a.target)==set(b.target)=={0,1}
 pval,nf=model_predict(a.to_dict('records'),b.to_dict('records'),m)
 s1=np.full(len(a),np.nan)
 cv2=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=20261027+fold)
 for j,(jj,kk) in enumerate(cv2.split(np.zeros(len(a)),a.target,a.cv_group)):
  t=a.iloc[jj];v=a.iloc[kk]
  assert set(t.cv_group).isdisjoint(v.cv_group) and set(t.text_sha256).isdisjoint(v.text_sha256)
  assert set(t.target)==set(v.target)=={0,1}
  p,_=model_predict(t.to_dict('records'),v.to_dict('records'),m)
  s1[kk]=p
  for r in v.itertuples():crossfit_assign.append({'outer_fold':fold,'stage1_crossfit_fold':j,'internal_row_id':r.internal_row_id,'cv_group':r.cv_group,'target':int(r.target)})
 assert np.isfinite(s1).all()
 th=np.quantile(s1,[.75,.85,.95]);ta=design(a,s1,th);tb=design(b,pval,th)
 mdl=LogisticRegression(C=3,solver='liblinear',class_weight='balanced',max_iter=3000,random_state=20260828).fit(ta,a.target)
 score=mdl.predict_proba(tb)[:,1]
 out=b[['internal_row_id','cv_group','structural_group','source_row','target']].copy();out['fold']=fold;out['stage1']=pval;out['stage3']=score
 out['group_mean']=out.groupby('structural_group').stage1.transform('mean')
 out['late_position']=0.
 for _,g in out.groupby('structural_group'):
  ix=sorted(g.index,key=lambda i:(float(out.at[i,'source_row']),out.at[i,'internal_row_id']))
  for j,i in enumerate(ix):out.at[i,'late_position']=(j+1)/len(ix)
 out['early_position']=-out.late_position
 for col in ('stage1','stage3','group_mean','late_position','early_position'):
  rr,k,h=recall(out,col);folds.append({'fold':fold,'method':col,'validation_rows':len(b),'validation_positives':int(b.target.sum()),'k':k,'hits':h,'recall':rr,'AP':average_precision_score(out.target,out[col]),'AUC':roc_auc_score(out.target,out[col])})
 rows.append(out)
 print('Same-source Apion fold',fold,'val',len(b),'positive',int(b.target.sum()),'stage3 recall',folds[-4]['recall'],flush=True)
allpred=pd.concat(rows,ignore_index=True);allmet=pd.DataFrame(folds)
assert allpred.shape[0]==862 and allpred.internal_row_id.is_unique
assert allpred.groupby('cv_group').fold.nunique().eq(1).all()
allpred.to_csv(ROOT/'V2_APION_SAME_SOURCE_OOF.csv',index=False)
allmet.to_csv(ROOT/'V2_APION_SAME_SOURCE_FOLD_METRICS.csv',index=False)
pd.DataFrame(crossfit_assign).to_csv(ROOT/'V2_APION_SAME_SOURCE_STAGE1_SPLITS.csv',index=False)
report={'study':'NEW_RETROSPECTIVE_WITHIN_AGAINST_APION_DIAGNOSTIC','samples':862,'positive':208,'negative':654,'groups':71,'folds':5,'outer_seed':20261026,'inner_stage1_split_seed':'20261027+outer_fold','stage3_C':3,'fixed_from_prior_V2_inner_selection':True,'mean_fold_metrics':allmet.groupby('method')[['recall','AP','AUC']].mean().to_dict('index'),'note':'Same-source diagnostic removes three-source identity as an explanatory shortcut, but does not prove linguistic causality; no independent annotation audit; not external blind evaluation.'}
(ROOT/'V2_APION_SAME_SOURCE_RESULTS.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2),flush=True)
