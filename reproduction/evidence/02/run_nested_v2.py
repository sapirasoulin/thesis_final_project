"""NEW research, nested cross-fit leakage-safe stage3 model selection (NOT historical replay).
Requires previously locked V1 protocol, canonical source/inner/outer assignments.
Only training-partition Text/Lema/Pos used when fitting TF-IDF; never fit to NICO.
"""
import csv, json, hashlib, os, time, sys, pathlib, collections
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'input'/'THESIS_NEW_RESEARCH_V1_20261021'))
from context_features import context

INPUT=ROOT/'input'/'THESIS_STAGE1_CANONICAL_INPUTS_20261020_180304'/'07_INTERNAL_ONLY_REVALIDATION_V1'
RAW=INPUT/'03_FEATURE_PREPROCESSING_LOCK'/'STAGE1_INTERNAL_LOCKED_WITH_LEMA_POS.csv'
INNER=INPUT/'02_SPLIT_LOCK'/'STAGE1_INNER_FOLD_ASSIGNMENTS_V2_BALANCED.csv'
OUTER=INPUT/'02_SPLIT_LOCK'/'STAGE1_OUTER_FOLD_ASSIGNMENTS_V2_BALANCED.csv'
MAN=INPUT/'05_UPSTREAM_SCORE_LOCK'/'05A_OUTER_UPSTREAM_SCORE_MANIFEST.json'
PROTOCOL=ROOT/'input'/'THESIS_NEW_RESEARCH_V1_20261021'/'PROTOCOL_LOCK_BEFORE_NEW_RESULTS.json'
OOS=ROOT/'input'/'THESIS_NEW_RESEARCH_V1_20261021'/'NEW_STAGE1_05A_SCORES.csv'

sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
raw=pd.read_csv(RAW,dtype={'internal_row_id':'string','cv_group':'string','structural_group':'string','source_row':'int64'}).fillna({'Text':'','Lema':'','Pos':''})
raw=raw.sort_values('internal_row_id').reset_index(drop=True)
ins=pd.read_csv(INNER,dtype={'internal_row_id':'string'})
out=pd.read_csv(OUTER,dtype={'internal_row_id':'string'})
m=json.loads(MAN.read_text(encoding='utf-8-sig'))
protocol=json.loads(PROTOCOL.read_text())
assert raw.shape[0]==1874 and ins.shape[0]==7496 and out.shape[0]==1874
assert raw.internal_row_id.is_unique and out.internal_row_id.is_unique
assert len(set(raw.internal_row_id)^set(out.internal_row_id))==0
assert len(set(raw.internal_row_id)-set(ins.internal_row_id))==0
assert (raw.groupby('cv_group').structural_group.nunique()<=1).all()
raw['outer_fold']=raw.internal_row_id.map(out.set_index('internal_row_id').outer_fold)
assert raw.outer_fold.notna().all()
for f in range(5):
 tr=raw[raw.outer_fold!=f];va=raw[raw.outer_fold==f]
 assert set(tr.cv_group).isdisjoint(set(va.cv_group))
 assert set(tr.text_sha256).isdisjoint(set(va.text_sha256))

FEATURES=['stage1_score']
for w in [1,2,4]: FEATURES += [f'ctx_prev_{w}',f'ctx_next_{w}',f'ctx_diff_prev_{w}',f'ctx_diff_next_{w}',f'ctx_mean_w{w}',f'ctx_max_w{w}']
FEATURES += ['ctx_group_percentile']
for q in [75,85,95]: FEATURES += [f'run_q{q}_{k}' for k in ['length','max','mean','position']]
assert len(FEATURES)==32
KF=1000/4072
CAND=['LR_C0.3','LR_C1','LR_C3','HGB_leaf7','HGB_leaf15']
assert set(CAND)==set('LR_C'+str(x).rstrip('0').rstrip('.') for x in []) or len(CAND)==5

def score_partition(training,validation):
  # Train exactly four TF-IDF vectorizers on training rows; preserve fixed feature order.
  XA=[];XB=[]
  for ch,col in [('text_word','Text'),('text_char','Text'),('lemma','Lema'),('pos','Pos')]:
    p={k:v for k,v in m['vectorizers'][ch].items() if k!='type'}
    p['ngram_range']=tuple(map(int,p['ngram_range'].split(',')))
    vec=TfidfVectorizer(**p)
    XA.append(vec.fit_transform(training[col].fillna('').astype(str).tolist()))
    XB.append(vec.transform(validation[col].fillna('').astype(str).tolist()))
  X=hstack(XA,format='csr');Y=hstack(XB,format='csr')
  model=LogisticRegression(C=1.,solver='liblinear',class_weight='balanced',max_iter=3000,random_state=20260828)
  model.fit(X,training.target.to_numpy(dtype=int))
  return model.predict_proba(Y)[:,list(model.classes_).index(1)],X.shape[1]

def crossfit_training(train,seed):
  # Three group-held-out fits on partition, save row IDs and group assignments.
  splitter=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=seed)
  yy=train.target.to_numpy(dtype=int); gg=train.cv_group.to_numpy(dtype=str)
  pred=np.full(len(train),np.nan);records=[]
  for inner_f,(ii,vv) in enumerate(splitter.split(np.zeros(len(train)),yy,gg)):
    a=train.iloc[ii];b=train.iloc[vv]
    assert set(a.cv_group).isdisjoint(set(b.cv_group)) and set(a.text_sha256).isdisjoint(set(b.text_sha256))
    if len(set(a.target))<2 or len(set(b.target))<2:raise RuntimeError('invalid stratified group split')
    p,nf=score_partition(a,b)
    pred[vv]=p
    for row in b.itertuples(): records.append({'internal_row_id':row.internal_row_id,'inner_crossfit_fold':inner_f,'cv_group':row.cv_group,'target':int(row.target),'feature_count':nf})
  assert np.isfinite(pred).all() and len(records)==len(train)
  return pred, records

def design(part,score,thresholds):
  rows=part[['internal_row_id','structural_group','source_row']].to_dict('records')
  spec={'stage3':{'feature_columns':FEATURES},'run':{'frozen_thresholds':{str(v/100):float(t) for v,t in zip((75,85,95),thresholds)}}}
  return context(np.asarray(score),rows,spec)

def model_new(name):
  if name.startswith('LR_'):
    return LogisticRegression(solver='liblinear',C=float(name[4:].replace('C','')),class_weight='balanced',max_iter=3000,random_state=20260828)
  return HistGradientBoostingClassifier(learning_rate=.05,max_iter=200,max_leaf_nodes=int(name.replace('HGB_leaf','')),l2_regularization=1.,random_state=20260828)

def top_recall(ids,y,scores):
  ids=np.asarray(ids,dtype=str);s=np.asarray(scores,dtype=float);y=np.asarray(y,dtype=int)
  k=max(1,min(len(y),int(np.floor(len(y)*KF+.5))))
  rank=np.lexsort((ids,-s));return int(y[rank[:k]].sum())/int(y.sum()),k,int(y[rank[:k]].sum())

def controls(df,values):
  # group mean and position are separate, pre-locked diagnostics.
  means=df.groupby('structural_group',sort=False).apply(lambda x:float(np.mean(values[x.index.to_numpy()])),include_groups=False)
  pos=np.zeros(len(df))
  for _,gg in df.groupby('structural_group'):
    ii=sorted(gg.index,key=lambda i:(int(df.loc[i,'source_row']),df.loc[i,'internal_row_id']))
    for j,i in enumerate(ii):pos[i]=(j+1)/len(ii)
  return np.array([means[g] for g in df.structural_group]),pos

result=[];fold_records=[];split_records=[];inner_pred_records=[]
for outer_f in ([int(sys.argv[1])] if len(sys.argv)>1 else range(5)):
  fit=raw[raw.outer_fold!=outer_f].copy().reset_index(drop=True)
  val=raw[raw.outer_fold==outer_f].copy().reset_index(drop=True)
  assignments=ins[ins.outer_fold==outer_f][['internal_row_id','inner_validation_fold']]
  fit=fit.merge(assignments,on='internal_row_id',how='left',validate='one_to_one')
  assert fit.inner_validation_fold.notna().all() and fit.shape[0]==len(assignments)
  print(f'OUTER={outer_f} start inner nested stage1',flush=True)
  for j in range(4):
    a=fit[fit.inner_validation_fold!=j].drop(columns=['inner_validation_fold']).reset_index(drop=True)
    b=fit[fit.inner_validation_fold==j].drop(columns=['inner_validation_fold']).reset_index(drop=True)
    assert len(a)>0 and len(b)>0
    assert set(a.cv_group).isdisjoint(set(b.cv_group)) and set(a.text_sha256).isdisjoint(set(b.text_sha256))
    # Distinct NEW group-cv seed per nested fold, based on previously locked V1 base seed.
    seed=20261021+100*outer_f+j
    cs,splits=crossfit_training(a,seed)
    vs,vfeat=score_partition(a,b)
    th=np.quantile(cs,[.75,.85,.95]);XA=design(a,cs,th);XB=design(b,vs,th)
    assert XA.shape==(len(a),32) and XB.shape==(len(b),32)
    for d in splits:split_records.append({'outer_fold':outer_f,'stage3_inner_fold':j,**d,'seed':seed})
    for k,c in enumerate(CAND):
      mdl=model_new(c);mdl.fit(XA,a.target.to_numpy(dtype=int));p=mdl.predict_proba(XB)[:,1]
      r,kval,h=top_recall(b.internal_row_id,b.target,p)
      record={'outer_fold':outer_f,'stage3_inner_fold':j,'candidate':c,'train_rows':len(a),'validation_rows':len(b),'validation_positives':int(b.target.sum()),'k':kval,'hits':h,'recall':r,'AP':average_precision_score(b.target,p),'AUC':roc_auc_score(b.target,p),'source_stage1_train_features':vfeat,'crossfit_seed':seed}
      result.append(record)
      for row,pred in zip(b.itertuples(),p):inner_pred_records.append({'outer_fold':outer_f,'stage3_inner_fold':j,'candidate':c,'internal_row_id':row.internal_row_id,'target':row.target,'score':format(float(pred),'.17g')})
    print(f'  INNER={j} n_train={len(a)} n_val={len(b)} model_candidates=5',flush=True)
  # NEW candidate selection only on inner folds of this outer training partition.
  metrics=pd.DataFrame([r for r in result if r['outer_fold']==outer_f])
  avg=metrics.groupby('candidate')[['recall','AP','AUC']].mean().reset_index()
  # Explicit tie-breaking mean Recall > AP > AUC > lexicographic name.
  avg=avg.sort_values(['recall','AP','AUC','candidate'],ascending=[False,False,False,True],kind='stable')
  win=avg.iloc[0]['candidate']
  for rec in avg.to_dict('records'):fold_records.append({'outer_fold':outer_f,'selected':rec['candidate']==win,**rec})
  print(f'OUTER={outer_f} chosen {win} mean inner recall={avg.iloc[0]["recall"]:.5f}',flush=True)

  # Use V1 new full outer-fit and newly crossfitted Stage1 scores, not historical 05A.
  scores=pd.read_csv(OOS,dtype={'internal_row_id':'string'})
  ss=scores[scores.outer_fold==outer_f]
  atr=fit.drop(columns=['inner_validation_fold']).merge(ss[ss.role=='outer_train_crossfitted'][['internal_row_id','stage1_score']],on='internal_row_id',validate='one_to_one')
  av=val.merge(ss[ss.role=='outer_validation'][['internal_row_id','stage1_score']],on='internal_row_id',validate='one_to_one')
  assert len(atr)==len(fit) and len(av)==len(val)
  th=np.quantile(atr.stage1_score,[.75,.85,.95]);xt=design(atr,atr.stage1_score.to_numpy(),th);xv=design(av,av.stage1_score.to_numpy(),th)
  selected=model_new(win).fit(xt,atr.target.to_numpy(dtype=int))
  pred=selected.predict_proba(xv)[:,1];s1=av.stage1_score.to_numpy();gm,pos=controls(av,s1)
  # Predeclared 19+12 feature ablation removing only group-relative percentile.
  X_minus=np.delete(xt,19,axis=1);V_minus=np.delete(xv,19,axis=1)
  abl=model_new(win).fit(X_minus,atr.target.to_numpy(dtype=int)).predict_proba(V_minus)[:,1]
  for nm,p in [('selected_stage3',pred),('stage1',s1),('group_mean',gm),('late_position',pos),('early_position',-pos),('stage3_no_group_percentile',abl)]:
    r,k,h=top_recall(av.internal_row_id,av.target,p)
    row={'outer_fold':outer_f,'candidate':win,'method':nm,'n':len(av),'positives':int(av.target.sum()),'k':k,'hits':h,'recall':r,'AP':average_precision_score(av.target,p),'AUC':roc_auc_score(av.target,p)}
    if nm=='selected_stage3':
      sel=row
    fold_records.append(row)
    for rr,sc in zip(av.itertuples(),p):
      pass
  # Explicit record outer predictions with all six scores, no historical outcome used in choice.
  dest=ROOT/f'OUTER_PRED_FOLD_{outer_f}.csv'
  pd.DataFrame({'internal_row_id':av.internal_row_id,'outer_fold':outer_f,'target':av.target,'cv_group':av.cv_group,'structural_group':av.structural_group,'stage1_score':s1,'selected_stage3_score':pred,'group_mean_score':gm,'late_position_score':pos,'early_position_score':-pos,'stage3_no_group_percentile_score':abl}).to_csv(dest,index=False)
  pd.DataFrame(result).to_csv(ROOT/f'INNER_CANDIDATE_METRICS_FOLD_{outer_f}.csv',index=False)
  pd.DataFrame([r for r in fold_records if 'selected' in r]).to_csv(ROOT/f'CANDIDATE_SELECTION_FOLD_{outer_f}.csv',index=False)
  pd.DataFrame([r for r in fold_records if 'method' in r]).to_csv(ROOT/f'OUTER_METRICS_FOLD_{outer_f}.csv',index=False)
  pd.DataFrame(split_records).to_csv(ROOT/f'STAGE1_SPLITS_FOLD_{outer_f}.csv',index=False)
  pd.DataFrame(inner_pred_records).to_csv(ROOT/f'INNER_PRED_FOLD_{outer_f}.csv',index=False)
  print(f'OUTER={outer_f} heldout selected recall={sel["recall"]:.5f} AP={sel["AP"]:.5f}',flush=True)
  pd.DataFrame(result).to_csv(ROOT/'INNER_CANDIDATE_METRICS.csv',index=False)
  pd.DataFrame(fold_records).to_csv(ROOT/'MODEL_SELECTION_AND_OUTER_METRICS_WORKING.csv',index=False)

pd.DataFrame(result).to_csv(ROOT/'INNER_CANDIDATE_METRICS.csv',index=False)
pd.DataFrame([r for r in fold_records if 'selected' in r]).to_csv(ROOT/'CANDIDATE_INNER_SELECTION.csv',index=False)
pd.DataFrame([r for r in fold_records if 'method' in r]).to_csv(ROOT/'SELECTED_OUTER_METRICS.csv',index=False)
pd.DataFrame(split_records).to_csv(ROOT/'NEW_NESTED_STAGE1_CROSSFIT_SPLITS.csv',index=False)
pd.DataFrame(inner_pred_records).to_csv(ROOT/'INNER_VALIDATION_PREDICTIONS.csv',index=False)
pd.concat([pd.read_csv(ROOT/f'OUTER_PRED_FOLD_{j}.csv') for j in ([int(sys.argv[1])] if len(sys.argv)>1 else range(5))]).to_csv(ROOT/'SELECTED_OUTER_PREDICTIONS.csv',index=False)
met=pd.DataFrame([r for r in fold_records if 'method' in r]);summary=met.groupby('method')[['recall','AP','AUC']].mean().to_dict('index')
manifest={'study':'NEW_RESEARCH_V2_NOT_HISTORICAL_RECONSTRUCTION','note':'Protocol was declared prior to NEW V1 result generation but external benchmark was known; treat nested analysis as retrospective. Seeds for inner-nested stage1 are implementation choices written in this script prior to executing this V2 run.','data_sha256':sha(RAW),'inner_stage3_folds_sha256':sha(INNER),'outer_folds_sha256':sha(OUTER),'stage1_v1_new_scores_sha256':sha(OOS),'protocol_v1_sha256':sha(PROTOCOL),'candidates':CAND,'selection_order':['mean_recall_desc','mean_AP_desc','mean_AUC_desc','candidate_name_asc'],'inner_retraining_split_seed':'20261021 + 100*outer_fold + inner_stage3_fold','outer_folds':5,'inner_cv_folds_per_outer':4,'new_grouped_stage1_crossfit_retraining_runs':60,'inner_candidate_evaluations':100,'summary':summary,'selected_candidates':pd.DataFrame([r for r in fold_records if r.get('selected',False)]).to_dict('records'),'code_sha256':sha(__file__),'sklearn_version':__import__('sklearn').__version__}
(ROOT/'V2_RUN_MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print('V2 NESTED FINISHED',json.dumps({'selected':manifest['selected_candidates'],'summary':summary},indent=2),flush=True)
