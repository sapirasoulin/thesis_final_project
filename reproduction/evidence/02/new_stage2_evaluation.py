"""Independent Stage2 (reviewed_category 1 vs 3) Greek grouped CV, retrospective new run.
Prespecified fixed LR C=1, four representations compared on identical new 5-fold groups;
no NICO data or old output values used for fit. Ancillary scientific validation, not Stage3 feature.
"""
from pathlib import Path
import pandas as pd,numpy as np,json,hashlib,sklearn
from scipy.sparse import hstack
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
R=Path(__file__).resolve().parent
T=R/'input'/'THESIS_STAGE2_STAGE3_EVIDENCE_20261020_230447'/'07_INTERNAL_ONLY_REVALIDATION_V1'/'03_FEATURE_PREPROCESSING_LOCK'/'STAGE2_INTERNAL_LOCKED_WITH_LEMA_POS.csv'
M=R/'input'/'THESIS_STAGE1_CANONICAL_INPUTS_20261020_180304'/'07_INTERNAL_ONLY_REVALIDATION_V1'/'05_UPSTREAM_SCORE_LOCK'/'05A_OUTER_UPSTREAM_SCORE_MANIFEST.json'
d=pd.read_csv(T).fillna({'Text':'','Lema':'','Pos':''}).sort_values('internal_row_id').reset_index(drop=True)
m=json.loads(M.read_text(encoding='utf-8-sig'))
assert len(d)==795 and set(d.reviewed_category)=={1,3} and set(d.target)=={0,1}
assert ((d.reviewed_category==3)==(d.target==1)).all()
assert d.structural_group.nunique()==d.cv_group.nunique()==71
conditions={'TEXT':['text_word','text_char'],'LEMMA':['lemma'],'POS':['pos'],'FULL':['text_word','text_char','lemma','pos']}
channels={'text_word':'Text','text_char':'Text','lemma':'Lema','pos':'Pos'}
seed=20261024
cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed)
rows=[];metrics=[];assign=[]
for j,(i,v) in enumerate(cv.split(np.zeros(len(d)),d.target,d.cv_group)):
 a=d.iloc[i];b=d.iloc[v]
 assert set(a.cv_group).isdisjoint(set(b.cv_group)) and set(a.text_sha256).isdisjoint(set(b.text_sha256))
 assert set(a.target)==set(b.target)=={0,1}
 for rr in b.itertuples(): assign.append({'internal_row_id':rr.internal_row_id,'outer_fold':j,'structural_group':rr.structural_group,'cv_group':rr.cv_group,'target':int(rr.target),'reviewed_category':int(rr.reviewed_category)})
 train={};valid={}
 for ch,col in channels.items():
  params={k:v for k,v in m['vectorizers'][ch].items() if k!='type'};params['ngram_range']=tuple(map(int,params['ngram_range'].split(',')))
  vec=TfidfVectorizer(**params)
  train[ch]=vec.fit_transform(a[col].astype(str))
  valid[ch]=vec.transform(b[col].astype(str))
 for label,selected in conditions.items():
  xa=hstack([train[ch] for ch in selected],format='csr');xb=hstack([valid[ch] for ch in selected],format='csr')
  model=LogisticRegression(solver='liblinear',C=1,class_weight='balanced',max_iter=3000,random_state=20260828).fit(xa,a.target)
  scores=model.predict_proba(xb)[:,list(model.classes_).index(1)]
  metrics.append({'fold':j,'representation':label,'train_rows':len(a),'validation_rows':len(b),'train_positives':int(a.target.sum()),'validation_positives':int(b.target.sum()),'n_features':xa.shape[1],'AP':float(average_precision_score(b.target,scores)),'AUC':float(roc_auc_score(b.target,scores))})
  for rr,p in zip(b.itertuples(),scores):rows.append({'internal_row_id':rr.internal_row_id,'fold':j,'representation':label,'target':int(rr.target),'structural_group':rr.structural_group,'cv_group':rr.cv_group,'score':float(p)})
 print('Stage2 new grouped CV fold',j,'n_val',len(b),'positives',int(b.target.sum()),flush=True)
met=pd.DataFrame(metrics);pred=pd.DataFrame(rows)
assert len(assign)==795 and len(rows)==795*4
pd.DataFrame(assign).to_csv(R/'V2_STAGE2_GROUPED_FOLD_ASSIGNMENTS.csv',index=False)
met.to_csv(R/'V2_STAGE2_FOLD_METRICS.csv',index=False)
pred.to_csv(R/'V2_STAGE2_GROUPED_PREDICTIONS.csv',index=False)
summary={'status':'NEW_STAGE2_GREEK_GROUPED_VALIDATION_NOT_OLD_BENCHMARK','source_rows':len(d),'source_positives':int(d.target.sum()),'source_groups':d.cv_group.nunique(),'seed':seed,'representations':conditions,'folds':5,'mean_fold_metrics':met.groupby('representation')[['AP','AUC']].mean().to_dict('index'),'pooled_oof_metrics':{key:{'AP':float(average_precision_score(tmp.target,tmp.score)),'AUC':float(roc_auc_score(tmp.target,tmp.score))} for key,tmp in pred.groupby('representation')},'warning':'Separate auxiliary Rewrite task; no Rewrite scores included in primary Stage3 model; not comparable with old published results without matching evaluation split.'}
(R/'V2_STAGE2_RESULTS.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2))
