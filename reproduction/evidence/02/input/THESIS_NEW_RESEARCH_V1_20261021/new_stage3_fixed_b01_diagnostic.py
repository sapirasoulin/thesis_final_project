"""Exploratory fixed-B01 C=3 Stage3 diagnostic on NEW upstream Stage1 outputs.
No hyperparameter selection. Uses known historical C=3 as fixed benchmark; do NOT
present as a newly nested-selected champion or confirmatory test.
"""
import csv,io,json,sys,pathlib,zipfile,collections,hashlib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from context_features import context

root=pathlib.Path(sys.argv[1]);archive=pathlib.Path(sys.argv[2]);out=root
scores=list(csv.DictReader(open(root/'NEW_STAGE1_05A_SCORES.csv',encoding='utf-8')))
with zipfile.ZipFile(archive) as z:
 name=next(x for x in z.namelist() if x.endswith('STAGE1_INTERNAL_LOCKED_WITH_LEMA_POS.csv'))
 raw=list(csv.DictReader(io.StringIO(z.read(name).decode('utf-8-sig'))))
source={r['internal_row_id']:r for r in raw}
features=['stage1_score']+[f'ctx_{key}_{w}' for w in (1,2,4) for key in [f'prev',f'next',f'diff_prev',f'diff_next']] # replaced below
features=['stage1_score']
for w in [1,2,4]:features.extend([f'ctx_prev_{w}',f'ctx_next_{w}',f'ctx_diff_prev_{w}',f'ctx_diff_next_{w}',f'ctx_mean_w{w}',f'ctx_max_w{w}'])
features.append('ctx_group_percentile')
for q in [75,85,95]:features.extend([f'run_q{q}_{k}' for k in ['length','max','mean','position']])
assert len(features)==32
KFRAC=1000/4072

def withmeta(r):
 return {**r,'source_row':source[r['internal_row_id']]['source_row']}

def design(rows,thresholds):
 s=np.array([float(r['stage1_score']) for r in rows]);spec={'stage3':{'feature_columns':features},'run':{'frozen_thresholds':{str(q):float(t) for q,t in zip([0.75,0.85,0.95],thresholds)}}}
 return context(s,rows,spec)

def topk(rows,prob,k):
 ids=np.array([r['internal_row_id'] for r in rows]);order=np.lexsort((ids,-prob));y=np.array([int(r['target']) for r in rows]);return int(y[order[:k]].sum()),float(y[order[:k]].sum()/max(y.sum(),1))

folds=[];outs=[]
for fold in range(5):
 train=[withmeta(r) for r in scores if int(r['outer_fold'])==fold and r['role']=='outer_train_crossfitted']
 val=[withmeta(r) for r in scores if int(r['outer_fold'])==fold and r['role']=='outer_validation']
 assert set(r['cv_group'] for r in train).isdisjoint(r['cv_group'] for r in val)
 threshold=np.quantile([float(r['stage1_score']) for r in train],[.75,.85,.95]);Xt=design(train,threshold);Xv=design(val,threshold)
 y=np.array([int(r['target']) for r in train]);z=np.array([int(r['target']) for r in val]);assert len(set(y))==len(set(z))==2
 lr=LogisticRegression(solver='liblinear',C=3,class_weight='balanced',max_iter=3000,random_state=20260828).fit(Xt,y)
 score=lr.predict_proba(Xv)[:,1]
 s1=np.array([float(r['stage1_score']) for r in val]);K=max(1,min(len(val),int(np.floor(len(val)*KFRAC+0.5))))
 group_mean={g:float(np.mean([float(r['stage1_score']) for r in val if r['structural_group']==g])) for g in set(r['structural_group'] for r in val)}
 means=np.array([group_mean[r['structural_group']] for r in val]);
 vals={r['internal_row_id']:0 for r in val};bygroup=collections.defaultdict(list)
 for i,r in enumerate(val):bygroup[r['structural_group']].append(i)
 pos=np.empty(len(val),float)
 for g,ii in bygroup.items():
  ii=sorted(ii,key=lambda i:(int(val[i]['source_row']),val[i]['internal_row_id']))
  for j,i in enumerate(ii):pos[i]=(j+1)/len(ii)
 hits,rec=topk(val,score,K);h1,r1=topk(val,s1,K);hg,rg=topk(val,means,K);hl,rl=topk(val,pos,K);he,re=topk(val,-pos,K)
 result={'outer_fold':fold,'validation_rows':len(val),'positive_rows':int(z.sum()),'k':K,'B01_c3_recall':rec,'B01_c3_hits':hits,'stage1_recall':r1,'stage1_hits':h1,'group_mean_recall':rg,'group_mean_hits':hg,'late_position_recall':rl,'late_position_hits':hl,'early_position_recall':re,'early_position_hits':he,'B01_AP':float(average_precision_score(z,score)),'B01_AUC':float(roc_auc_score(z,score)),'thresholds':threshold.tolist()}
 folds.append(result)
 for r,p in zip(val,score):outs.append({'internal_row_id':r['internal_row_id'],'outer_fold':fold,'target':r['target'],'stage1_score_new':r['stage1_score'],'stage3_b01_c3_score_new':format(float(p),'.17g')})
 print(f'fold={fold} B01_recall={rec:.4f} stage1={r1:.4f} groupmean={rg:.4f} latepos={rl:.4f} k={K}',flush=True)
with open(out/'NEW_STAGE3_B01_C3_OUTER_VALIDATION.csv','w',encoding='utf-8',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(outs[0]));w.writeheader();w.writerows(outs)
metrics={'status':'EXPLORATORY_FIXED_B01_C3_DIAGNOSTIC_NOT_NESTED_SELECTED','folds':folds,'mean_B01_recall':float(np.mean([f['B01_c3_recall'] for f in folds])),'mean_stage1_recall':float(np.mean([f['stage1_recall'] for f in folds])),'mean_group_mean_recall':float(np.mean([f['group_mean_recall'] for f in folds])),'mean_late_position_recall':float(np.mean([f['late_position_recall'] for f in folds])),'mean_early_position_recall':float(np.mean([f['early_position_recall'] for f in folds])),'mean_B01_AP':float(np.mean([f['B01_AP'] for f in folds])),'mean_B01_AUC':float(np.mean([f['B01_AUC'] for f in folds]))}
(out/'NEW_STAGE3_B01_DIAGNOSTIC.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
print('summary',json.dumps({k:v for k,v in metrics.items() if k not in ('folds',)},indent=2))
