"""Post-hoc NICO external feature ablation with fixed LR_C3. NOT independently tuned or blind."""
import os
import pathlib,sys,json
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
R=pathlib.Path(os.environ.get('THESIS_V2_DIR', '/mnt/data/_source_v2'));O=pathlib.Path(os.environ.get('THESIS_RESULTS_DIR', '/mnt/data/THESIS_SUPERVISOR_RESULTS'))
sys.path.insert(0,str(R/'input'/'THESIS_NEW_RESEARCH_V1_20261021'))
from context_features import context
tr=pd.read_csv(list(R.glob('**/STAGE1_INTERNAL_LOCKED_WITH_LEMA_POS.csv'))[0]).sort_values('internal_row_id').reset_index(drop=True)
xt=pd.read_csv(R/'V2_FULL_DEVELOPMENT_STAGE1_OOF.csv');t=tr.merge(xt[['internal_row_id','new_full_development_stage1_oof']],on='internal_row_id',validate='one_to_one')
assert len(t)==1874
te=pd.read_csv(R/'input/NICO_CANONICAL_LABEL_FREE_TEXT_LEMA_POS.csv');orig=pd.read_csv(R/'V2_NICO_PREDICTIONS_BEFORE_LABELS.csv');te=te.merge(orig[['internal_row_id','new_stage1_score','new_stage3_score']],on='internal_row_id',validate='one_to_one')
labels=pd.read_csv(list(R.glob('**/FINAL_EXTERNAL_LABELS_ONLY.csv'))[0]);assert labels.target.sum()==359
cols=['stage1_score']
for w in (1,2,4):cols.extend([f'ctx_prev_{w}',f'ctx_next_{w}',f'ctx_diff_prev_{w}',f'ctx_diff_next_{w}',f'ctx_mean_w{w}',f'ctx_max_w{w}'])
cols+=['ctx_group_percentile'];
for q in (75,85,95):cols.extend([f'run_q{q}_{s}' for s in ['length','max','mean','position']])
qt=np.quantile(t.new_full_development_stage1_oof,[.75,.85,.95]);spec={'stage3':{'feature_columns':cols},'run':{'frozen_thresholds':{str(q/100):float(k) for q,k in zip((75,85,95),qt)}}}
X=context(t.new_full_development_stage1_oof.to_numpy(),t.to_dict('records'),spec)
E=context(te.new_stage1_score.to_numpy(),te.to_dict('records'),spec)
source={'stage1':te.new_stage1_score.to_numpy(),'group_mean':te.groupby('structural_group').new_stage1_score.transform('mean').to_numpy(),'full_stored':te.new_stage3_score.to_numpy()}
ids={'groupagg':[i for i,c in enumerate(cols) if not c.startswith('run_')], 'runstreak':[i for i,c in enumerate(cols) if not c.startswith('ctx_')], 'full_retrained':list(range(32))}
for name,colidx in ids.items():
 model=LogisticRegression(solver='liblinear',C=3,class_weight='balanced',max_iter=3000,random_state=20260828).fit(X[:,colidx],t.target.to_numpy(dtype=int))
 source[name]=model.predict_proba(E[:,colidx])[:,1]
print('original FULL vs retrained maximum difference',max(np.abs(source['full_stored']-source['full_retrained'])))
save=pd.DataFrame({'internal_row_id':te.internal_row_id,'structural_group':te.structural_group,**{f'score_{k}':v for k,v in source.items()}})
save.to_csv(O/'NICO_FEATURE_FAMILY_LABEL_FREE_SCORES.csv',index=False)
d=save.merge(labels,on='internal_row_id',validate='one_to_one');res=[]
for name in source:
 ranked=d.sort_values([f'score_{name}','internal_row_id'],ascending=[False,True],kind='stable')
 for K in [100,500,1000,1500,2000]:
  top=ranked.iloc[:K];res.append({'arm':name,'K':K,'hits':int(top.target.sum()),'positive_groups':int(top[top.target==1].structural_group.nunique())})
pd.DataFrame(res).to_csv(O/'NICO_FEATURE_FAMILY_TOPK.csv',index=False,encoding='utf-8-sig')
print(pd.DataFrame(res).query('K==1000').to_string(index=False))
