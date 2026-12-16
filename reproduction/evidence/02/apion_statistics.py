from pathlib import Path
import pandas as pd,numpy as np,json
R=Path(__file__).resolve().parent
df=pd.read_csv(R/'V2_APION_SAME_SOURCE_OOF.csv',dtype={'internal_row_id':str,'cv_group':str})
methods=('stage3','stage1','group_mean')
FRAC=1000/4072
arr=[]
for f,z in df.groupby('fold'):
 z=z.reset_index(drop=True)
 gg=[v.index.to_numpy() for _,v in z.groupby('cv_group',sort=True)]
 arr.append({'ids':z.internal_row_id.to_numpy(),'y':z.target.to_numpy(dtype=int),'s':{m:z[m].to_numpy(dtype=float) for m in methods},'groups':gg})

def recall(y,id,s):
 n=len(y);k=max(1,min(n,int(np.floor(n*FRAC+.5)))); ix=np.lexsort((id,-s));return y[ix[:k]].sum()/max(1,int(y.sum()))
obs={m:float(np.mean([recall(f['y'],f['ids'],f['s'][m]) for f in arr])) for m in methods}
rng=np.random.default_rng(20261027)
boots=[];tries=0
while len(boots)<2000:
 tries+=1
 fold_scores=[]
 for f in arr:
  groups=f['groups'];choice=rng.integers(len(groups),size=len(groups)); ix=np.concatenate([groups[int(j)] for j in choice]);yy=f['y'][ix]
  if sum(yy)==0:break
  fold_scores.append({m:recall(yy,f['ids'][ix],f['s'][m][ix]) for m in methods})
 if len(fold_scores)!=len(arr):continue
 means={m:np.mean([v[m] for v in fold_scores]) for m in methods}
 boots.append({'stage3_minus_stage1':means['stage3']-means['stage1'],'stage3_minus_group_mean':means['stage3']-means['group_mean']})
b=pd.DataFrame(boots);b.to_csv(R/'V2_APION_GROUP_BOOTSTRAP.csv',index=False)
ci={name:{'observed':obs['stage3']-obs[('stage1' if name.endswith('stage1') else 'group_mean')],'ci95':list(map(float,np.quantile(b[name],[.025,.975]))),'exploratory_p_two_sided':float(min(1.,2*min((sum(b[name]<=0)+1)/(len(b)+1),(sum(b[name]>=0)+1)/(len(b)+1))))} for name in b.columns}
rep={'n_replicates':len(b),'n_attempts':tries,'unit':'cv_group','mean_fold_recall':obs,'paired_bootstrap':ci,'note':'Retrospective single-source robustness checks, not a prospectively preregistered confirmation.'}
(R/'V2_APION_STATISTICS.json').write_text(json.dumps(rep,indent=2),encoding='utf-8')
print(json.dumps(rep,indent=2))
