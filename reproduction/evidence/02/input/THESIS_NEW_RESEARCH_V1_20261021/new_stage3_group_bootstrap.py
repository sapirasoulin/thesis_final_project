"""Exploratory group-cluster paired bootstrap, no candidate selection and no external labels.
Reads only new independent outer validation predictions and internal data metadata.
"""
import csv,io,json,zipfile,collections,sys,pathlib
import numpy as np
root=pathlib.Path(sys.argv[1]);archive=sys.argv[2]
val=list(csv.DictReader(open(root/'NEW_STAGE3_B01_C3_OUTER_VALIDATION.csv',encoding='utf-8')))
with zipfile.ZipFile(archive) as z:
 n=next(v for v in z.namelist() if v.endswith('STAGE1_INTERNAL_LOCKED_WITH_LEMA_POS.csv'))
 raw={r['internal_row_id']:r for r in csv.DictReader(io.StringIO(z.read(n).decode('utf-8-sig')))}
FRAC=1000/4072;seed=20261021; rng=np.random.default_rng(seed)
folds=[]
for f in range(5):
 rows=[r for r in val if int(r['outer_fold'])==f];n=len(rows)
 ids=np.array([r['internal_row_id'] for r in rows]);y=np.array([int(r['target']) for r in rows]);s1=np.array([float(r['stage1_score_new']) for r in rows]);s3=np.array([float(r['stage3_b01_c3_score_new']) for r in rows])
 gr=np.array([raw[r['internal_row_id']]['cv_group'] for r in rows]);structure=np.array([raw[r['internal_row_id']]['structural_group'] for r in rows]);source=np.array([raw[r['internal_row_id']]['source_dataset'] for r in rows]);
 grouplocal={g:float(s1[np.flatnonzero(structure==g)].mean()) for g in np.unique(structure)}
 gmean=np.array([grouplocal[g] for g in structure]);d={'y':y,'ids':ids,'s1':s1,'s3':s3,'gmean':gmean,'source':source}
 groupind=collections.defaultdict(list)
 for i,g in enumerate(gr):groupind[g].append(i)
 folds.append((d,list(groupind.values())))
def recall(d,ix,field):
 y=d['y'][ix];scores=d[field][ix];ids=d['ids'][ix];K=max(1,min(len(ix),int(np.floor(len(ix)*FRAC+0.5))))
 return float(y[np.lexsort((ids,-scores))[:K]].sum()/y.sum()) if y.sum()>0 else float('nan')
base={key:[] for key in ['s3','s1','gmean']}
for d,g in folds:
 ix=np.arange(len(d['y']))
 for key in base:base[key].append(recall(d,ix,key))
rep={'stage3_vs_stage1':[],'stage3_vs_group_mean':[]}
attempted=0
while len(rep["stage3_vs_stage1"]) < 2000:
 attempted+=1
 x1=[];xg=[];valid=True
 for d,groups in folds:
  draw=rng.integers(0,len(groups),len(groups));ix=np.concatenate([np.array(groups[j],dtype=int) for j in draw])
  if int(d['y'][ix].sum())==0:valid=False;break
  x1.append(recall(d,ix,'s3')-recall(d,ix,'s1'))
  xg.append(recall(d,ix,'s3')-recall(d,ix,'gmean'))
 if valid:
  rep['stage3_vs_stage1'].append(float(np.mean(x1)));rep['stage3_vs_group_mean'].append(float(np.mean(xg)))
summary={'purpose':'EXPLORATORY FIXED B01 GROUP BOOTSTRAP (not nested-selected)','fold_mean_recall':{k:float(np.mean(v)) for k,v in base.items()},'paired_mean_differences':{f'{a}_minus_{b}':float(np.mean(base[a])-np.mean(base[b])) for a,b in [('s3','s1'),('s3','gmean')]},'bootstrap_2000_seed':seed,'attempted_replicates':attempted,'accepted_replicates':len(rep['stage3_vs_stage1']),'CI_95':{k:np.percentile(v,[2.5,97.5]).tolist() for k,v in rep.items()},'cluster':'cv_group resampled within outer folds, group rows kept together','caveat':'Historical champion C3 was already observed; this bootstrap does not replace nested model selection or a new blind external test'}
(root/'NEW_STAGE3_GROUP_BOOTSTRAP.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2))
