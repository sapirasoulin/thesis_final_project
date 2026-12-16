"""First module of a genuinely NEW research pipeline. It creates all new 05A-style scores.
No historical Stage1 scores are used in fitting. All grouped fold memberships are exported.
Run: python new_stage1_crossfit.py INTERNAL_ZIP OUTPUT_DIR
"""
import csv,io,json,hashlib,pathlib,sys,zipfile,platform
import numpy as np,sklearn
from scipy.sparse import hstack
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

def get(z,suffix):
 names=[n for n in z.namelist() if n.endswith(suffix)]
 if len(names)!=1:raise ValueError((suffix,names))
 return z.read(names[0])
def readcsv(b):return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
def model_predict(train,test,m):
 channels=[('text_word','Text'),('text_char','Text'),('lemma','Lema'),('pos','Pos')]
 a=[];b=[]
 for ch,col in channels:
  params={k:v for k,v in m['vectorizers'][ch].items() if k!='type'}
  params['ngram_range']=tuple(map(int,params['ngram_range'].split(',')))
  vect=TfidfVectorizer(**params)
  a.append(vect.fit_transform([r[col] or '' for r in train]))
  b.append(vect.transform([r[col] or '' for r in test]))
 X=hstack(a,format='csr');E=hstack(b,format='csr')
 mod=LogisticRegression(solver='liblinear',C=1,class_weight='balanced',max_iter=3000,random_state=20260828)
 mod.fit(X,np.array([int(r['target']) for r in train]))
 return mod.predict_proba(E)[:,list(mod.classes_).index(1)],X.shape[1]

def run(zippath,outdir):
 out=pathlib.Path(outdir);out.mkdir(parents=True,exist_ok=True)
 with zipfile.ZipFile(zippath) as z:
  raw=readcsv(get(z,'STAGE1_INTERNAL_LOCKED_WITH_LEMA_POS.csv'))
  outer=readcsv(get(z,'STAGE1_OUTER_FOLD_ASSIGNMENTS_V2_BALANCED.csv'))
  man=json.loads(get(z,'05A_OUTER_UPSTREAM_SCORE_MANIFEST.json').decode('utf-8-sig'))
  orig=hashlib.sha256(get(z,'STAGE1_INTERNAL_LOCKED_WITH_LEMA_POS.csv')).hexdigest()
 assert len(raw)==len(outer)==1874
 assignments={r['internal_row_id']:int(r['outer_fold']) for r in outer};assert len(assignments)==1874
 raw.sort(key=lambda r:r['internal_row_id'])
 assert all(r['internal_row_id'] in assignments for r in raw)
 rows=[];cv_assign=[];stats=[]
 for f in range(5):
  tr=[r for r in raw if assignments[r['internal_row_id']]!=f]
  va=[r for r in raw if assignments[r['internal_row_id']]==f]
  assert set(r['cv_group'] for r in tr).isdisjoint(r['cv_group'] for r in va)
  assert set(r['text_sha256'] for r in tr).isdisjoint(r['text_sha256'] for r in va)
  scores,nfeat=model_predict(tr,va,man)
  for r,p in zip(va,scores):rows.append({'internal_row_id':r['internal_row_id'],'outer_fold':f,'role':'outer_validation','target':r['target'],'cv_group':r['cv_group'],'structural_group':r['structural_group'],'stage1_score':format(float(p),'.17g')})
  inner=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=20261021+f)
  labels=np.array([int(r['target']) for r in tr]);groups=np.array([r['cv_group'] for r in tr]);coverage=np.zeros(len(tr),int)
  for j,(it,iv) in enumerate(inner.split(np.zeros(len(tr)),labels,groups)):
   t=[tr[i] for i in it];v=[tr[i] for i in iv]
   assert set(r['cv_group'] for r in t).isdisjoint(r['cv_group'] for r in v)
   assert set(r['text_sha256'] for r in t).isdisjoint(r['text_sha256'] for r in v)
   assert set(int(r['target']) for r in t)=={0,1} and set(int(r['target']) for r in v)=={0,1}
   cp,nf=model_predict(t,v,man)
   for i,p in zip(iv,cp):
    r=tr[i];coverage[i]+=1
    rows.append({'internal_row_id':r['internal_row_id'],'outer_fold':f,'role':'outer_train_crossfitted','target':r['target'],'cv_group':r['cv_group'],'structural_group':r['structural_group'],'stage1_score':format(float(p),'.17g')})
    cv_assign.append({'outer_fold':f,'inner_crossfit_fold':j,'internal_row_id':r['internal_row_id'],'cv_group':r['cv_group'],'target':r['target']})
  assert np.all(coverage==1)
  stats.append({'outer_fold':f,'train_rows':len(tr),'validation_rows':len(va),'num_features_full_outer_fit':nfeat,'outer_train_crossfit_rows':int(sum(coverage))})
  print('new crossfit outer fold',f,stats[-1],flush=True)
 assert len(rows)==9370 and len(cv_assign)==7496
 for name,data,fieldnames in [('NEW_STAGE1_05A_SCORES.csv',rows,list(rows[0])),('NEW_STAGE1_CROSSFIT_ASSIGNMENTS.csv',cv_assign,list(cv_assign[0]))]:
  with open(out/name,'w',encoding='utf-8',newline='') as h:
   w=csv.DictWriter(h,fieldnames=fieldnames);w.writeheader();w.writerows(data)
 rep={'label':'NEW RESEARCH Stage1 scores, NOT original historical 05A','input_zip_sha256':hashlib.sha256(pathlib.Path(zippath).read_bytes()).hexdigest(),'internal_raw_sha256':orig,'new_crossfit_seed_formula':'20261021 + outer_fold','new_05A_rows':len(rows),'new_outer_train_crossfit_rows':len(cv_assign),'folds':stats,'versions':{'python':platform.python_version(),'sklearn':sklearn.__version__}}
 (out/'NEW_STAGE1_RESULTS.json').write_text(json.dumps(rep,indent=2),encoding='utf-8')
 print('NEW_STAGE1_PASS, new group fold assignments permanently exported')
if __name__=='__main__':run(sys.argv[1],sys.argv[2])
