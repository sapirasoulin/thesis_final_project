from pathlib import Path
import pandas as pd
import json,hashlib,numpy as np
e=Path('evidence')
one=lambda name:next(e.rglob(name))
read=lambda name:pd.read_csv(one(name))
ident='internal_row_id'
manifest=json.loads(one('METHOD_AND_MODEL_MANIFEST.json').read_text())
for f,h in manifest['input_sha256'].items():assert hashlib.sha256(one(f).read_bytes()).hexdigest()==h,f
assert hashlib.sha256(one('SEMANTIC_NICO_RANKING_LABEL_FREE.csv').read_bytes()).hexdigest()==manifest['score_file_sha256']
labels=read('nico_labels_holdout.csv').set_index(ident).target.sort_index()
assert labels.equals(read('FINAL_EXTERNAL_LABELS_ONLY.csv').set_index(ident).target.sort_index())
d=read('V2_NICO_PREDICTIONS_BEFORE_LABELS.csv').join(labels,on=ident,validate='one_to_one')
assert len(d)==4072 and d.target.sum()==359 and d.structural_group.nunique()==704
d['book']=d.structural_group.str.split('|').str[2].replace('', 'nan')
d['group_mean']=d.groupby('structural_group').new_stage1_score.transform('mean')
stable=lambda f,col:f.sort_values([col,ident],ascending=[False,True])
by=read('NICO_BY_BOOK.csv').assign(book=lambda z:z.book.fillna('nan')).set_index('book')
assert d.groupby('book').target.agg(['size','sum']).to_numpy().tolist()==by[['n_sentences','known_matches']].to_numpy().tolist()
compare=read('SEMANTIC_COMPARISON_BY_K.csv')
ranks={}
for m,f in [('Semantic_DistilSPhilBERTa','SEMANTIC_NICO_RANKING_LABEL_FREE.csv'),('CandidateRanker_V2','v2_candidate_ranker.csv'),('AffinityModel_V2','v2_affinity.csv'),('Group_mean_V2','v2_group_mean.csv')]:
 r=read(f).sort_values('rank')
 assert r['rank'].tolist()==list(range(1,4073)) and set(r[ident])==set(labels.index)
 if 'structural_group' in r: assert r.structural_group.equals(r[ident].map(d.set_index(ident).structural_group))
 r=r[[ident]].merge(d,on=ident,validate='one_to_one')
 ranks[m]=r
 print(m,[(int(r.head(k).target.sum()),r.head(k).query('target==1').structural_group.nunique()) for k in [100,500,1000,1500,2000]])
print('archived methods',compare.method.unique())
for row in compare.itertuples():
 r=ranks[row.method].head(row.K)
 assert r.target.sum()==row.documented_matches and r.query('target==1').structural_group.nunique()==row.positive_groups_covered
for m,c in [('candidate_ranker','new_stage3_score'),('affinity_model','new_stage1_score'),('group_mean','group_mean')]:
 r=stable(d,c)
 z=r.head(1000).groupby('book').target.agg(['size','sum']).reindex(by.index,fill_value=0)
 assert (z.to_numpy()==by[[f'{m}_top1000_selections',f'{m}_top1000_hits']].to_numpy()).all()
 print(m,'no17',r.query('book!="antiquity17_1"').head(1000).target.sum())
r=d.assign(b=d.groupby('book').new_stage1_score.transform('mean')).sort_values('b',ascending=False)
b=r.iloc[999].b
print('score book',r.loc[r.b>b].target.sum()+(1000-(r.b>b).sum())*r.loc[r.b==b].target.mean())
for row in read('NICO_THREE_TRAINING_ARMS_TOPK.csv').itertuples():
 a=read(f'NICO_SCORES_{row.training_arm}_LABEL_FREE.csv').join(labels,on=ident)
 col={'CandidateRanker':'stage3_score','AffinityModel':'stage1_score','GroupMean':'group_mean_score','Group mean':'group_mean_score'}[row.method]
 r=stable(a,col).head(row.K)
 assert r.target.sum()==row.hits,(row,r.target.sum())
cv=read('ALL_REPEATS_SUMMARY.csv')
for repeat,z in cv.groupby('repeat'):
 folder='frozen' if repeat.startswith('frozen') else repeat
 o=pd.read_csv(e/'03/results'/folder/'OOF_PREDICTIONS.csv')
 assert len(o)==1874 and o[ident].is_unique and o.target.sum()==635 and o.groupby('cv_group').outer_fold.nunique().max()==1
 for row in z.itertuples():
  hits=[]; pos=[]; slots=[]
  for _,fold in o.groupby('outer_fold'):
   k=int(len(fold)*1000/4072+0.5)
   hits.append(stable(fold,'score_'+row.arm).head(k).target.sum());pos.append(fold.target.sum());slots.append(k)
  assert sum(hits)==row.hits and sum(slots)==row.review_slots and abs(np.mean(np.array(hits)/pos)-row.macro_recall)<1e-12,(repeat,row.arm,hits)
print(cv.query('repeat.str.startswith("random")',engine='python').groupby('arm')[['hits','macro_recall','pooled_recall']].agg(['min','max','mean','std']).to_string())
outer=read('V2_OUTER_PREDICTIONS.csv')
assert len(outer)==1874 and outer[ident].is_unique and outer.groupby('cv_group').outer_fold.nunique().max()==1
sp=read('V2_SPLIT_ASSIGNMENTS.csv')
for f,fold in outer.groupby('outer_fold'):
 assert not set(fold.cv_group)&set(sp.query('outer_fold==@f').cv_group)
assert sum(stable(o,'selected_stage3_score').head(int(len(o)*1000/4072+0.5)).target.sum() for _,o in outer.groupby('outer_fold'))==400
