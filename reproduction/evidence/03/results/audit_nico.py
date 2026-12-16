import os
from pathlib import Path
import pandas as pd, numpy as np, hashlib, re, json
R=Path(os.environ.get('THESIS_V2_DIR', '/mnt/data/_source_v2')); OUT=Path(os.environ.get('THESIS_RESULTS_DIR', '/mnt/data/THESIS_SUPERVISOR_RESULTS'));OUT.mkdir(exist_ok=True)
can=pd.read_csv(R/'input/NICO_CANONICAL_LABEL_FREE_TEXT_LEMA_POS.csv',low_memory=False)
lab=pd.read_csv(list(R.glob('**/FINAL_EXTERNAL_LABELS_ONLY.csv'))[0],dtype={'internal_row_id':str})
scores=pd.read_csv(R/'V2_NICO_PREDICTIONS_BEFORE_LABELS.csv')
original=pd.read_excel(R/'input/ORIGINAL_NICO_RAW_LOCKED.xlsx')
# Reconstruct original code's label-free canonical ordering, joined exactly to verify metadata and identical text
original['_group']=original.apply(lambda rr: f'EXT||{('' if pd.isna(rr['Book Title']) else str(rr['Book Title']))}|CH|{float(rr["Chapter Start"])}' if pd.notna(rr['Chapter Start']) else f'EXT||{('' if pd.isna(rr['Book Title']) else str(rr['Book Title']))}|P|',axis=1)
original['_sent']=pd.to_numeric(original['Sentence Number'],errors='coerce').fillna(np.inf)
original['_para']=pd.to_numeric(original['Paragraph Start'],errors='coerce').fillna(np.inf)
original['_hash']=original['Text'].astype(str).map(lambda s:hashlib.sha256(s.encode()).hexdigest())
original=original.sort_values(['_group','_sent','_para','_hash'],kind='stable').reset_index(drop=True)
original['internal_row_id']=['EXT_%06d'%i for i in range(1,len(original)+1)]
assert len(original)==len(can)==4072
assert np.array_equal(original.Text.astype(str),can.Text.astype(str)), 'Original Excel Text order differs from canonical lock'
assert np.array_equal(original._group.astype(str),can.structural_group.astype(str))
assert np.array_equal(original.internal_row_id.values,can.internal_row_id.values)
D=(can[['internal_row_id','structural_group','source_row']].merge(lab,on='internal_row_id',validate='one_to_one')
     .merge(scores[['internal_row_id','new_stage1_score','new_stage3_score']],on='internal_row_id',validate='one_to_one')
     .merge(original[['internal_row_id','Book Title','Chapter Start','Paragraph Start']],on='internal_row_id',validate='one_to_one'))
assert int(D.target.sum())==359
D['book']=D['Book Title'].astype(str)
D['group_mean']=D.groupby('structural_group')['new_stage1_score'].transform('mean')
methods={'CandidateRanker':'new_stage3_score','Group mean':'group_mean','AffinityModel':'new_stage1_score'}
ks=[100,500,1000,1500,2000]
booktable=D.groupby('book').agg(n_sentences=('target','size'),known_matches=('target','sum'),n_groups=('structural_group','nunique')).sort_index().reset_index()
booktable['known_rate_in_pool']=booktable.known_matches/booktable.n_sentences
ranks={}
metrics=[]
for name,col in methods.items():
 ranked=D.sort_values([col,'internal_row_id'],ascending=[False,True],kind='stable').reset_index(drop=True)
 ranks[name]=ranked
 for k in ks:
  top=ranked.iloc[:k]
  metrics.append({'method':name,'K':k,'known_hits':int(top.target.sum()),'positive_groups':int(top.loc[top.target==1,'structural_group'].nunique())})
 bm=ranked.head(1000).groupby('book').agg(**{'selected_sentences':('target','size'),'hits':('target','sum')}).reset_index()
 idn={'CandidateRanker':'candidate_ranker','Group mean':'group_mean','AffinityModel':'affinity_model'}[name]
 booktable=booktable.merge(bm.rename(columns={'selected_sentences':f'{idn}_top1000_selections','hits':f'{idn}_top1000_hits'}),on='book',how='left').fillna(0)
# exclusion analyses without retraining, plus a same absolute 1000-budget benchmark
out17=D[~D.book.str.contains('antiquity17',case=False)].copy()
excluded=[]
for name,col in methods.items():
 a=out17.sort_values([col,'internal_row_id'],ascending=[False,True],kind='stable')
 for k in [250,500,750,1000,1500]:
  excluded.append({'method':name,'excluded_book':'Antiquities 17','K':k,'remaining_rows':len(a),'remaining_known_matches':int(a.target.sum()),'known_hits':int(a.head(k).target.sum())})
# label-free book-only rule specifically promoting Ant17, then deterministic candidate ID
bookpri=D.assign(book17=(D.book.str.contains('antiquity17',case=False)).astype(int)).sort_values(['book17','internal_row_id'],ascending=[False,True],kind='stable')
book_only_17={f'Top{k}':int(bookpri.head(k).target.sum()) for k in ks}
# label-informed book ordering is an upper-bound diagnostic, not an honest baseline
dens=(D.groupby('book').target.mean().sort_values(ascending=False))
bookpri2=D.assign(oracle_density=D.book.map(dens)).sort_values(['oracle_density','internal_row_id'],ascending=[False,True],kind='stable')
oracle={f'Top{k}':int(bookpri2.head(k).target.sum()) for k in ks}
# randomized ties in Group mean: within equal-score bins, stable order otherwise
# draw only partial block at budget cutoff, whole blocks fixed
rng=np.random.default_rng(20261112);tie_records=[]
ranked=ranks['Group mean']
for k in ks:
 threshold=ranked.iloc[k-1].group_mean
 before=ranked.loc[ranked.group_mean>threshold]
 tied=ranked.loc[ranked.group_mean==threshold]
 take=k-len(before)
 hits_before=int(before.target.sum())
 sims=np.array([hits_before+int(rng.choice(tied.target.to_numpy(dtype=int),size=take,replace=False).sum()) for _ in range(20000)],dtype=int) if 0<take<len(tied) else np.full(20000,int(ranked.head(k).target.sum()),dtype=int)
 tie_records.append({'K':k,'fixed_hits':int(ranked.head(k).target.sum()),'partial_tie_size':len(tied),'partial_tie_selected':take,'sims':len(sims),'min_hits':int(sims.min()),'median_hits':float(np.median(sims)),'max_hits':int(sims.max()),'mean_hits':float(sims.mean())})
# missed known from candidate ranker in Top 1000
miss=ranks['CandidateRanker'].iloc[1000:].query('target==1').copy()
miss.insert(0,'rank',np.arange(1001,4073)[ranks['CandidateRanker'].iloc[1000:].target.to_numpy(dtype=int)==1])
miss.to_csv(OUT/'NICO_MISSED_MATCHES.csv',index=False,encoding='utf-8-sig')
booktable.to_csv(OUT/'NICO_BY_BOOK.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(metrics).to_csv(OUT/'NICO_TOPK_METRICS.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(excluded).to_csv(OUT/'NICO_WITHOUT_ANTIQUITIES17.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(tie_records).to_csv(OUT/'NICO_GROUPMEAN_TIE_SENSITIVITY.csv',index=False,encoding='utf-8-sig')
report={'NICO_rows':len(D),'recorded_positives':int(D.target.sum()),'books':booktable.to_dict('records'),'topk':metrics,'without17':excluded,'ant17_first_only_book_baseline_posthoc':book_only_17,'oracle_book_density_hindsight_NOT_a_valid_baseline':oracle,'tie_sensitivity':tie_records,'missed_positive_count':len(miss)}
(OUT/'NICO_AUDIT_RESULTS.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
print('Total books',len(booktable),'positive books',sum(booktable.known_matches>0))
print('ant17',booktable[booktable.book.str.contains('antiquity17',case=False)].to_string(index=False))
print('Top-K',pd.DataFrame(metrics).query('K==1000').to_string(index=False))
print('exclude17',pd.DataFrame(excluded).query('K==1000').to_string(index=False))
print('book-first ant17',book_only_17,'oracle',oracle)
print('tie',pd.DataFrame(tie_records).to_string(index=False))
print('missed',len(miss))
