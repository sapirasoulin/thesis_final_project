from pathlib import Path
import re
import json
import pandas as pd
from scipy.stats import hypergeom
from sklearn.metrics import roc_auc_score, average_precision_score

def read(name):
    return pd.read_csv(next(Path('evidence').rglob(name)))

pred = read('V2_STAGE2_GROUPED_PREDICTIONS.csv')
raw = read('STAGE2_INTERNAL_LOCKED_RAW.csv')
assert len(raw)==795 and raw.internal_row_id.is_unique
wide = pred.pivot(index=['internal_row_id','target','fold','structural_group'],columns='representation',values='score').reset_index()
d=wide.merge(raw[['internal_row_id','Text','target','structural_group']],on=['internal_row_id','target','structural_group'],validate='one_to_one')
assert len(d)==795
d['Length']=d.Text.map(lambda s:len(re.findall(r'[^\W_]+',s)))
mixed=d.groupby('structural_group').filter(lambda g:g.target.nunique()==2)
assert len(mixed)==298
fields=['LEMMA','FULL','TEXT','POS','Length']
def metrics(g):
    return {c:float(roc_auc_score(g.target,g[c])) for c in fields}
rows=[]
for name,g in sorted(mixed.groupby('structural_group'),key=lambda t:tuple(map(int,re.findall(r'=([0-9]+)',t[0])))):
    rows.append({'chapter':name.replace('against_apion||book=','').replace('||chapter=',':'),'n':len(g),'positives':int(g.target.sum()),**metrics(g)})
chapter=pd.DataFrame(rows)
chapter.to_csv('chapter_auc.csv',index=False)
a=read('V2_NICO_PREDICTIONS_BEFORE_LABELS.csv')
labels=read('nico_labels_holdout.csv')
n=a.merge(labels[['internal_row_id','target']],on='internal_row_id',validate='one_to_one')
n['book']=n.structural_group.str.split('|').str[2]
n['score']=n.groupby('book').new_stage1_score.transform('mean')
n['group_score']=n.groupby('structural_group').new_stage1_score.transform('mean')
rank=n.sort_values(['new_stage3_score','internal_row_id'],ascending=[False,True]).head(1000)
sizes=n.groupby('structural_group').target.agg(['size','sum'])
slots=rank.groupby('structural_group').size()
assert rank.target.sum()==187
expected=(slots*sizes['sum']/sizes['size']).sum()
bs={}
for k in (100,500,1000,1500,2000):
    cutoff=n.score.nlargest(k).iloc[-1]
    fixed=n[n.score>cutoff]; ties=n[n.score==cutoff]
    rest=k-len(fixed)
    covered=set(fixed.loc[fixed.target==1,'structural_group'])
    probs=[hypergeom.sf(0,len(ties),int(pos),rest) for grp,pos in ties.groupby('structural_group').target.sum().items() if pos and grp not in covered]
    bs[k]={'hits':float(fixed.target.sum()+rest*ties.target.mean()),'coverage':float(len(covered)+sum(probs))}
out={'chapter_mean':chapter[fields].mean().to_dict(),'mixed_pooled':metrics(mixed),'fold_mean_length_auc':float(d.groupby('fold').apply(lambda g:roc_auc_score(g.target,g.Length),include_groups=False).mean()),'fold_mean_length_ap':float(d.groupby('fold').apply(lambda g:average_precision_score(g.target,g.Length),include_groups=False).mean()),'conditional_hits':float(expected),'observed_hits':int(rank.target.sum()),'book':bs}
Path('checked_metrics.json').write_text(json.dumps(out,indent=2))
print(chapter.round(3).to_string(index=False))
print(json.dumps(out,indent=2))
