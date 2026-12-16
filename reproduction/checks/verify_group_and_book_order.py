from pathlib import Path
import pandas as pd

def read(name):
    return pd.read_csv(next(Path('evidence').rglob(name)))

development=read('STAGE1_INTERNAL_LOCKED_WITH_LEMA_POS.csv')
assert development.cv_group.nunique()==development.structural_group.nunique()==159
assert development.groupby('cv_group').structural_group.nunique().max()==1
assert development.groupby('structural_group').cv_group.nunique().max()==1
rewrite=read('STAGE2_INTERNAL_LOCKED_RAW.csv')
assert rewrite.structural_group.nunique()==71
assert rewrite.groupby('structural_group').cv_group.nunique().max()==1
b=rewrite.groupby('structural_group').target.agg(rows='size',positives='sum')
b=b[(b.positives>0)&(b.positives<b.rows)].copy()
b['negatives']=b.rows-b.positives
assert len(b)==12
single=b[b[['positives','negatives']].min(axis=1)==1]
assert list(single.index)==['against_apion||book=1||chapter=33','against_apion||book=2||chapter=4','against_apion||book=2||chapter=5']
print(single.to_string())
nico=read('V2_NICO_PREDICTIONS_BEFORE_LABELS.csv').merge(read('nico_labels_holdout.csv')[['internal_row_id','target']],on='internal_row_id',validate='one_to_one')
nico['book']=nico.structural_group.str.split('|').str[2]
books=nico.groupby('book',dropna=False).agg(rows=('target','size'),flags=('target','sum'),mean_affinity=('new_stage1_score','mean')).sort_values('mean_affinity',ascending=False)
assert books.index.tolist()==['antiquity17_1','','antiquity14_1','jewish_war_1_1','antiquity16_1','antiquity1_1','antiquity13_1','antiquity12_1']
first=books.iloc[:2];cut=books.iloc[2];remaining=1000-first.rows.sum()
print(books.to_string())
assert remaining==556
expected=first['flags'].sum()+remaining*cut['flags']/cut['rows']
assert round(expected,1)==249.8
print(f'K=1000: full books/categories {first.rows.sum()}, cutoff draws {remaining}, expected hits {expected:.5f}')
