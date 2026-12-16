from pathlib import Path
from lxml import html
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer
import pandas as pd, numpy as np, re, unicodedata as u
p=Path('pilot')
root=next(Path('evidence').rglob('nico_label_free.csv')).parent
raw=(p/'nicolaus2.html').read_text()
body=raw.split('<B>Fragment 136</B>')[1].split('<B>Fragment 137</B>')[0]
s=html.fromstring('<div>'+body+'</div>').text_content()
s=re.sub(r'\[[^\]]+\]',' ',s)
norm=lambda s:u.normalize('NFC',' '.join(s.split()))
frag=[norm(t) for t in re.split(r'[.!?;;]+',s) if re.search(r'[\u0370-\u03ff\u1f00-\u1fff]',t)]
source = html.parse(str(Path('pilot_uh/fr69.html')))
history, = source.xpath('//textarea[@name="fragment_text"]/text()')
history = re.sub(r'\(\d+\)|\[[^\]]+\]', ' ', history)
uh = [norm(t) for t in re.split(r'[.!?;;]+', history)
      if re.search(r'[\u0370-\u03ff\u1f00-\u1fff]', t)]
Path('pilot_uh/FHG69_units.txt').write_text('\n'.join(uh) + '\n')
d=pd.read_csv(root/'nico_label_free.csv'); ref=pd.read_csv(root/'nicolaus_reference_427.csv').Text.map(norm).tolist()
ids=d.internal_row_id.to_numpy();q=d.Text.map(norm)
def scores(r):
 v=TfidfVectorizer(ngram_range=(1,2),token_pattern=r'(?u)\b\w+\b')
 x=v.fit_transform(r); tf=(v.transform(q)@x.T).toarray().max(axis=1)
 v=CountVectorizer(token_pattern=r'(?u)\b\w+\b'); x=v.fit_transform(r).toarray().astype(float)
 # Document lengths must include every occurrence; query presence enters once.
 n=len(r); df=(x>0).sum(axis=0); dl=x.sum(axis=1)
 w=x*2.5/(x+1.5*(.25+.75*dl[:,None]/dl.mean()))*np.log1p((n-df+.5)/(df+.5))
 bm=(v.transform(q).sign()@w.T).max(axis=1)
 return tf,bm
out={}
for name,r in [('Life427',ref),('F136',frag),('FHG69',uh)]:
 for method,values in zip(['TFIDF','BM25'],scores(r)):
  out[name,method]=values
pd.DataFrame({'internal_row_id':ids,**{'_'.join(k):v for k,v in out.items()}}).to_csv(Path('pilot_uh/Universal_History_scores.csv'),index=False)
labels=pd.read_csv(root/'nico_labels_holdout.csv').set_index('internal_row_id').target
y=labels.loc[ids].to_numpy();assert y.sum()==359 and len(ids)==4072
def hits(v):
 ix=np.lexsort((ids,-v))
 return [int(y[ix[:k]].sum()) for k in [100,500,1000,2000]]
print('FHG69 units', len(uh), 'words', sum(len(x.split()) for x in uh))
for k,v in out.items():print(k,hits(v))
rng=np.random.default_rng(69)
h=[[],[]]
for _ in range(100):
 r=[ref[i] for i in sorted(rng.choice(len(ref),len(uh),replace=False))]
 for j,v in enumerate(scores(r)):h[j].append(hits(v))
for method,a in zip(['TFIDF','BM25'],h):
 print(method, 'matched Life minimum, median, maximum across cutoffs', np.min(a, axis=0), np.median(a, axis=0), np.max(a, axis=0))
