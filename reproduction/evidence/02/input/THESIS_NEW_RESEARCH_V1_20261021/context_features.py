import numpy as np
import collections
def context(scores, rows, spec):
 f=spec['stage3']['feature_columns'];others=[c for c in f if c!='stage1_score'];cache={c:np.zeros(len(rows),float) for c in others}
 groups=collections.defaultdict(list)
 for j,r in enumerate(rows):groups[r['structural_group']].append(j)
 for _,ix in groups.items():
  ix=sorted(ix,key=lambda j:(float(rows[j]['source_row']),rows[j]['internal_row_id']))
  v=scores[ix];n=len(ix)
  for w in (1,2,4):
   for i,s in enumerate(v):
    prev=v[i-w] if i>=w else s;nxt=v[i+w] if i+w<n else s
    for k,x in [(f'ctx_prev_{w}',prev),(f'ctx_next_{w}',nxt),(f'ctx_diff_prev_{w}',s-prev),(f'ctx_diff_next_{w}',s-nxt)]:cache[k][ix[i]]=x
    seg=v[max(0,i-w):min(n,i+w+1)]
    cache[f'ctx_mean_w{w}'][ix[i]]=seg.mean();cache[f'ctx_max_w{w}'][ix[i]]=seg.max()
  order=np.argsort(v,kind='stable');vs=v[order];rank=np.zeros(n);j=0
  while j<n:
   k=j+1
   while k<n and vs[k]==vs[j]:k+=1
   rank[order[j:k]]=(j+1+k)/(2*n);j=k
  cache['ctx_group_percentile'][ix]=rank
  for q in (75,85,95):
   t=spec['run']['frozen_thresholds'][str(q/100)];active=v>=t;i=0
   while i<n:
    end=i+1
    while end<n and active[end]==active[i]:end+=1
    if active[i]:
     a=v[i:end];cache[f'run_q{q}_length'][ix[i:end]]=end-i
     cache[f'run_q{q}_max'][ix[i:end]]=a.max()
     cache[f'run_q{q}_mean'][ix[i:end]]=a.mean()
     cache[f'run_q{q}_position'][ix[i:end]]=np.arange(1,end-i+1)
    i=end
 return np.column_stack([scores if c=='stage1_score' else cache[c] for c in f])

