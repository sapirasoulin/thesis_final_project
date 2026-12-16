#!/usr/bin/env python3
"""Ancient Greek dense retrieval on NICO. Fixed protocol, no training, no label use in scoring.
Use --preflight to check frozen input and baseline alignment without downloading models.
Use --run to download one preselected sentence embedding model, score, then evaluate labels.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,platform,sys,traceback,unicodedata
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parent
IN=ROOT/'inputs'
KVALS=[100,500,1000,1500,2000]
MODEL_ID='sebastian-reichbauer/DistilSPhilBERTa'
EXPECTED_N=4072
EXPECTED_R=427
EXPECTED_POS=359
EXPECTED_G=704

def stamp():return datetime.now(timezone.utc).isoformat()
def say(s):print('['+stamp()+'] '+s,flush=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(name):
 with (IN/name).open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def savecsv(dest, rows, fields):
 with dest.open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def savejson(dest, data):dest.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def verify(read_labels=True):
 h=json.loads((IN/'INPUT_SHA256.json').read_text(encoding='utf-8'))
 for fn,expected in h.items():
  got=sha(IN/fn)
  if got!=expected:raise ValueError('SHA-256 mismatch '+fn+' expected '+expected+' got '+got)
 nico=load('nico_label_free.csv'); refs=load('nicolaus_reference_427.csv')
 assert len(nico)==EXPECTED_N and len(refs)==EXPECTED_R
 ids=[r['internal_row_id'] for r in nico]; assert len(set(ids))==EXPECTED_N
 assert len(set(r['structural_group'] for r in nico))==EXPECTED_G
 assert all(r['Text'].strip() for r in nico)
 assert all(r['Text'].strip() for r in refs)
 baselines={}
 if read_labels:
  labels=load('nico_labels_holdout.csv')
  labelmap={r['internal_row_id']:int(r['target']) for r in labels}
  assert len(labelmap)==len(labels)==EXPECTED_N and set(labelmap)==set(ids)
  assert sum(labelmap.values())==EXPECTED_POS and set(labelmap.values())=={0,1}
  methods=[('CandidateRanker (V2)','v2_candidate_ranker.csv',187),('Group mean (V2)','v2_group_mean.csv',208),('AffinityModel (V2)','v2_affinity.csv',143)]
  for name,fn,expected in methods:
   rows=load(fn); ranked=sorted(rows,key=lambda r:int(r['rank']))
   assert len(ranked)==EXPECTED_N and {r['internal_row_id'] for r in ranked}==set(ids)
   assert [int(r['rank']) for r in ranked]==list(range(1,EXPECTED_N+1))
   top=sum(labelmap[r['internal_row_id']] for r in ranked[:1000]);assert top==expected,(name,top,expected)
   baselines[name]={'Top1000':top,'RecallKnownPositive1000':top/359}
 say('PREFLIGHT_OK NICO=4072 REFERENCE=427 POSITIVES=359 GROUPS=704')
 if read_labels:say('BASELINES_VALIDATED CandidateRanker=187 GroupMean=208 AffinityModel=143')
 return nico,refs,baselines

def run(output_dir, batch):
 import numpy as np,torch,sentence_transformers,huggingface_hub
 from huggingface_hub import HfApi
 from sentence_transformers import SentenceTransformer
 nico,refs,_=verify(read_labels=False)
 output_dir.mkdir(parents=True,exist_ok=True)
 say('MODEL_ID '+MODEL_ID)
 say('RESOLVING_IMMUTABLE_MODEL_REVISION (internet required only for model download)')
 commit=HfApi().model_info(MODEL_ID).sha
 assert commit and len(commit)==40 and all(c in '0123456789abcdef' for c in commit.lower())
 say('MODEL_COMMIT '+commit)
 torch.manual_seed(1007)
 torch.set_num_threads(max(1,min(8,torch.get_num_threads())))
 say('LOADING_MODEL_CPU (first run downloads weights; may take time)')
 model=SentenceTransformer(MODEL_ID,revision=commit,trust_remote_code=False,device='cpu')
 model.eval()
 seq=getattr(model,'max_seq_length',None)
 say('MODEL_READY MAX_SEQ_LENGTH='+str(seq)+' CPU_THREADS='+str(torch.get_num_threads()))
 # NFC prevents two canonically-equivalent spellings being fed as distinct representations;
 # no stopword removal, lemmatization, or accent stripping is applied in the primary arm.
 ref_text=[unicodedata.normalize('NFC',r['Text'].strip()) for r in refs]
 nico_text=[unicodedata.normalize('NFC',r['Text'].strip()) for r in nico]
 def encode(texts,label):
  blocks=[]
  for start in range(0,len(texts),batch*8):
   chunk=texts[start:start+batch*8]
   with torch.inference_mode():
    vectors=model.encode(chunk,batch_size=batch,show_progress_bar=False,normalize_embeddings=True,convert_to_numpy=True)
   blocks.append(np.asarray(vectors,dtype=np.float32))
   say('ENCODE_'+label+' '+str(min(start+len(chunk),len(texts)))+'/'+str(len(texts)))
  return np.concatenate(blocks,axis=0)
 rvec=encode(ref_text,'REFERENCES')
 cvec=encode(nico_text,'NICO')
 assert rvec.shape[0]==427 and cvec.shape[0]==4072 and rvec.shape[1]==cvec.shape[1]
 assert np.isfinite(cvec).all() and np.isfinite(rvec).all()
 sim=cvec@rvec.T
 assert np.isfinite(sim).all()
 best_idx=np.argmax(sim,axis=1)
 best=np.max(sim,axis=1)
 score_by_id={r['internal_row_id']:float(x) for r,x in zip(nico,best)}
 ranked=sorted(nico,key=lambda r:(-score_by_id[r['internal_row_id']],r['internal_row_id']))
 # Persist every label-free result BEFORE opening any label file for evaluation.
 nearest={r['internal_row_id']:refs[int(best_idx[j])]['reference_id'] for j,r in enumerate(nico)}
 rows=[{'internal_row_id':r['internal_row_id'],'rank':i+1,'semantic_score':format(score_by_id[r['internal_row_id']],'.9g'),'structural_group':r['structural_group'],'nearest_reference_id':nearest[r['internal_row_id']]} for i,r in enumerate(ranked)]
 label_free_path=output_dir/'SEMANTIC_NICO_RANKING_LABEL_FREE.csv'
 savecsv(label_free_path,rows,['internal_row_id','rank','semantic_score','structural_group','nearest_reference_id'])
 say('SCORES_SAVED_BEFORE_LABELS '+str(label_free_path))
 provenance={'model_id':MODEL_ID,'model_commit':commit,'model_max_seq_length':seq,'method':'cosine of L2-normalized sentence embeddings; for each NICO candidate max over 427 Nicolaus reference sentences','normalization':'Unicode NFC; retains accents, case and tokens','device':'CPU','batch_size':batch,'rank_tie_policy':'score descending, internal_row_id ascending','candidate_count':4072,'reference_count':427,'label_used_for_scoring':False,'NICO_status':'Retrospective / previously exposed; not blind','model_is_pretrained':True,'model_finetuned_on_thesis_data':False,'created_utc':stamp(),'environment':{'python':platform.python_version(),'numpy':np.__version__,'torch':torch.__version__,'sentence_transformers':sentence_transformers.__version__,'huggingface_hub':huggingface_hub.__version__},'input_sha256':json.loads((IN/'INPUT_SHA256.json').read_text(encoding='utf8')),'score_file_sha256':sha(label_free_path)}
 savejson(output_dir/'METHOD_AND_MODEL_MANIFEST.json',provenance)
 # Only at this point open labels for retrospective evaluation.
 labels={r['internal_row_id']:int(r['target']) for r in load('nico_labels_holdout.csv')}
 assert len(labels)==4072 and sum(labels.values())==359
 groups={r['internal_row_id']:r['structural_group'] for r in nico}
 def metric(ids):
  d={}
  for k in KVALS:
   sample=ids[:k]
   hits=sum(labels[i] for i in sample)
   cover=len({groups[i] for i in sample if labels[i]})
   d[str(k)]={'documented_matches':hits,'known_positive_recovery':hits/359,'positive_bearing_groups_covered':cover}
  return d
 all_ranks={'Semantic_DistilSPhilBERTa':[r['internal_row_id'] for r in ranked]}
 for key,file in [('CandidateRanker_V2','v2_candidate_ranker.csv'),('Group_mean_V2','v2_group_mean.csv'),('AffinityModel_V2','v2_affinity.csv')]:
  all_ranks[key]=[r['internal_row_id'] for r in sorted(load(file),key=lambda r:int(r['rank']))]
 metrics={name:metric(ids) for name,ids in all_ranks.items()}
 assert metrics['CandidateRanker_V2']['1000']['documented_matches']==187
 assert metrics['Group_mean_V2']['1000']['documented_matches']==208
 assert metrics['AffinityModel_V2']['1000']['documented_matches']==143
 comparison=[]
 for name,d in metrics.items():
  for k in KVALS:
   m=d[str(k)]
   comparison.append({'method':name,'K':k,'documented_matches':m['documented_matches'],'known_positive_recovery':round(m['known_positive_recovery'],6),'positive_groups_covered':m['positive_bearing_groups_covered']})
 savecsv(output_dir/'SEMANTIC_COMPARISON_BY_K.csv',comparison,list(comparison[0]))
 full={'study':'EXPLORATORY_POSTHOC_RETROSPECTIVE_GREEK_SEMANTIC_RETRIEVAL','methods':metrics,'denominator_documented_matches':359,'known_unlabeled_count':3713,'known_positive_groups':58,'random_expected_matches_top1000':359*1000/4072,'top1000_overlap_with_v2_candidate_ranker':len(set(all_ranks['Semantic_DistilSPhilBERTa'][:1000])&set(all_ranks['CandidateRanker_V2'][:1000])),'top1000_overlap_with_v2_group_mean':len(set(all_ranks['Semantic_DistilSPhilBERTa'][:1000])&set(all_ranks['Group_mean_V2'][:1000])),'matched_reference_caveat':'Proximity to extant Nicolaus Life is an operational comparator, not proof of Josephus dependence on Nicolaus lost fragments.','model_commit':commit,'score_file_sha256':sha(label_free_path)}
 savejson(output_dir/'SEMANTIC_RETROSPECTIVE_RESULTS.json',full)
 top=[]
 for r in rows[:1000]:
  rr=dict(r);rr['documented_match_flag_posthoc']=labels[r['internal_row_id']];top.append(rr)
 savecsv(output_dir/'TOP1000_FOR_PHILOLOGICAL_REVIEW.csv',top,list(top[0]))
 s=metrics['Semantic_DistilSPhilBERTa']['1000']
 report=f'''# Retrospective Ancient Greek semantic retrieval, NICO (new post-hoc diagnostic)\n\n- Model: `{MODEL_ID}`, immutable HF commit `{commit}`.\n- Corpus: 4,072 NICO Greek candidates; 427 Nicolaus Life references.\n- Embeddings: model-native sentence vectors, cosine similarity, max over 427 references. No NICO labels used to construct scores; rankings persisted before label join.\n- Ranking: descending score; ties by ascending `internal_row_id`; primary budget K=1,000.\n- Semantic Top-1000: **{s['documented_matches']}/359 = {s['known_positive_recovery']:.4f}** documented known-positive recovery; {s['positive_bearing_groups_covered']}/58 positive-bearing groups represented.\n- Locked V2 comparisons: CandidateRanker 187/359, group mean 208/359, AffinityModel 143/359.\n- Overlap with CandidateRanker Top-1000: {full['top1000_overlap_with_v2_candidate_ranker']} IDs; group mean: {full['top1000_overlap_with_v2_group_mean']} IDs.\n\n## Important scientific limits\n- This is a post-hoc, retrospective, fixed-pool sensitivity check after previous research exposure, not a prospective unseen benchmark.\n- The remaining 3,713 NICO rows are unresolved, **not verified negatives**. Do not report ordinary precision, F1, or true recall of all historical matches.\n- NICO recorded flags may be group-correlated, so count and positive-bearing group coverage are both provided.\n- No significance or causal claim follows from a single external Top-1000 comparison.\n- This model was not newly trained on the thesis data, and it is not incorporated into the locked CandidateRanker.\n- The Nicolaus Life collection is a practical same-language reference set, not confirmed full text of a lost Nicolaus source. A low cosine score does not rule out non-literal reuse.\n- Fixed semantic model uses no thesis-label tuning. The underlying reference choice and task were already known from earlier work.\n\nSee `METHOD_AND_MODEL_MANIFEST.json`, `SEMANTIC_NICO_RANKING_LABEL_FREE.csv`, `SEMANTIC_COMPARISON_BY_K.csv`.\n'''
 (output_dir/'RESULTS_REPORT.md').write_text(report,encoding='utf-8')
 say('EXPERIMENT_COMPLETED SEMANTIC_TOP1000='+str(s['documented_matches'])+'/359')
 say('RESULTS_DIR '+str(output_dir))

if __name__=='__main__':
 ap=argparse.ArgumentParser()
 mode=ap.add_mutually_exclusive_group(required=True)
 mode.add_argument('--preflight',action='store_true');mode.add_argument('--run',action='store_true')
 ap.add_argument('--output',default=str(ROOT/'results'))
 ap.add_argument('--batch-size',type=int,default=8)
 args=ap.parse_args()
 try:
  if args.preflight:verify()
  else:
   if args.batch_size<1 or args.batch_size>64:raise ValueError('batch-size must be in 1..64')
   run(Path(args.output).resolve(),args.batch_size)
 except Exception as e:
  say('RUN_FAILED '+repr(e));traceback.print_exc()
  sys.exit(1)
