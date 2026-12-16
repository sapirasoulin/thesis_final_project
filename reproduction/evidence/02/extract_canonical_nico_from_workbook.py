"""Derive label-free canonical external features from the SHA-locked historical Excel.
Dependencies: artifact_tool. Only the Text/Pos/Lema + book/chapter/sentence fields are read.
Historical ranks, scores, known-match flags and labels are never used for sorting or modeling.
"""
import argparse,csv,hashlib,pathlib
from artifact_tool import Blob,SpreadsheetFile
EXPECTED='14fcf50a803a712f1fb7b434e7a0a2e213c4a66e5fde75a7635779aaf1028daa'
def run(path,out):
 path=pathlib.Path(path);data=path.read_bytes()
 if hashlib.sha256(data).hexdigest()!=EXPECTED:raise RuntimeError('Canonical Excel SHA mismatch')
 wb=SpreadsheetFile.import_xlsx(Blob.load(str(path)))
 sheet=wb.worksheets.get_item_at(0)
 rows=sheet.get_range('A1:T4073').values
 headers=rows[0]; req=['Book Title','Chapter Start','Paragraph Start','Sentence Number','Text','Lema','Pos']; idx={k:headers.index(k) for k in req}
 assert len(rows)==4073
 def group(r):
  book=str(r[idx['Book Title']]) if r[idx['Book Title']] is not None else ''
  chapter=r[idx['Chapter Start']]
  return f'EXT||{book}|CH|{float(chapter)}' if chapter is not None else f'EXT||{book}|P|'
 def ordering(r):
  sent=r[idx['Sentence Number']];para=r[idx['Paragraph Start']]
  return (group(r),float(sent) if sent is not None else float('inf'),float(para) if para is not None else float('inf'),hashlib.sha256(str(r[idx['Text']]).encode()).hexdigest())
 canonical=sorted(rows[1:],key=ordering)
 with open(out,'w',encoding='utf-8',newline='') as f:
  w=csv.writer(f);w.writerow(['internal_row_id','Text','Lema','Pos','structural_group','source_row'])
  for i,r in enumerate(canonical,1):
   if any(r[idx[c]] in (None,'') for c in ['Text','Lema','Pos']):raise RuntimeError(f'Missing linguistic input at sorted row {i}')
   w.writerow([f'EXT_{i:06d}',r[idx['Text']],r[idx['Lema']],r[idx['Pos']],group(r),i])
 print('CANONICAL_EXTRACT_PASS rows',len(canonical),'groups',len(set(group(r) for r in canonical)))
 print('SOURCE_XLSX_SHA',EXPECTED)
 print('OUTPUT_CSV_SHA',hashlib.sha256(pathlib.Path(out).read_bytes()).hexdigest())
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--xlsx',required=True);p.add_argument('--output',required=True);a=p.parse_args();run(a.xlsx,a.output)
