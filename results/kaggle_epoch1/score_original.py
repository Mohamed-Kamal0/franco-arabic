import sys,json,csv,random,hashlib,time
from pathlib import Path
from collections import Counter
import pyarrow.parquet as pq
import torch
root=Path.cwd()
sys.path.insert(0,str(root/'code'))
from src.training.checkpoint import load_portable_model
from src.data.normalization import source_doc_key
from src.inference.decoder import translate_documents
from src.evaluation.metrics import compute_corpus_metrics
from src.utils.io import atomic_write_json,sha256_file
d=root/'results/kaggle_epoch1'
fp=json.loads((d/'dataset_fingerprint.json').read_text())
assert sha256_file(d/'val.parquet')==fp['artifact_sha256']['val.parquet']
device=torch.device('cuda')
model,tok,p=load_portable_model(d/'best_model.zip',device)
assert all(p[k]==fp[k] for k in ('dataset_fingerprint','split_fingerprint'))
keys={r['ID']:r['doc_hash'] for r in pq.read_table(d/'val.parquet',columns=['ID','doc_hash']).to_pylist()}
rows=[]
with (root/'dataset.csv').open(encoding='utf-8-sig',newline='') as f:
 for r in csv.DictReader(f):
  if r['ID'] in keys and source_doc_key(r['Franco']).hex()==keys[r['ID']]:
   rows.append(r)
assert len(set(r['ID'] for r in rows))==len(rows)==len(keys)
random.Random(42).shuffle(rows)
out=d/'original_validation';out.mkdir(exist_ok=True)
print('Matched',len(rows),'original documents. GPU:',torch.cuda.get_device_name(),flush=True)
tot=Counter()
for i in range(0,len(rows),128):
 batch=rows[i:i+128];file=out/f'batch_{i:05}.json'
 if file.exists(): data=json.loads(file.read_text(encoding='utf8'))
 else:
  pred=translate_documents(model,tok,[r['Franco'] for r in batch],device,batch_size=48,use_amp=True,**p['decoding_config'])
  m=compute_corpus_metrics([r['Egyptian'] for r in batch],pred,with_edit_rates=False)
  data={'counts':{k:m[k] for k in ('rows','char_edits','ref_chars','word_edits','ref_words')},'predictions':list(zip([r['ID'] for r in batch],pred))}
  atomic_write_json(file,data)
 tot.update(data['counts'])
 result=dict(tot,CER=tot['char_edits']/tot['ref_chars'],WER=tot['word_edits']/tot['ref_words'],total_documents=len(rows),complete=tot['rows']==len(rows),cleaned_validation_CER=p['val_metrics']['CER'])
 atomic_write_json(out/'metrics.json',result)
 print(result,flush=True)
