"""Read label columns only; compare stored ICD group counts, never evaluate a model."""
from pathlib import Path
from collections import Counter
import json,hashlib
import pyarrow.feather as feather
R=Path('/mnt/zvrs202/cshoon/CheXFusion');OUT=R/'reports/ml4h_findings/analyses/objective_effect_decomposition_20260906/icd';OUT.mkdir(exist_ok=True)
D=Path('/mnt/zvrs202/mixlab/mixlab/tabular/icd-coding/files/data/mimiciv_icd10')
s=feather.read_table(D/'mimiciv_icd10_split.feather',columns=['_id','split'],use_threads=False).to_pydict();lookup=dict(zip(s['_id'],s['split']));assert len(lookup)==len(s['_id'])
d=feather.read_table(D/'mimiciv_icd10.feather',columns=['_id','target'],use_threads=False).to_pydict()
counts={'all':Counter(),'train':Counter(),'val':Counter(),'test':Counter()};rows=Counter();missing=0;duplicate_label_rows=0
for ident,labels in zip(d['_id'],d['target']):
 split=lookup.get(ident);labs=set(labels or []);duplicate_label_rows+=len(labs)!=len(labels or [])
 counts['all'].update(labs);rows['all']+=1
 if split not in counts:missing+=1;continue
 counts[split].update(labs);rows[split]+=1
stored=json.loads((D/'icd10_longtail_split.json').read_text());results=[]
for split,c in counts.items():
 for group,labels in stored.items():
  diffs=[c[label]-n for label,n in labels.items()]
  results.append(dict(split=split,group=group,labels=len(labels),exact_count_matches=sum(x==0 for x in diffs),max_abs_count_difference=max(map(abs,diffs)),stored_count_sum=sum(labels.values()),observed_count_sum=sum(c[k] for k in labels)))
report=dict(method='read-only label-column audit: count each target code once per document; no text/predictions/model read, no metric reevaluation',data_files=[dict(file=f,sha256=hashlib.sha256((D/f).read_bytes()).hexdigest()) for f in ['mimiciv_icd10.feather','mimiciv_icd10_split.feather','icd10_longtail_split.json']],document_rows=dict(rows),rows_without_recognized_split=missing,duplicate_code_rows=duplicate_label_rows,group_checks=results,identifiers_exported=False)
(OUT/'stored_frequency_count_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='data_files'},indent=2))
