"""Convert explicitly mapped local CSV annotations to a reproducible JSONL manifest."""
import csv, hashlib, json
from pathlib import Path
from collections import Counter
from .anatomy import AnatomyLabel
from .disease import targets
from .catalog_expanded import EXPANDED_CATALOG

def prepare(csv_path, root, output, *, source, mapping, seed='phase10-v1'):
    root=Path(root).resolve(); output=Path(output).resolve()
    if not source.strip() or not mapping: raise ValueError('Source and mapping required')
    rows=[]; hashes=set(); counts=Counter(); support=Counter()
    with open(csv_path,newline='',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            patient=r['patient_id'].strip()
            if not patient: raise ValueError('Missing patient')
            path=(root/r['path']).resolve()
            if not path.is_relative_to(root) or not path.is_file(): raise ValueError('Invalid image path')
            with path.open('rb') as img: digest=hashlib.file_digest(img,'sha256').hexdigest()
            if digest in hashes: raise ValueError('Duplicate image content')
            hashes.add(digest)
            key=hashlib.sha256(f'{seed}:{source}:{patient}'.encode()).hexdigest()
            n=int(key[:8],16)/2**32; split='train' if n<.7 else 'val' if n<.85 else 'test'
            anatomy=AnatomyLabel(r['region'],r['modality'],r.get('sequence',''))
            annotations={}
            for column,label in mapping.items():
                v=r[column].strip().lower()
                if v not in ('','unknown','-1','0','1'): raise ValueError('Unrecognized annotation')
                if label in annotations: raise ValueError('Duplicate mapping')
                if v in ('0','1'): annotations[label]=v=='1'
            _,known=targets(anatomy,annotations,EXPANDED_CATALOG)
            if not known.any(): continue
            rows.append(dict(patient_id=key,split=split,path=str(path),anatomy=vars(anatomy),annotations=annotations,source=source,sha256=digest))
            counts[split]+=1
            for label,v in annotations.items(): support[(split,label,str(v))]+=1
    if not rows: raise ValueError('No usable annotations')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    return {'rows':len(rows),'splits':dict(counts),'support':[dict(split=s,label=l,positive=v=='True',count=n) for (s,l,v),n in sorted(support.items())]}
