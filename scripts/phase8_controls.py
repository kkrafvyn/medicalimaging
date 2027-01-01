"""Audit independent control cohorts and patient-level false-positive rates.
Input is a local JSON manifest of pseudonymous IDs and reviewed model outputs.
No images, identifiers or clinical approval are exported by this script.
"""
import argparse
import json
import math
from pathlib import Path

TASKS = ('brain', 'chest', 'abdomen', 'polyp')

def wilson_upper(events, total):
    if not total:
        return None
    z = 1.959963984540054
    p = events / total
    return min(1., (p + z*z/(2*total) + z*math.sqrt(p*(1-p)/total + z*z/(4*total*total)))/(1+z*z/total))

def evaluate(manifest):
    training = set(manifest['development_patient_ids'])
    if not training or any(not isinstance(x,str) or not x.strip() for x in training):
        raise ValueError('Development patient inventory required')
    groups = {task:{} for task in TASKS}
    seen = set()
    for row in manifest['controls']:
        task, patient, study = (row[k] for k in ('task','patient_id','study_id'))
        if task not in groups or any(not isinstance(x,str) or not x.strip() for x in (patient,study)):
            raise ValueError('Invalid control identity or task')
        if patient in training:
            raise ValueError('Development/control patient overlap')
        if (task,study) in seen:
            raise ValueError('Duplicate control study')
        seen.add((task,study))
        if row.get('target_absent_reviewed') is not True or row.get('compatible_input') is not True:
            raise ValueError('Control label or input compatibility unverified')
        if row.get('outcome') not in ('positive','negative','abstained'):
            raise ValueError('Invalid inference outcome')
        groups[task].setdefault(patient,[]).append(row['outcome'])
    result = {}
    for task, patients in groups.items():
        n = len(patients)
        fp = sum('positive' in outcomes for outcomes in patients.values())
        abstain = sum('positive' not in outcomes and 'abstained' in outcomes for outcomes in patients.values())
        negative = n-fp-abstain
        result[task] = dict(patients=n,false_positive_patients=fp,abstained_patients=abstain,negative_patients=negative,
            false_positive_rate_all=fp/n if n else None, false_positive_rate_resolved=fp/(fp+negative) if fp+negative else None,
            conservative_failure_upper_95=wilson_upper(fp+abstain,n), clinical_enabled=False)
    return {'tasks':result,'clinical_enabled':False,'publication_authorized':False,'limitations':'Requires independently reviewed labels, complete patient linkage and frozen model outputs; these are not verified by this script.'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    result=evaluate(json.loads(a.manifest.read_text(encoding='utf-8')))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2),encoding='utf-8')

if __name__=='__main__': main()
