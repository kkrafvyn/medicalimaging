"""Structured research drafts; never infer normality from missing detections."""
from math import isfinite

def draft_report(study_id, receipt):
    if not isinstance(study_id,str) or not study_id.strip(): raise ValueError('Study ID required')
    findings=[]
    for f in receipt['findings']:
        label=f.get('finding')
        if not isinstance(label,str) or not label.strip(): raise ValueError('Finding label required')
        volume=f.get('volume_ml')
        if volume is not None and (not isfinite(volume) or volume<0): raise ValueError('Invalid volume')
        findings.append({'label':label,'source':f.get('source','unspecified'),'volume_ml':volume,'review_status':'unreviewed'})
    return {'study_id':study_id,'status':'research_draft','clinical_enabled':False,'review_required':True,'findings':findings,'impression':'AI candidates require clinician review; absence of candidates does not establish a normal study.'}
