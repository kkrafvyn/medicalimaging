"""Explicitly paired research report comparisons, not diagnostic progression."""
from math import isfinite

def compare_reports(current, prior):
    if current['study_id']==prior['study_id'] or current['region']!=prior['region']:
        raise ValueError('Distinct studies and matching regions required')
    def index(report):
        result={}
        for f in report['findings']:
            label=f['label']; v=f.get('volume_ml')
            if label in result or (v is not None and (not isfinite(v) or v<0)):
                raise ValueError('Ambiguous or invalid finding')
            result[label]=v
        return result
    a,b=index(current),index(prior); rows=[]
    for label in sorted(a.keys()|b.keys()):
        x,y=a.get(label),b.get(label)
        comparable=x is not None and y is not None
        rows.append({'label':label,'current_ml':x,'prior_ml':y,'delta_ml':x-y if comparable else None,'percent_change':100*(x-y)/y if comparable and y>0 else None,'status':'candidate_volume_comparison' if comparable else 'not_comparable'})
    return {'current_study':current['study_id'],'prior_study':prior['study_id'],'findings':rows,'clinical_enabled':False,'review_required':True,'limitations':'Caller must verify same patient, chronology, acquisition and lesion correspondence. Missing candidates do not establish resolution or new disease.'}
