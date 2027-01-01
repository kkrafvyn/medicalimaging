"""Technical review ordering, never clinical urgency or triage."""
import math

def prioritize(report):
    def key(f):
        v=f.get('volume_ml')
        valid=isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and v>=0
        return (0 if not valid or not f.get('mask_sha256') else 1, -v if valid else 0, str(f.get('evidence_id','')))
    return {'ordering':'missing evidence or measurement first, then descending measured volume; not clinical urgency','clinical_enabled':False,'findings':sorted(report['findings'],key=key)}
