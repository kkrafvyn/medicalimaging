"""Explicit acquisition policy and adaptive research processing for referral workers."""
import hashlib
import numpy as np
from .adaptive import analyze
from .report_templates import structured_report

class AdaptiveProcessor:
    def __init__(self, referrals, registry, acquisition_policy):
        self.r, self.registry, self.policy = referrals, registry, acquisition_policy
    def __call__(self, job):
        key=job['study_id']; a,s=self.r.store.get(key)
        policy=self.policy(job)
        args={k:policy[k] for k in ('region','modality','preparation')}
        maps,_,receipt=analyze(a,s,self.registry,**args,workers=1)
        if not maps: raise ValueError('No successful compatible research models')
        masks={str(k):(v>0).astype(np.uint8) for k,v in maps.items()}
        self.r.store.save_targets(key,masks,save_union=True)
        findings=[dict(finding=k,source='adaptive research mask',volume_ml=float(m.sum()*np.prod(s)/1000)) for k,m in masks.items()]
        report=structured_report(key,args['region'],{'findings':findings})
        for f in report['findings']:
            f['mask_sha256']=hashlib.sha256(masks[f['label']].tobytes()).hexdigest()
        report['execution']= {k:receipt[k] for k in ('experts','coverage','negative_conclusion_supported')}
        return self.r.versions.save(key,report,referral_id=job['id'])
