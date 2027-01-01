"""Evidence-linked research reports; no autonomous diagnosis or sign-off."""
from .reporting import draft_report
from .anatomy import REGIONS
from .catalog_expanded import EXPANDED_CATALOG

TEMPLATES={'brain':'Brain imaging','lung':'Thoracic imaging','liver':'Hepatic imaging','general':'General imaging'}

TEMPLATES.update({r:r.replace('_',' ').capitalize()+' imaging' for r in REGIONS if r not in TEMPLATES})

def structured_report(study_id, region, receipt):
    if region not in TEMPLATES: raise ValueError('Unsupported template')
    report=draft_report(study_id,receipt)
    report['template']=TEMPLATES[region]
    report['region']=region
    canonical_region={'lung':'chest','liver':'abdomen'}.get(region,region)
    report['catalog_targets']=[d.id for d in EXPANDED_CATALOG if region=='general' or any(a.region==canonical_region for a in d.inputs)]
    for i,f in enumerate(report['findings']):
        f['evidence_id']=f'{study_id}:candidate:{i+1}'
    catalog={d.id:d for d in EXPANDED_CATALOG}
    report['review_focus']=REVIEW_FOCUS.get(canonical_region,'Confirm anatomy and acquisition coverage')
    for f in report['findings']:
        target=catalog.get(f['label'])
        f['catalog_target']=target.id if target else None
        f['catalog_compatible']=None if target is None else region=='general' or any(a.region==canonical_region for a in target.inputs)
        f['review_prompt']='Confirm candidate location, extent and acquisition suitability; no diagnostic conclusion.'
    report['limitations']='Research model candidates only; acquisition quality and diagnostic completeness not established.'
    return report

# Review prompts are descriptive, not diagnostic rules.
REVIEW_FOCUS = {
 'brain':'Location, laterality, mass effect and sequence coverage',
 'head_neck':'Compartment, laterality and adjacent structures',
 'chest':'Lobe, laterality, pleural and mediastinal relationships',
 'cardiovascular':'Chamber or vessel segment and acquisition phase',
 'abdomen':'Organ, segment and adjacent structures',
 'pelvis':'Organ, compartment and adjacent structures',
 'spine':'Vertebral level, canal and neural foramina',
 'upper_limb':'Bone or joint, laterality and alignment',
 'lower_limb':'Bone or joint, laterality and alignment',
 'whole_body':'Anatomical distribution and acquisition coverage',
 'breast':'Laterality, quadrant and acquisition sequence',
 'skin':'Site, scale and image quality',
 'colorectal':'Bowel segment, morphology and visualization quality',
}
