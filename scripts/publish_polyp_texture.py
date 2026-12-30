"""Publish an evaluated compact polyp improvement without changing anatomy coverage."""
import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def publish(run):
    evaluation=json.loads((run/'evaluation.json').read_text())
    weights=run/'localization.npz'
    if evaluation['experimental_enabled'] is not True or evaluation['clinical_enabled'] is not False:
        raise ValueError('This candidate did not pass improvement eligibility')
    if weights.stat().st_size>2_000_000 or hashlib.sha256(weights.read_bytes()).hexdigest()!=evaluation['sha256']:
        raise ValueError('Evaluated artifact checksum mismatch')
    version=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');tag='research-polyp-texture-'+version
    url='https://github.com/kkrafvyn/medicalimaging/releases/tag/'+tag
    artifacts=ROOT/'api/artifacts';manifest=json.loads((artifacts/'vision-manifest.json').read_text())
    manifest.update(version=version)
    manifest['localization']={'file':'localization.npz',**evaluation}
    card=run/'MODEL-CARD.md'
    card.write_text('# Local CPU polyp texture model improvement\n\n'
        'Research only. Clinical use and independent clinical validation remain disabled. '
        'Kvasir-SEG polyp-positive images only; normal-image specificity is unmeasured. '
        'Perceptual-hash grouped image splits are unchanged from the first run; patient independence is unverified. '
        'These same benchmark test images were evaluated previously; this is not a new external cohort.\n\n'
        'The 128x128 NumPy MLP adds image-relative colour and multiscale texture features. '
        'Checkpoint and mask threshold were selected on validation images. The old model was evaluated against the same '
        '128px test annotations and cleanup rules for the reported direct comparison. '
        'The numerical gain does not establish clinical performance or statistical significance.\n\n'
        'Data: Kvasir-SEG, https://datasets.simula.no/kvasir-seg/. Research and education only; commercial use requires written permission. '
        'Cite Jha et al., Kvasir-SEG: A Segmented Polyp Dataset (2020). '
        'Anatomy recognition is unchanged; its MedNIST sources retain CC BY-SA 4.0 attribution to Bradley J. Erickson/Mayo Clinic and upstream TCIA/RSNA/NIH. '
        'See the original recognition model card and release for its scope.\n\n```json\n'+json.dumps(evaluation,indent=2)+'\n```\n',encoding='utf-8')
    shutil.copy2(weights,artifacts/'localization.npz')
    shutil.copy2(card,artifacts/'POLYP-TEXTURE-MODEL-CARD.md')
    (artifacts/'vision-manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    subprocess.run(['gh','release','create',tag,'--target','main','--prerelease','--title','Locally trained 128px polyp texture improvement','--notes-file',str(card),str(weights),str(run/'evaluation.json'),str(run/'localization.history.json'),str(card)],cwd=ROOT,check=True)
    status_path=ROOT/'api/data/model-status.json';status=json.loads(status_path.read_text())
    for model in status['models']:
        if model.get('region')=='colorectal' and model.get('task')=='localization':model['experimental_enabled']=False
    status['models'].append({'model_id':'local-polyp-texture-v2','name':'Colorectal candidate masks · texture v2',
        'version':version,'architecture':evaluation['architecture'],'task':'localization','region':'colorectal','device':'CPU',
        'description':'128px polyp candidates with a measured improvement on the existing image-group test split.',
        'experimental_enabled':True,'clinical_enabled':False,'research_enabled':False,'evaluation_reviewed':False,
        'evaluation':{'metrics':evaluation['metrics'],'validation':evaluation['validation'],'previous_same_grid':evaluation['previous_deployed_same_grid']},
        'limitations':evaluation['limitations'],'release_url':url})
    status_path.write_text(json.dumps(status,indent=2),encoding='utf-8')
    print(url,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args();publish(a.run)
