"""Publish completed local lesion runs, retaining unsupported/failed tasks as disabled."""
import argparse
import hashlib
import json
import shutil
import subprocess
import time
from datetime import datetime,timezone
from pathlib import Path

REPO=Path(__file__).resolve().parents[1]
ARTIFACTS=REPO/'api/artifacts'
INFO={
    'polyp':('ColorectalEndoscopy','Colorectal polyp','colorectal'),
    'brain':('BrainFLAIR','Brain FLAIR whole-tumour abnormality','brain'),
    'chest':('ChestCT','Lung tumour on CT','chest'),
    'abdomen':('AbdomenCT','Hepatic tumour on CT','abdomen'),
}


def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')


def candidate_settings(task,evaluation,models,legacy_score=0):
    image_type=INFO[task][0]
    matching=next((m for m in models if m['sha256']==evaluation['sha256']),None)
    model_id=matching['model_id'] if matching else task+'-lesion-unet-'+evaluation['sha256'][:10]
    filename=matching['file'] if matching else task+'-unet-'+evaluation['sha256'][:10]+'.onnx'
    enabled=bool(evaluation['experimental_enabled'])
    if task!='polyp':enabled=enabled and evaluation.get('router_evaluation_passed') is True
    active=[m for m in models if m['image_type']==image_type and m['experimental_enabled']]
    if not any(m['sha256']==evaluation['sha256'] for m in active):
        previous=[legacy_score] if task=='polyp' else []
        previous += [m['evaluation']['metrics']['positive_mean_dice'] for m in active]
        if previous:enabled=enabled and evaluation['test']['positive_mean_dice']>max(previous)+.02
    return enabled,model_id,filename


def publish(runs,data_root,tasks):
    receipt=runs/('publication-'+'-'.join(tasks)+'.json')
    state=json.loads(receipt.read_text()) if receipt.exists() else {'version':datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}
    version=state['version'];tag='research-lesion-unet-'+version
    url='https://github.com/kkrafvyn/medicalimaging/releases/tag/'+tag
    manifest_path=ARTIFACTS/'lesion-manifest.json'
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {'models':[]}
    manifest.update(version=version,clinical_enabled=False,evaluation_reviewed=False,
                    reference='https://registry.opendata.aws/msd/',
                    split_protocol='MSD source-case disjoint; Kvasir perceptual-hash groups disjoint (patient identity unverified).')
    evaluations=[];assets=[]
    release_files=runs/'publication-assets';release_files.mkdir(exist_ok=True)
    for task in tasks:
        run=runs/task;evaluation=json.loads((run/'evaluation.json').read_text())
        if evaluation.get('clinical_enabled') is not False:raise ValueError('Clinical use is not allowed')
        weights=run/evaluation['file']
        if weights.name!=evaluation['file'] or weights.stat().st_size>2_000_000 or hashlib.sha256(weights.read_bytes()).hexdigest()!=evaluation['sha256']:
            raise ValueError('Invalid evaluated artifact')
        image_type,target,region=INFO[task]
        limitations=evaluation['limitations']+[
            'Input sequence, orientation, and display window must match the source preprocessing.',
            'Unsupported or misrouted images may still receive incorrect predictions.']
        if task=='brain':limitations+=['Axial, skull-stripped FLAIR MRI only. The router cannot verify MRI sequence; no brain CT or arbitrary MRI lesion support.']
        if task=='chest':limitations+=['Axial lung-window CT only (-1000 to 400 HU). No chest X-ray lesion detection.']
        if task=='abdomen':limitations+=['Axial abdominal soft-tissue-window CT only (-150 to 250 HU). Hepatic tumour annotations only; not vessels or every abdominal finding.']
        entry={k:evaluation[k] for k in ('file','sha256','input_size','threshold','experimental_enabled')}
        previous=json.loads((ARTIFACTS/'vision-manifest.json').read_text())['localization']['metrics']['mean_dice']
        enabled,model_id,filename=candidate_settings(task,evaluation,manifest['models'],previous)
        entry.update(model_id=model_id,file=filename,experimental_enabled=enabled,image_type=image_type,target=target,region=region,
                     limitations=limitations,evaluation={'metrics':evaluation['test'],'validation':evaluation['validation']},release_url=url)
        if enabled:
            for old in manifest['models']:
                if old['image_type']==image_type:old['experimental_enabled']=False
        manifest['models']=[m for m in manifest['models'] if m['model_id']!=entry['model_id']]+[entry]
        shutil.copy2(weights,ARTIFACTS/filename)
        evaluations.append((task,evaluation,entry))
        if task!='polyp':
            task_folders={'brain':'Task01_BrainTumour','chest':'Task06_Lung','abdomen':'Task08_HepaticVessel'}
            cohort=json.loads((data_root/'msd'/task_folders[task]/'cohort.json').read_text())
            metadata=cohort['source_metadata']
            provenance={'reference':cohort['reference'],'citation':cohort['citation'],'license':cohort['license'],
                        'source_metadata':{k:metadata.get(k) for k in ('name','description','reference','licence','release','modality','labels')},
                        'split_protocol':cohort['split_protocol'],'coverage':cohort['coverage'],
                        'cases':[{k:r[k] for k in ('case_id','split','image_source','mask_source')} for r in cohort['records']]}
            provenance_path=release_files/(task+'-source-provenance.json');write(provenance_path,provenance);assets.append(str(provenance_path))
        for source,name in [(run/'evaluation.json',task+'-evaluation.json'),(run/'history.json',task+'-history.json')]:
            shutil.copy2(source,release_files/name);assets.append(str(release_files/name))
        assets.append(str(weights))
    anatomy_run=runs/'anatomy';anatomy=None
    if len(tasks)>1 and (anatomy_run/'vision-manifest.json').exists():
        anatomy=json.loads((anatomy_run/'vision-manifest.json').read_text())
        if anatomy['anatomy']['experimental_enabled'] is True:
            old=json.loads((ARTIFACTS/'vision-manifest.json').read_text())
            anatomy['localization']=old['localization'];anatomy['source_archives']=old.get('source_archives',{})
            shutil.copy2(anatomy_run/'anatomy.npz',ARTIFACTS/'anatomy.npz')
            write(ARTIFACTS/'vision-manifest.json',anatomy)
            shutil.copy2(anatomy_run/'vision-manifest.json',release_files/'anatomy-vision-manifest.json')
            assets += [str(anatomy_run/'anatomy.npz'),str(anatomy_run/'anatomy-evaluation.json'),str(release_files/'anatomy-vision-manifest.json')]
    write(manifest_path,manifest)
    paragraphs=['# Local CPU lesion U-Net research models','',f'Version: {version}. Clinical use is disabled. Independent clinical evaluation is absent.','',
                'The interface remains unified. Only the image-type/target combinations marked enabled in the manifest can generate candidates. An unsuccessful training task is published as disabled. Organ masks and classifier attention are never presented as faulty tissue.','',
                'MSD source cases are separated before slice sampling (70/15/15). First cohorts are bounded to 80 brain, up to 64 lung, and 80 hepatic cases, selected by hashed source identifiers before viewing labels. Every case contributes up to 16 lesion-positive and 12 non-lesion axial slices. Metrics describe this sampled-slice task, not complete volumes. Non-lesion slices come from affected cases and are not healthy controls. Kvasir uses the existing perceptual-group split; patient independence and normal-image specificity remain unverified.','',
                'MSD: CC BY-SA 4.0, MONAI-hosted Medical Segmentation Decathlon, accessed 2026-12-30. Cite Antonelli et al., Nature Communications 13:4128 (2022), and Simpson et al., arXiv:1902.09063 (2019). Source task metadata and per-member checksums are retained locally.','',
                'Kvasir-SEG: research and education only; commercial use requires written permission. Cite Jha et al., Kvasir-SEG: A Segmented Polyp Dataset (2020), and https://datasets.simula.no/kvasir-seg/. The original MedNIST recognition data retains CC BY-SA 4.0 attribution to Bradley J. Erickson/Mayo Clinic and upstream TCIA/RSNA/NIH. Code licensing does not replace dataset/model restrictions.','']
    for task,evaluation,entry in evaluations:
        paragraphs.extend([f'## {entry["target"]}',f'Experimental enabled: {entry["experimental_enabled"]}',
                           '\n'.join(entry['limitations']),'```json',json.dumps(evaluation,indent=2),'```',''])
    card=runs/('MODEL-CARD-'+version+'.md');card.write_text('\n'.join(paragraphs),encoding='utf-8')
    shutil.copy2(card,ARTIFACTS/'LESION-MODEL-CARD.md')
    if len(tasks)>1:shutil.copy2(card,ARTIFACTS/'MODEL-CARD.md')
    assets.extend([str(card),str(manifest_path)])
    write(receipt,{**state,'tag':tag,'release_url':url})
    for attempt in range(5):
        try:
            view=subprocess.run(['gh','release','view',tag],cwd=REPO,capture_output=True,text=True)
            if view.returncode:
                message=view.stderr.lower()
                if not ('not found' in message or '404' in message):
                    raise RuntimeError('GitHub release lookup temporarily failed')
                subprocess.run(['gh','release','create',tag,'--target','main','--draft','--prerelease','--title','Local CPU lesion U-Net research models','--notes-file',str(card)],cwd=REPO,check=True)
            subprocess.run(['gh','release','upload',tag,*assets,'--clobber'],cwd=REPO,check=True)
            subprocess.run(['gh','release','edit',tag,'--draft=false','--prerelease'],cwd=REPO,check=True)
            break
        except (subprocess.CalledProcessError,RuntimeError):
            if attempt==4:raise
            print('Retrying GitHub publication after a temporary failure',flush=True);time.sleep(5)
    status_path=REPO/'api/data/model-status.json';status=json.loads(status_path.read_text())
    if anatomy and anatomy['anatomy']['experimental_enabled'] is True:
        for old in status['models']:
            if old['model_id'].startswith('local-anatomy-'):old['experimental_enabled']=False
        status['models']=[m for m in status['models'] if m['model_id']!='local-anatomy-v2']+[{
            'model_id':'local-anatomy-v2','name':'Expanded image-type recognition','version':anatomy['version'],
            'task':'single_label','region':'multiple','architecture':'NumPy MLP 790-96-8','device':'CPU',
            'description':'Eight supported source image types, including axial brain FLAIR MRI; not universal anatomy recognition.',
            'experimental_enabled':True,'clinical_enabled':False,'research_enabled':False,'evaluation_reviewed':False,
            'evaluation':{'metrics':anatomy['anatomy']['metrics']},'limitations':[anatomy['split_protocol'],'Sequence and CT window compatibility must be confirmed.'],
            'release_url':url}]
    for task,evaluation,entry in evaluations:
        if task=='polyp' and entry['experimental_enabled']:
            for old in status['models']:
                if old.get('region')=='colorectal' and old.get('task')=='localization':old['experimental_enabled']=False
        model={'model_id':entry['model_id'],'name':entry['target']+' candidates','version':version,'task':'localization',
               'region':entry['region'],'architecture':'TinyUNet 128x128','device':'CPU','description':entry['target']+' candidates on compatible axial/source images only.',
               'experimental_enabled':entry['experimental_enabled'],'clinical_enabled':False,'research_enabled':False,'evaluation_reviewed':False,
               'evaluation':entry['evaluation'],'limitations':entry['limitations'],'release_url':url}
        status['models']=[m for m in status['models'] if m['model_id']!=entry['model_id']]+[model]
    write(status_path,status)
    print(url,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs-root',type=Path,required=True);p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--tasks',nargs='+',choices=INFO,required=True);a=p.parse_args();publish(a.runs_root,a.data_root,a.tasks)
