"""Publish compact experimental weights, reproducibility artifacts, and honest scope."""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path


def publish(run):
    manifest=json.loads((run/'vision-manifest.json').read_text(encoding='utf-8'))
    if manifest.get('clinical_enabled') is not False or manifest.get('evaluation_reviewed') is not False:
        raise ValueError('This publisher only supports explicitly unreviewed, nonclinical experiments')
    root=Path(__file__).resolve().parents[1]
    target=root/'api/artifacts';target.mkdir(exist_ok=True)
    for task in ('anatomy','localization'):
        metadata=manifest[task];file=run/metadata['file']
        if file.stat().st_size>2_000_000 or hashlib.sha256(file.read_bytes()).hexdigest()!=metadata['sha256']:
            raise ValueError('Checkpoint integrity or size check failed')
        shutil.copyfile(file,target/metadata['file'])
    shutil.copyfile(run/'vision-manifest.json',target/'vision-manifest.json')
    notes=run/'MODEL-CARD.md'
    anatomy=manifest['anatomy'];localization=manifest['localization']
    notes.write_text(f'''# Local CPU vision research models

Version: {manifest['version']}. Clinical use is disabled. Independent evaluation review and patient-level split independence have not been established.

## Image-type recognition

Supported training image types: {', '.join(manifest['image_types'])}. These are narrow image-type classes, not universal anatomical understanding. Head CT is not a brain MRI model; hand X-ray is not a whole-leg model. No disease classification is provided by this model.

Held-out image-group test metrics:
```json
{json.dumps(anatomy['metrics'],indent=2)}
```
Acceptance thresholds use validation data only. A feature-distance guard and low-detail checks can abstain, but unknown-image detection is not guaranteed. Model scores are not calibrated clinical probabilities.

## Candidate polyp masks

This supervised pixel-feature MLP uses real Kvasir-SEG masks, not a classification attention heatmap. It predicts a coarse 64x64 candidate mask for colorectal endoscopy only. All Kvasir-SEG images are polyp-positive; normal-image specificity is unmeasured. No mask is produced for recognized head, chest, hand, abdomen CT, or breast MRI images.

Held-out image-group test metrics:
```json
{json.dumps(localization,indent=2)}
```
Spatial-prior baseline is reported alongside the trained model. Candidate areas are not confirmed abnormal tissue, cannot rule out a lesion, and must not drive diagnosis or treatment. Experimental serving is enabled only for models meeting the recorded benchmark criteria.

## Sources and attribution

MedNIST: made available by Bradley J. Erickson, Mayo Clinic, collected from TCIA, RSNA Bone Age Challenge and NIH Chest X-rays. CC BY-SA 4.0; acknowledge original sources. MONAI's published archive checksum was verified. https://monai.readthedocs.io/projects/monai-deploy-app-sdk/en/2.0.0/notebooks/tutorials/02_mednist_app.html

Kvasir-SEG: Jha et al., "Kvasir-SEG: A Segmented Polyp Dataset", Multimedia Modeling (2020), pp. 451–462. Research and education use only; commercial use requires prior written permission. Source terms and citation: https://datasets.simula.no/kvasir-seg/

The source datasets' respective terms apply to their use and to these research artifacts as applicable. This release does not grant commercial-use rights to Kvasir-derived artifacts. Raw dataset images are not included. Model code is versioned in the application repository separately from dataset rights.

## Reproduction

Run `python -m training.train_local_vision --data-root <local-data> --output <new-run-directory>` on a CPU with NumPy and Pillow. Archive checksums, feature preprocessing, grouped split seed, training histories, validation selection and held-out metrics are preserved in the release. The deployed weights have no pickle payloads; loaders verify SHA-256 and use allow_pickle=False.
''',encoding='utf-8')
    shutil.copyfile(notes,target/'MODEL-CARD.md')
    tag='research-local-vision-'+manifest['version']
    subprocess.run(['gh','release','create',tag,'--repo','kkrafvyn/medicalimaging','--target','main',
                    '--prerelease','--title','Local CPU anatomy recognition and polyp candidate masks',
                    '--notes-file',str(notes),str(run/'anatomy.npz'),str(run/'localization.npz'),
                    str(run/'vision-manifest.json'),str(run/'anatomy.history.json'),str(run/'localization.history.json'),
                    str(run/'anatomy-evaluation.json'),str(run/'localization-evaluation.json'),str(notes)],check=True)
    release='https://github.com/kkrafvyn/medicalimaging/releases/tag/'+tag
    inventory_path=root/'api/data/model-status.json'
    inventory=json.loads(inventory_path.read_text(encoding='utf-8'))
    inventory['models']=[m for m in inventory['models'] if m['model_id'] not in ('local-anatomy-v1','local-polyp-mask-v1')]
    for task,identifier,name,region,description in [
        ('anatomy','local-anatomy-v1','Image-type recognition','multiple','Seven trained image types with abstention; experimental, not universal.'),
        ('localization','local-polyp-mask-v1','Colorectal candidate masks','colorectal','Supervised 64x64 polyp candidate masks; no normal-image specificity evaluation.')]:
        entry=manifest[task]
        inventory['models'].append({'model_id':identifier,'name':name,'version':manifest['version'],
            'task':task,'region':region,'architecture':'numpy_mlp','device':'CPU','description':description,
            'experimental_enabled':entry['experimental_enabled'],'evaluation_reviewed':False,
            'clinical_enabled':False,'research_enabled':False,'release_url':release,
            'evaluation':{'split':'perceptual-hash-grouped held-out images','metrics':entry['metrics']},
            'limitations':['Independent clinical review is absent. Patient-level independence is unverified.',
                           'Coverage is limited to the model card; unsupported inputs may be misclassified.']})
    inventory_path.write_text(json.dumps(inventory,indent=2,allow_nan=False),encoding='utf-8')
    print(release)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    publish(p.parse_args().run)
