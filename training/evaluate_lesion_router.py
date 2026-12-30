"""Evaluate frozen lesion masks together with the frozen automatic image-type router."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from api.research_vision import anatomy_features,probability,anatomy_distance,noise_like
from datasets.msd_lesions import TASKS
from training.lesion_data import load_data
from training.train_lesion_unet import metrics,serving_masks


def evaluate(root,runs):
    with np.load(runs/'anatomy/anatomy.npz',allow_pickle=False) as archive:model={k:archive[k] for k in archive.files}
    anatomy=json.loads((runs/'anatomy/vision-manifest.json').read_text())
    for task in ('brain','chest','abdomen'):
        data=load_data(task,root);run=runs/task
        evaluation=json.loads((run/'evaluation.json').read_text())
        reports={}
        with np.load(run/'heldout-predictions.npz',allow_pickle=False) as outputs:
            for split,maps_key in [('val','validation_probabilities'),('test','probabilities')]:
                at=data['splits']==split
                images=[Image.fromarray(im) for im in data['images'][at]]
                features=np.array([anatomy_features(im) for im in images])
                scores=probability(features,model);predicted=scores.argmax(axis=1)
                distances=anatomy_distance(features,model,predicted)
                accepted=(scores.max(axis=1)>=model['thresholds'][predicted])&(distances<=model['radii'][predicted])
                accepted&=np.asarray([not noise_like(im) and float(f[:784].std())>=.025 for im,f in zip(images,features)])
                correct=accepted&(model['class_ids'][predicted]==TASKS[task]['image_type'])
                masks=serving_masks(outputs[maps_key],evaluation['threshold']);masks[~correct]=False
                positive=data['masks'][at].any(axis=(1,2))
                reports[split]={**metrics(data['masks'][at],masks,data['cases'][at]),
                    'positive_correct_route_coverage':float(correct[positive].mean()) if positive.any() else 0,
                    'all_source_slice_route_coverage':float(correct.mean()),
                    'routing_note':'Unannotated CT slices may contain another body region; source scan identity is not a body-part label. Negative FP metrics concern this target only, not all findings from other routed models.'}
        passed=anatomy['anatomy']['experimental_enabled'] and all(m['positive_correct_route_coverage']>=.8 and (m['positive_mean_dice'] or 0)>=.45 and (m['negative_slice_false_positive_rate'] or 0)<=.35 for m in reports.values())
        evaluation.update(router_evaluation=reports,router_evaluation_passed=bool(passed))
        (run/'evaluation.json').write_text(json.dumps(evaluation,indent=2),encoding='utf-8')
        print(task,json.dumps(reports),'router gate',passed,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--runs-root',type=Path,required=True)
    a=p.parse_args();evaluate(a.data_root,a.runs_root)
