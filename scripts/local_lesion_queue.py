"""Run the authorized local CPU training queue, optionally publishing evaluated results.

Raw data and training logs stay in the supplied local directories. --publish
commits only compact model artifacts and receipts to origin/main, after tests.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
from pathlib import Path

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from datasets.msd_lesions import TASKS,acquire_task


def main(args):
    runs=args.runs_root.resolve();root=args.data_root.resolve();runs.mkdir(parents=True,exist_ok=True)
    status_path=runs/'queue-status.json'
    environment={**os.environ,'OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4','PYTHONUNBUFFERED':'1'}
    def status(stage,**extra):
        record={'stage':stage,'pid':os.getpid(),'updated_at':datetime.now(timezone.utc).isoformat(),'clinical_enabled':False,**extra}
        temporary=status_path.with_suffix('.partial');temporary.write_text(json.dumps(record,indent=2));temporary.replace(status_path)
        print(json.dumps(record),flush=True)
    def command(arguments,log):
        with log.open('a',encoding='utf-8') as output:
            subprocess.run(arguments,cwd=REPO,env=environment,stdout=output,stderr=subprocess.STDOUT,check=True)
    def train_task(task):
        output=runs/task
        if (output/'evaluation.json').exists():
            record=json.loads((output/'evaluation.json').read_text());file=output/record['file']
            if file.exists() and hashlib.sha256(file.read_bytes()).hexdigest()==record['sha256']:return
            raise ValueError('Completed task artifact changed')
        status('training',task=task)
        command([args.python,'-m','training.train_lesion_unet','--task',task,'--data-root',str(root),'--output',str(output),'--epochs',str(args.epochs)],runs/(task+'-training.log'))
    def publish(tasks):
        if not args.publish:return
        status('publishing',tasks=tasks)
        # Never accidentally commit someone else's staged changes.
        if subprocess.run(['git','diff','--cached','--quiet'],cwd=REPO).returncode!=0:
            raise RuntimeError('The staging area has unrelated changes; publication paused')
        command([args.python,str(REPO/'scripts/publish_lesions.py'),'--runs-root',str(runs),'--data-root',str(root),'--tasks',*tasks],runs/'publication.log')
        command([args.python,'-m','unittest','discover','-s','tests','-p','test_research*.py'],runs/'publication.log')
        command([args.python,'-m','unittest','discover','-s','tests','-p','test_api.py'],runs/'publication.log')
        subprocess.run(['git','add','--','api/artifacts','api/data/model-status.json'],cwd=REPO,check=True)
        subprocess.run(['git','diff','--cached','--check'],cwd=REPO,check=True)
        if subprocess.run(['git','diff','--cached','--quiet'],cwd=REPO).returncode!=0:
            subprocess.run(['git','commit','-m','Publish evaluated local lesion models: '+', '.join(tasks)],cwd=REPO,check=True)
            subprocess.run(['git','push','origin','main'],cwd=REPO,check=True)
    try:
        status('checking_environment')
        for attempt in range(240 if args.wait_for_environment else 1):
            try:
                command([args.python,'-c','import torch,numpy,PIL,nibabel,onnx,onnxruntime,fastapi,httpx;print(torch.__version__)'],runs/'environment.log')
                break
            except subprocess.CalledProcessError:
                if not args.wait_for_environment or attempt==239:raise
                status('waiting_for_environment',attempt=attempt+1);time.sleep(30)
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures={task:pool.submit(acquire_task,task,root/'msd') for task in TASKS}
            try:
                train_task('polyp');publish(['polyp'])
                status('waiting_for_annotated_cases',tasks=list(TASKS))
                task_for={future:task for task,future in futures.items()}
                for future in as_completed(task_for):
                    task=task_for[future];future.result()
                    train_task(task)
            except Exception as error:
                status('blocked',error=str(error));raise
        status('training_image_type_router')
        command([args.python,'-m','training.expand_anatomy','--data-root',str(root),'--output',str(runs/'anatomy')],runs/'anatomy-training.log')
        status('evaluating_automatic_routing')
        command([args.python,'-m','training.evaluate_lesion_router','--data-root',str(root),'--runs-root',str(runs)],runs/'router-evaluation.log')
        publish(['polyp','brain','chest','abdomen'])
        status('completed',evaluations={task:json.loads((runs/task/'evaluation.json').read_text()) for task in ('polyp','brain','chest','abdomen')})
    except Exception as error:
        status('blocked',error=str(error));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--python',default=sys.executable)
    p.add_argument('--data-root',type=Path,required=True);p.add_argument('--runs-root',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=32);p.add_argument('--publish',action='store_true')
    p.add_argument('--wait-for-environment',action='store_true')
    main(p.parse_args())
