"""Render a finite Cloud Run GPU job from explicit, pinned operator configuration.

This command only writes configuration. It cannot create or bill cloud resources.
"""
import argparse
import json
import re
from pathlib import Path


def render(*,project,region,image,service_account,database_secret,manifest_source,job='imaging-gpu-worker'):
    for value in (project,region,job,database_secret):
        if not re.fullmatch('[a-z][a-z0-9-]{1,62}',value):raise ValueError('Invalid cloud resource name')
    if not re.fullmatch(r'[a-z0-9.-]+\.pkg\.dev/[a-z0-9/_-]+@sha256:[a-f0-9]{64}',image):
        raise ValueError('An immutable Artifact Registry image digest is required')
    if not re.fullmatch(r'[a-z0-9-]+@'+re.escape(project)+r'\.iam\.gserviceaccount\.com',service_account):
        raise ValueError('A service identity in the chosen project is required')
    if (not isinstance(manifest_source,dict) or not manifest_source.get('bucket') or not manifest_source.get('name')
            or not str(manifest_source.get('generation','')).isdigit()
            or int(manifest_source['generation'])<1
            or not re.fullmatch('[a-f0-9]{64}',manifest_source.get('sha256',''))):
        raise ValueError('Generation-pinned, checksum-verified GCS model manifest required')
    return {
      'apiVersion':'run.googleapis.com/v1','kind':'Job',
      'metadata':{'name':job,'labels':{'cloud.googleapis.com/location':region}},
      'spec':{'template':{
        'metadata':{'annotations':{'run.googleapis.com/gpu-zonal-redundancy-disabled':'true'}},
        'spec':{'taskCount':1,'parallelism':1,'template':{'spec':{
          'serviceAccountName':service_account,'maxRetries':0,'timeoutSeconds':'300',
          'nodeSelector':{'run.googleapis.com/accelerator':'nvidia-l4'},
          'containers':[{'image':image,'command':['python','-m','imaging_core.cloud_service'],
            'args':['run-once'],
            'env':[
              {'name':'WORKER_DEVICE','value':'cuda'},
              {'name':'DATABASE_SCHEMA','value':'imaging_gpu'},
              {'name':'DATABASE_URL','valueFrom':{'secretKeyRef':{'name':database_secret,'key':'latest'}}},
              {'name':'MODEL_MANIFEST_GCS','value':json.dumps(manifest_source,separators=(',',':'))},
              {'name':'RESEARCH_BUCKET','value':manifest_source['bucket']},
              {'name':'MODEL_CACHE','value':'/tmp/imaging-models'}],
            'resources':{'limits':{'cpu':'4','memory':'16Gi','nvidia.com/gpu':'1'}}}]
        }}}
      }}
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('project','region','image','service-account','database-secret'):
        p.add_argument('--'+key,required=True)
    p.add_argument('--manifest-source',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    configuration=render(project=a.project,region=a.region,image=a.image,service_account=a.service_account,
                         database_secret=a.database_secret,
                         manifest_source=json.loads(a.manifest_source.read_text(encoding='utf-8')))
    a.output.write_text(json.dumps(configuration,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
