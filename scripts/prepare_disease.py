import argparse,json
from pathlib import Path
from imaging_core.dataset_prepare import prepare

def main():
    p=argparse.ArgumentParser(); p.add_argument('--csv',required=True); p.add_argument('--root',required=True); p.add_argument('--output',required=True); p.add_argument('--source',required=True); p.add_argument('--mapping',required=True); a=p.parse_args()
    print(json.dumps(prepare(a.csv,a.root,a.output,source=a.source,mapping=json.loads(Path(a.mapping).read_text())),indent=2))
if __name__=='__main__': main()
