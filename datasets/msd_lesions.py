"""Acquire paired, labelled MSD cases directly from public S3 tar byte ranges.

No archive extraction or cloud account. Source identity and member hashes are
recorded. Cohorts and patient splits are fixed before pixel/mask inspection.
"""
import argparse
import hashlib
import io
import json
import tarfile
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen

TASKS = {
    'brain': {'archive': 'Task01_BrainTumour', 'limit': 80, 'image_type': 'BrainFLAIR',
              'target': 'FLAIR abnormality / whole tumour', 'mask_labels': [1, 2, 3]},
    'chest': {'archive': 'Task06_Lung', 'limit': 64, 'image_type': 'ChestCT',
              'target': 'Lung tumour', 'mask_labels': [1]},
    'abdomen': {'archive': 'Task08_HepaticVessel', 'limit': 80, 'image_type': 'AbdomenCT',
                'target': 'Hepatic tumour (not vessels)', 'mask_labels': [2]},
}
REFERENCE = 'https://registry.opendata.aws/msd/'
RANGE_SLOTS=threading.BoundedSemaphore(6)


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


class RemoteTar:
    def __init__(self, task, root):
        self.name = TASKS[task]['archive']
        self.root = Path(root) / self.name
        self.root.mkdir(parents=True, exist_ok=True)
        hosts=('msd-for-monai-eu.s3.eu-west-2.amazonaws.com','msd-for-monai.s3.us-west-2.amazonaws.com')
        for attempt in range(6):
            self.url=f'https://{hosts[attempt%2]}/{self.name}.tar'
            try:
                with urlopen(Request(self.url, method='HEAD'), timeout=30) as response:
                    self.size = int(response.headers['Content-Length'])
                    self.etag = response.headers['ETag']
                break
            except (OSError,TimeoutError):
                if attempt==5:raise
                print(self.name,'retrying source connection',flush=True)
        self.block_start, self.block = -1, b''

    def read_range(self, start, length):
        if not 0 <= start < self.size or length > 400_000_000:
            raise ValueError('Invalid source range')
        end = min(start + length, self.size) - 1
        for attempt in range(5):
            try:
                url = self.url + f'?lesion_range={start}-{end}'
                req = Request(url, headers={'Range': f'bytes={start}-{end}', 'If-Match': self.etag})
                with RANGE_SLOTS, urlopen(req, timeout=45) as response:
                    if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{self.size}':
                        raise OSError('Unexpected source range response')
                    data = response.read(length + 1)
                if len(data) != end-start+1:
                    raise OSError('Incomplete source range')
                return data
            except (OSError, TimeoutError):
                if attempt == 4:
                    raise
                time.sleep(1)

    def header(self, offset):
        if not self.block_start <= offset <= self.block_start + len(self.block) - 512:
            self.block_start, self.block = offset, self.read_range(offset, min(getattr(self,'index_block',4096), self.size-offset))
        start = offset-self.block_start
        return self.block[start:start+512]

    def index(self):
        cache = self.root / 'archive-index.json'
        partial=self.root/'archive-index.partial.json'
        if cache.exists():
            record = json.loads(cache.read_text())
            if record['etag'] == self.etag and record['size'] == self.size:
                return record['members']
        offset, members = 0, {}
        if partial.exists():
            record=json.loads(partial.read_text())
            if record['etag']==self.etag and record['size']==self.size:
                offset,members=record['offset'],record['members']
        print(self.name,'indexing from',offset,'members',len(members),flush=True)
        while offset + 512 <= self.size:
            block = self.header(offset)
            if not any(block):
                break
            info = tarfile.TarInfo.frombuf(block, 'utf-8', 'strict')
            self.index_block=262144 if '/labelsTr/' in info.name else 4096
            name = str(PurePosixPath(info.name))
            if info.isfile() and '..' not in PurePosixPath(name).parts and not name.startswith('/'):
                members[name] = {'offset': offset+512, 'size': info.size}
            offset += 512 + ((info.size+511)//512)*512
            if len(members) % 10 == 0:
                print(self.name, 'indexed', len(members), flush=True)
                save_json(partial,{'url':self.url,'etag':self.etag,'size':self.size,'offset':offset,'members':members})
        save_json(cache, {'url': self.url, 'etag': self.etag, 'size': self.size, 'members': members})
        return members

    def parallel_index(self,workers=8):
        """Index independent tar regions; validate seeded headers by magic/checksum.

        Each region begins at its first complete tar header. The preceding region
        owns the member spanning its boundary, so no source member is lost.
        """
        cache=self.root/'archive-index.json'
        if cache.exists():
            record=json.loads(cache.read_text())
            if record['etag']==self.etag and record['size']==self.size:return record['members']
        legacy=self.root/'archive-index.partial.json'
        known={};known_offset=0
        if legacy.exists():
            record=json.loads(legacy.read_text())
            if record['etag']==self.etag and record['size']==self.size:
                known,known_offset=record['members'],record['offset']
        boundaries=[(i*self.size//workers//512)*512 for i in range(workers)]+[self.size]
        def region(index):
            start,end=boundaries[index:index+2]
            part=self.root/f'archive-region-{index}.json'
            members={n:e for n,e in known.items() if start<=e['offset']-512<end}
            offset=max(start,known_offset) if known_offset>start else start
            valid_part=False
            if part.exists():
                saved=json.loads(part.read_text())
                if saved['etag']==self.etag and saved['start']==start and saved['end']==end:
                    members,offset=saved['members'],saved['offset']
                    valid_part=True
            if offset>=end:return members
            # Find the first true header after a boundary inside a compressed member.
            seeded=(offset==0 or offset==known_offset or valid_part)
            while not seeded and offset<end:
                length=min(1024*1024,self.size-offset)
                block=self.read_range(offset,length)
                for relative in range(0,len(block)-511,512):
                    candidate=block[relative:relative+512]
                    if not candidate[257:263].startswith(b'ustar'):continue
                    try:info=tarfile.TarInfo.frombuf(candidate,'utf-8','strict')
                    except (tarfile.HeaderError,UnicodeError):continue
                    if info.name.startswith(self.name+'/'):
                        offset+=relative;seeded=True;break
                if not seeded:offset+=len(block)
            block_start=-1;block=b'';read_size=4096
            while offset+512<=self.size and offset<end:
                if not block_start<=offset<=block_start+len(block)-512:
                    block_start=offset;block=self.read_range(offset,min(read_size,self.size-offset))
                header=block[offset-block_start:offset-block_start+512]
                if not any(header):break
                info=tarfile.TarInfo.frombuf(header,'utf-8','strict');name=str(PurePosixPath(info.name))
                read_size=262144 if '/labelsTr/' in name else 4096
                if info.isfile() and '..' not in PurePosixPath(name).parts and name.startswith(self.name+'/'):
                    members[name]={'offset':offset+512,'size':info.size}
                offset+=512+((info.size+511)//512)*512
                if len(members)%10==0:
                    save_json(part,{'etag':self.etag,'start':start,'end':end,'offset':offset,'members':members})
                    print(self.name,'region',index,'members',len(members),flush=True)
            save_json(part,{'etag':self.etag,'start':start,'end':end,'offset':max(offset,end),'members':members})
            return members
        with ThreadPoolExecutor(max_workers=workers) as pool:
            parts=list(pool.map(region,range(workers)))
        members={name:entry for part in parts for name,entry in part.items()}
        save_json(cache,{'url':self.url,'etag':self.etag,'size':self.size,'members':members})
        return members

    def member(self, name, entry):
        digest = hashlib.sha256(name.encode()).hexdigest()[:16]
        path = self.root / (digest + '-' + PurePosixPath(name).name)
        receipt = path.with_name(path.name+'.json')
        if path.exists() and receipt.exists():
            record = json.loads(receipt.read_text())
            if record['etag'] == self.etag and path.stat().st_size == entry['size'] and hashlib.sha256(path.read_bytes()).hexdigest() == record['sha256']:
                return path, record
        # Each member resumes independently; interrupted large volumes retain complete chunks.
        parts=self.root/(path.name+'.parts-'+hashlib.sha256(self.etag.encode()).hexdigest()[:8])
        parts.mkdir(exist_ok=True);block=1024*1024
        def fetch_part(index):
            start=index*block;length=min(block,entry['size']-start)
            chunk=parts/str(index)
            if not chunk.exists() or chunk.stat().st_size!=length:
                payload=self.read_range(entry['offset']+start,length)
                temporary=chunk.with_suffix('.partial');temporary.write_bytes(payload);temporary.replace(chunk)
            return chunk
        with ThreadPoolExecutor(max_workers=4) as pool:
            chunks=list(pool.map(fetch_part,range((entry['size']+block-1)//block)))
        data=b''.join(chunk.read_bytes() for chunk in chunks)
        record = {'member': name, 'etag': self.etag, 'url': self.url,
                  'size': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
        temporary = path.with_name(path.name+'.partial')
        temporary.write_bytes(data); temporary.replace(path)
        save_json(receipt, record)
        return path, record


def acquire_task(task, root):
    source = RemoteTar(task, root)
    members = source.index() if task=='chest' else source.parallel_index()
    metadata_name = next(n for n in members if n.endswith('/dataset.json'))
    metadata_path, _ = source.member(metadata_name, members[metadata_name])
    metadata = json.loads(metadata_path.read_text())
    # Fail before training if the public task annotations differ from the declared target.
    actual_labels = {int(k): v for k,v in metadata['labels'].items()}
    if task == 'abdomen' and 'tum' not in actual_labels.get(2, '').lower():
        raise ValueError('Expected a separate hepatic tumour label; vessels are not lesions')
    entries = sorted(metadata['training'], key=lambda pair: pair['image'])
    rng_order = sorted(entries, key=lambda pair: hashlib.sha256(('lesion-cohort-v2:'+pair['image']).encode()).hexdigest())
    selected = rng_order[:TASKS[task]['limit']]
    count = len(selected)
    records = []
    def acquire(pair_index):
        index, pair = pair_index
        image_name = source.name+'/'+pair['image'].removeprefix('./')
        mask_name = source.name+'/'+pair['label'].removeprefix('./')
        image_path, image_record = source.member(image_name, members[image_name])
        mask_path, mask_record = source.member(mask_name, members[mask_name])
        split = 'train' if index < int(count*.7) else 'val' if index < int(count*.85) else 'test'
        record = {'case_id': PurePosixPath(image_name).name.removesuffix('.nii.gz'), 'split': split,
                  'image': str(image_path.resolve()), 'mask': str(mask_path.resolve()),
                  'image_source': image_record, 'mask_source': mask_record}
        print(task, index+1, '/', count, split, record['case_id'], flush=True)
        return record
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(acquire, enumerate(selected)))
    manifest = {'task': task, **TASKS[task], 'license': metadata.get('licence',metadata.get('license')),
                'reference': REFERENCE, 'citation': 'Antonelli et al., The Medical Segmentation Decathlon, Nature Communications 13, 4128 (2022).',
                'source_metadata': metadata, 'records': records,
                'split_protocol': 'Deterministic source-case disjoint 70/15/15; selected by source ID before image/label inspection.',
                'coverage': 'Bounded first cohort; not the complete source dataset. No independent external validation.'}
    save_json(source.root/'cohort.json', manifest)
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--task', choices=TASKS, required=True)
    args = p.parse_args()
    acquire_task(args.task, args.root)
