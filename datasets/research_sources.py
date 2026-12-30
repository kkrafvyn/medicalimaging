"""Bounded, resumable acquisition of named research archives; no archive extraction."""
import hashlib
import time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urlencode
from concurrent.futures import ThreadPoolExecutor

SOURCES = {
    'mednist': {
        'url': 'https://huggingface.co/datasets/MONAI/testing_data/resolve/main/MedNIST.tar.gz',
        'original_url': 'https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/MedNIST.tar.gz',
        'filename': 'MedNIST.tar.gz', 'md5': '0bc7306e7427e00ad1c5526a6677552d',
        'sha256': 'f2f4881ff8799a170b10a403495f0ce0ad7486491901cde67a647e6627e7f916',
        'max_bytes': 70_000_000, 'license': 'CC BY-SA 4.0',
        'size': 61834679,
        'reference': 'https://monai.readthedocs.io/projects/monai-deploy-app-sdk/en/2.0.0/notebooks/tutorials/02_mednist_app.html',
    },
    'kvasir_seg': {
        'url': 'https://datasets.simula.no/downloads/kvasir-seg.zip',
        'filename': 'kvasir-seg.zip', 'max_bytes': 60_000_000,
        'size': 46227172,
        'license': 'Research and education only; commercial use requires written permission',
        'reference': 'https://datasets.simula.no/kvasir-seg/',
    },
}


def ranged_download(source, path):
    """Validate every byte range; some gateways return partial responses at EOF."""
    size, block = source['size'], 1024*1024
    parts = path.with_name(path.name+'.parts')
    parts.mkdir(exist_ok=True)
    def part(index):
        start, end = index*block, min(size,(index+1)*block)-1
        target=parts/str(index)
        expected=end-start+1
        if target.exists() and target.stat().st_size==expected:
            return target
        for attempt in range(8):
            existing=target.stat().st_size if target.exists() else 0
            if existing>expected:
                raise ValueError('Invalid cached range length')
            current=start+existing
            if current>end:
                return target
            separator='&' if '?' in source['url'] else '?'
            url=source['url']+separator+urlencode({'research_range_start':current,'research_range_end':end})
            try:
                with urlopen(Request(url,headers={'Range':f'bytes={current}-{end}',
                                                  'User-Agent':'medicalimaging-research/1.0'}),timeout=45) as response:
                    content_range=response.headers.get('Content-Range','')
                    if response.status!=206 or not content_range.startswith(f'bytes {current}-'):
                        raise OSError('Server did not return the requested byte range')
                    with target.open('ab') as output:
                        received=existing
                        while chunk:=response.read(16384):
                            received+=len(chunk)
                            if received>expected:
                                raise ValueError('Range exceeded declared size')
                            output.write(chunk)
                if target.stat().st_size==expected:
                    print(f"Downloaded {path.name} part {index+1}/{(size+block-1)//block}",flush=True)
                    return target
            except (OSError,TimeoutError):
                if attempt==7:raise
                time.sleep(1)
        raise OSError('Range transfer remained incomplete')
    with ThreadPoolExecutor(max_workers=8) as pool:
        ordered=list(pool.map(part,range((size+block-1)//block)))
    temporary=path.with_name(path.name+'.assembling')
    with temporary.open('wb') as output:
        for part_path in ordered:
            output.write(part_path.read_bytes())
    if temporary.stat().st_size!=size:
        raise ValueError('Incomplete assembled source')
    for algorithm in ('md5','sha256'):
        if algorithm in source and hashlib.new(algorithm,temporary.read_bytes()).hexdigest()!=source[algorithm]:
            raise ValueError('Assembled source checksum mismatch')
    temporary.replace(path)


def acquire(name, root):
    source = SOURCES[name]
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / source['filename']
    if path.exists() and path.stat().st_size != source['size']:
        invalid=path.with_name(path.name+f'.incomplete-{int(time.time())}')
        path.replace(invalid)
    if not path.exists():
        ranged_download(source,path)
    if path.stat().st_size > source['max_bytes']:
        raise ValueError('Archive exceeds source size limit')
    data = path.read_bytes()
    for algorithm in ('md5', 'sha256'):
        if algorithm in source and hashlib.new(algorithm, data).hexdigest() != source[algorithm]:
            raise ValueError(f'{name} publisher checksum mismatch')
    print(f'Acquired {name}: {len(data)} bytes, sha256={hashlib.sha256(data).hexdigest()}', flush=True)
    return path


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda name: acquire(name, args.root), SOURCES))
