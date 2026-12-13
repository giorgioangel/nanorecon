#!/usr/bin/env python3
"""Download and verify the selected public PHerc0306B HA data set.

Run from any directory with `uv run download.py`. Interrupted downloads are
resumed from .part files. Existing complete files are verified, not overwritten.
"""
import hashlib
import json
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.request import Request, urlopen

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent
PART_SIZE = 8 << 20
EXPECTED_COUNTS = {'scan0002': 400, 'scan0003': 401, 'scan0005': 13000, 'scan0007': 401}


def etag(path):
    with path.open('rb') as f:
        parts = [hashlib.md5(block).digest() for block in iter(lambda: f.read(PART_SIZE), b'')]
    if len(parts) == 1:
        return parts[0].hex()
    return f'{hashlib.md5(b"".join(parts)).hexdigest()}-{len(parts)}'


def download(obj, base_url):
    key = PurePosixPath(obj['key'])
    if key.is_absolute() or '..' in key.parts or key.parts[0] != 'PHerc0306B':
        raise ValueError(f'Unsafe object key: {key}')
    path = ROOT / 'data' / Path(*key.parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.stat().st_size != obj['size'] or etag(path) != obj['etag']:
            raise RuntimeError(f'Existing file failed size/ETag verification: {path}')
        return path
    part = path.with_name(path.name + '.part')
    offset = part.stat().st_size if part.exists() else 0
    if offset > obj['size']:
        raise RuntimeError(f'Partial file exceeds expected size: {part}')
    if offset < obj['size']:
        headers = {'Range': f'bytes={offset}-'} if offset else {}
        print(f'Downloading {key} from byte {offset:,}', flush=True)
        with urlopen(Request(base_url + quote(str(key), safe='/'), headers=headers), timeout=120) as response:
            if offset and (response.status != 206 or not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-')):
                raise RuntimeError(f'Server did not honor requested range for {key}')
            with part.open('ab' if offset else 'wb') as out:
                while block := response.read(1 << 20):
                    out.write(block)
    if part.stat().st_size != obj['size'] or etag(part) != obj['etag']:
        raise RuntimeError(f'Download failed size/ETag verification; retained {part}')
    part.replace(path)
    return path


def main():
    manifest = json.loads((ROOT / 'config/s3_manifest.json').read_text())
    objects = manifest['objects']
    if len(objects) != 148 or len({o['key'] for o in objects}) != 148:
        raise ValueError('Expected 148 unique objects')
    paths = []
    for i, obj in enumerate(objects, 1):
        paths.append(download(obj, manifest['base_url']))
        print(f'Verified ETag {i}/{len(objects)}: {obj["key"]}', flush=True)
    counts = {}
    master_checked = False
    for path in paths:
        with h5py.File(path) as f:
            if path.name.startswith('det3_'):
                a = f['entry_0000/instrument/det3/data']
                if a.shape[1:] != (1200, 2528) or a.dtype != np.uint16:
                    raise ValueError(f'Unexpected detector shape or dtype: {path}')
                scan = path.parent.name
                counts[scan] = counts.get(scan, 0) + len(a)
            elif path.stem.endswith('_HA_0001'):
                m = f['5.1/measurement']
                a, z = m['mrsrot'][78000:91000], m['mrsz'][78000:91000]
                if (len(a) != 13000 or len(z) != 13000 or
                        not np.all(np.diff(a) > 0) or not np.all(np.diff(z) < 0) or
                        not np.all(m['det3'][78000:91000:100, 600, 1200] > 0)):
                    raise ValueError(f'Invalid HA master traces: {path}')
                master_checked = True
    if counts != EXPECTED_COUNTS or not master_checked:
        raise ValueError(f'Unexpected frame counts or missing HA master: {counts}')
    print(f'All 148 ETags and HDF5 checks passed. Frame counts: {counts}')


if __name__ == '__main__':
    main()
