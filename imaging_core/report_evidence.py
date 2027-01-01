"""Version-bound research evidence snapshots, stored transactionally."""
import hashlib, io, json
import numpy as np

def capture(db, study_id, report):
    db.execute('CREATE TABLE IF NOT EXISTS targets(study_id TEXT, name TEXT, mask BLOB, PRIMARY KEY(study_id,name))')
    rows=dict(db.execute('SELECT name,mask FROM targets WHERE study_id=?',(study_id,)))
    volume,spacing=db.execute('SELECT volume,spacing FROM studies WHERE id=?',(study_id,)).fetchone()
    db.execute('CREATE TABLE IF NOT EXISTS geometry(study_id TEXT PRIMARY KEY, affine TEXT)')
    geometry=db.execute('SELECT affine FROM geometry WHERE study_id=?',(study_id,)).fetchone()
    meta=json.dumps({'spacing_mm':json.loads(spacing),'voxel_to_ras_mm':json.loads(geometry[0]) if geometry else None},sort_keys=True,allow_nan=False).encode()
    evidence=[(name,raw,hashlib.sha256(raw).hexdigest()) for name,raw in [('source-volume',volume),('source-geometry',meta)]]
    for finding in report['findings']:
        expected=finding.get('mask_sha256')
        if expected is None: continue
        name=finding['label']; raw=rows.get(name)
        if raw is None or hashlib.sha256(np.load(io.BytesIO(raw),allow_pickle=False).tobytes()).hexdigest()!=expected:
            raise ValueError('Evidence changed before report save')
        evidence.append((finding['evidence_id'],raw,hashlib.sha256(raw).hexdigest()))
    return evidence
