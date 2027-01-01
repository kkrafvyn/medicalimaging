"""Connect immutable volume objects to the existing evaluated adaptive registry."""
import io
import json
import numpy as np
from .adaptive import analyze


class AdaptiveVolumeHandler:
    def __init__(self, registry, *, spacing_mm, region, modality, preparation,
                 mode='rapid', budget=10., max_voxels=16*1024*1024):
        spacing = np.asarray(spacing_mm, dtype=float)
        if spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing<=0).any():
            raise ValueError('Invalid spacing')
        if max_voxels < 1: raise ValueError('Invalid volume limit')
        self.registry, self.spacing, self.max_voxels = registry, spacing, max_voxels
        self.policy = dict(region=region, modality=modality, preparation=preparation,
                           mode=mode, budget=budget, workers=1)

    def __call__(self, data):
        # Header checks bound allocation before np.load. No pickle or zip inputs.
        volume = load_npy(data, self.max_voxels)
        if volume.ndim != 3: raise ValueError('Expected aligned ZYX volume')
        maps, _, receipt = analyze(volume, self.spacing, self.registry, **self.policy)
        if not maps: raise RuntimeError('No compatible successful evaluated model')
        names = sorted(maps)
        receipt.update(research_only=True, clinical_use=False, review_required=True,
                       mask_labels=names, coordinate_order='ZYX')
        output = io.BytesIO()
        np.savez_compressed(output, masks=np.stack([maps[k] for k in names]),
                            receipt=np.array(json.dumps(receipt)))
        return output.getvalue()


def load_npy(data, max_elements):
    stream = io.BytesIO(data)
    version = np.lib.format.read_magic(stream)
    if version == (1,0): shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version == (2,0): shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
    else: raise ValueError('Unsupported NPY version')
    import math
    if dtype.kind not in 'fiu' or not shape or not 0 < math.prod(shape) <= max_elements:
        raise ValueError('Invalid array shape or dtype')
    if math.prod(shape)*dtype.itemsize != len(data)-stream.tell():
        raise ValueError('Invalid array payload length')
    stream.seek(0)
    x = np.load(stream, allow_pickle=False)
    if not np.isfinite(x).all(): raise ValueError('Nonfinite input')
    return x
