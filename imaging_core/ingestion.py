"""Bounded local research uploads; restricted geometry, no PHI metadata retention."""
import io
import tempfile
from pathlib import Path
from .geometry_tools import nifti_volume
from .spatial_upgrade import dicom_series

MAX_BYTES=64*1024*1024

def decode_upload(files,kind,with_geometry=False):
    if not files or len(files)>512 or sum(len(b) for _,b in files)>MAX_BYTES:
        raise ValueError('Upload exceeds limits or is empty')
    if kind=='nifti':
        if len(files)!=1: raise ValueError('Select one NIfTI volume')
        name,data=files[0]; suffix='.nii.gz' if name.lower().endswith('.nii.gz') else '.nii'
        if not name.lower().endswith(('.nii','.nii.gz')): raise ValueError('Expected NIfTI file')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/('volume'+suffix); p.write_bytes(data)
            return nifti_volume(p,with_geometry=True) if with_geometry else nifti_volume(p)
    if kind=='dicom':
        import pydicom
        datasets=[pydicom.dcmread(io.BytesIO(b)) for _,b in files]
        if sum(int(d.Rows)*int(d.Columns) for d in datasets)>16000000: raise ValueError('Volume exceeds voxel limit')
        return dicom_series(datasets,with_geometry=with_geometry)
    raise ValueError('Unknown format')
