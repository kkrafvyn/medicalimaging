"""Explicit task dispatch; no automatic diagnosis or unsupported scan guessing."""
from dataclasses import dataclass
from .volume import segment_volume
from .lesions import extract_lesions

@dataclass(frozen=True)
class Task:
    modality: str
    preparation: str
    window: tuple | None

TASKS={
    'brain':Task('MRI','axial skull-stripped FLAIR',None),
    'chest':Task('CT','axial lung-window HU',(-1000,400)),
    'abdomen':Task('CT','axial soft-tissue HU',(-150,250)),
}

def analyze_volume(volume, spacing_mm, *, task, modality, preparation, predictor, threshold, batch_size=8, min_volume_ml=0):
    spec=TASKS.get(task)
    if spec is None or (modality,preparation)!=(spec.modality,spec.preparation):
        raise ValueError('Unsupported task or preparation')
    mask=segment_volume(volume,predictor,window=spec.window,threshold=threshold,batch_size=batch_size)
    labels,lesions=extract_lesions(mask,spacing_mm,min_volume_ml=min_volume_ml)
    return labels,dict(task=task,clinical_enabled=False,lesions=lesions,coordinate_order='ZYX',review_required=True)
