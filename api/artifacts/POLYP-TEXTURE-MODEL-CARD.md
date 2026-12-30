# Local CPU polyp texture model improvement

Research only. Clinical use and independent clinical validation remain disabled. Kvasir-SEG polyp-positive images only; normal-image specificity is unmeasured. Perceptual-hash grouped image splits are unchanged from the first run; patient independence is unverified. These same benchmark test images were evaluated previously; this is not a new external cohort.

The 128x128 NumPy MLP adds image-relative colour and multiscale texture features. Checkpoint and mask threshold were selected on validation images. The old model was evaluated against the same 128px test annotations and cleanup rules for the reported direct comparison. The numerical gain does not establish clinical performance or statistical significance.

Data: Kvasir-SEG, https://datasets.simula.no/kvasir-seg/. Research and education only; commercial use requires written permission. Cite Jha et al., Kvasir-SEG: A Segmented Polyp Dataset (2020). Anatomy recognition is unchanged; its MedNIST sources retain CC BY-SA 4.0 attribution to Bradley J. Erickson/Mayo Clinic and upstream TCIA/RSNA/NIH. See the original recognition model card and release for its scope.

```json
{
  "metrics": {
    "mean_dice": 0.5478539752137095,
    "median_dice": 0.5913916232781904,
    "mean_iou": 0.41640664489922863,
    "samples": 159
  },
  "validation": {
    "mean_dice": 0.5404610230851272,
    "median_dice": 0.576692030521287,
    "mean_iou": 0.40514516542959,
    "samples": 147
  },
  "previous_deployed_same_grid": {
    "mean_dice": 0.5241004084252728,
    "median_dice": 0.5666540069185997,
    "mean_iou": 0.39403790710619724,
    "samples": 159
  },
  "threshold": 0.7000000000000001,
  "epochs": 16,
  "input_size": 128,
  "feature_version": 2,
  "architecture": "NumPy texture MLP 46-192-2",
  "clinical_enabled": false,
  "evaluation_reviewed": false,
  "experimental_enabled": true,
  "sha256": "cc9fb191a2ee097ff0fec02b7142a242d5317d8e7b4082eb16cdf6c0e7ac9272",
  "limitations": [
    "Polyp-positive Kvasir-SEG only; no normal-image specificity evaluation.",
    "Perceptual-group split, patient independence unverified.",
    "Not clinically validated."
  ]
}
```
