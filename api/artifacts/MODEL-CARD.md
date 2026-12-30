Original baseline card. The latest polyp texture model is documented in POLYP-TEXTURE-MODEL-CARD.md and the active vision manifest.

# Local CPU vision research models

Version: 20261230T014308Z. Clinical use is disabled. Independent evaluation review and patient-level split independence have not been established.

## Image-type recognition

Supported training image types: AbdomenCT, BreastMRI, CXR, ChestCT, Hand, HeadCT, ColorectalEndoscopy. These are narrow image-type classes, not universal anatomical understanding. Head CT is not a brain MRI model; hand X-ray is not a whole-leg model. No disease classification is provided by this model.

Held-out image-group test metrics:
```json
{
  "accuracy": 0.9978813559322034,
  "balanced_accuracy": 0.9981867052481376,
  "per_class_recall": [
    1.0,
    1.0,
    0.9947194719471947,
    1.0,
    0.9932705248990579,
    0.9993169398907104,
    1.0
  ],
  "confusion_matrix": [
    [
      1492,
      0,
      0,
      0,
      0,
      0,
      0
    ],
    [
      0,
      1349,
      0,
      0,
      0,
      0,
      0
    ],
    [
      1,
      0,
      1507,
      0,
      5,
      1,
      1
    ],
    [
      0,
      0,
      0,
      1503,
      0,
      0,
      0
    ],
    [
      3,
      0,
      4,
      0,
      1476,
      3,
      0
    ],
    [
      0,
      0,
      0,
      0,
      1,
      1463,
      0
    ],
    [
      0,
      0,
      0,
      0,
      0,
      0,
      159
    ]
  ],
  "samples": 8968,
  "accepted_coverage": 0.9942016057091883,
  "accepted_accuracy": 0.9993270524899058,
  "accepted_samples": 8916
}
```
Acceptance thresholds use validation data only. A feature-distance guard and low-detail checks can abstain, but unknown-image detection is not guaranteed. Model scores are not calibrated clinical probabilities.

## Candidate polyp masks

This supervised pixel-feature MLP uses real Kvasir-SEG masks, not a classification attention heatmap. It predicts a coarse 64x64 candidate mask for colorectal endoscopy only. All Kvasir-SEG images are polyp-positive; normal-image specificity is unmeasured. No mask is produced for recognized head, chest, hand, abdomen CT, or breast MRI images.

Held-out image-group test metrics:
```json
{
  "file": "localization.npz",
  "sha256": "0e79acd9f89fcee64fc7812ea2d5db6d7c1b4c841fc33846f78e33103ce9537c",
  "metrics": {
    "mean_dice": 0.5265009701372357,
    "median_dice": 0.5657894740923031,
    "mean_iou": 0.39667468218426466,
    "samples": 159
  },
  "validation": {
    "mean_dice": 0.5180102828255431,
    "median_dice": 0.5273860283609755,
    "mean_iou": 0.3876025272925423,
    "samples": 147
  },
  "spatial_prior_baseline": {
    "mean_dice": 0.40159562996936715,
    "median_dice": 0.41496259380799866,
    "mean_iou": 0.2766809753718339,
    "samples": 159
  },
  "threshold": 0.7,
  "epochs": 22,
  "experimental_enabled": true
}
```
Spatial-prior baseline is reported alongside the trained model. Candidate areas are not confirmed abnormal tissue, cannot rule out a lesion, and must not drive diagnosis or treatment. Experimental serving is enabled only for models meeting the recorded benchmark criteria.

## Sources and attribution

MedNIST: made available by Bradley J. Erickson, Mayo Clinic, collected from TCIA, RSNA Bone Age Challenge and NIH Chest X-rays. CC BY-SA 4.0; acknowledge original sources. MONAI's published archive checksum was verified. https://monai.readthedocs.io/projects/monai-deploy-app-sdk/en/2.0.0/notebooks/tutorials/02_mednist_app.html

Kvasir-SEG: Jha et al., "Kvasir-SEG: A Segmented Polyp Dataset", Multimedia Modeling (2020), pp. 451–462. Research and education use only; commercial use requires prior written permission. Source terms and citation: https://datasets.simula.no/kvasir-seg/

The source datasets' respective terms apply to their use and to these research artifacts as applicable. This release does not grant commercial-use rights to Kvasir-derived artifacts. Raw dataset images are not included. Model code is versioned in the application repository separately from dataset rights.

## Reproduction

Run `python -m training.train_local_vision --data-root <local-data> --output <new-run-directory>` on a CPU with NumPy and Pillow. Archive checksums, feature preprocessing, grouped split seed, training histories, validation selection and held-out metrics are preserved in the release. The deployed weights have no pickle payloads; loaders verify SHA-256 and use allow_pickle=False.
