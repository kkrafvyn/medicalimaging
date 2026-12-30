# Local highlighting and expanded lesion training

The deployed texture baseline now produces 128px polyp candidate masks. Its same-grid test mean Dice is 0.54785 versus 0.52410 for the previous model, across the existing 159 Kvasir test images. This is a modest descriptive improvement, not evidence of clinical utility or statistical significance. Checkpoint and threshold selection used validation data. The benchmark test set has been used previously; it is not an external evaluation.

The CPU U-Net queue trains separate tasks. A trained task remains disabled if evaluation fails. `/v1/capabilities` and the model library report actual serving eligibility.

| Task | Label target | Compatible input | First source cohort |
| --- | --- | --- | --- |
| Brain | Whole-tumour/FLAIR abnormality | Axial skull-stripped FLAIR MRI | 80 MSD BrainTumour cases |
| Chest | Lung tumour | Axial lung-window CT, -1000 to 400 HU | Up to 64 labelled MSD Lung cases |
| Abdomen | Hepatic tumour, label 2 only | Axial soft-tissue CT, -150 to 250 HU | 80 MSD HepaticVessel cases |
| Colorectal | Polyp | RGB colonoscopy | Existing 1,000 paired Kvasir-SEG images |

This does not add brain CT, arbitrary MRI sequences, chest X-ray finding detection, or every abdominal abnormality. Anatomy masks are not labelled as faulty areas. Sequence and CT display-window compatibility cannot be established reliably from an arbitrary PNG/JPEG; users must confirm input preparation.

MSD cases are chosen by a deterministic hash of source identifiers before image/label inspection, then divided 70/15/15. Each source case stays in one partition. Up to 16 positive and 12 non-lesion axial slices per case are used; evaluation describes sampled slices, not full volumes. Non-lesion slices belong to affected cases and do not establish healthy-patient specificity. NIfTI affines are canonicalized and image/mask geometry is checked. Brain channel metadata must identify FLAIR. Abdominal vessel labels are excluded from the lesion target.

Each GroupNorm U-Net uses 128px inputs. Validation overlap with a negative-slice false-positive penalty selects the checkpoint; validation masks and serving cleanup select the final threshold. Positive-slice Dice, case-aggregated sampled-slice Dice, and non-lesion-slice false positives are reported separately. Empty masks do not inflate positive Dice. The frozen automatic router is also evaluated with each new regional mask model. Unsupported inputs can still be misclassified.

Training uses four CPU threads, one model at a time. Epoch checkpoints include optimizer, scheduler, random state and the best model, and resume with unchanged code/configuration. ONNX export is numerically checked against PyTorch. Render loads checksum-verified compact weights with bounded inference concurrency; PyTorch is only needed on the PC.

```powershell
py -3.12 -m venv ./local-training-env
./local-training-env/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
./local-training-env/Scripts/python -m pip install -r requirements-training-local.txt fastapi==0.115.12 httpx==0.28.1
python scripts/local_lesion_queue.py --python ./local-training-env/Scripts/python.exe --data-root ./local-data --runs-root ./local-runs/lesion-v2 --publish
```

The queue requires the existing Kvasir archive and `vision-prepared-v1.npz` from the original run. It acquires new MSD cohorts from official account-free public S3 mirrors with checked, resumable byte ranges. Source ETags, member hashes, task metadata and case splits are retained locally. A bounded cohort is not the complete source dataset. Raw images stay outside Git.

With `--publish`, the queue creates prereleases and commits only compact model artifacts and receipts to `origin/main`, after tests. Existing GitHub integrations deploy the UI/backend. Publication stops if the staging area has unrelated changes. Logs and `queue-status.json` remain in the run directory. Failed tasks are explicit; clinical use remains disabled regardless of scores.

MSD: [official AWS registry](https://registry.opendata.aws/msd/), CC BY-SA 4.0. Cite Antonelli et al., Nature Communications 13:4128 (2022), and Simpson et al., arXiv:1902.09063 (2019). Kvasir-SEG: [source and terms](https://datasets.simula.no/kvasir-seg/), research/education only; commercial use requires written permission. Cite Jha et al. (2020). Existing MedNIST attribution/licensing is retained. Code licensing does not replace data/model restrictions.
