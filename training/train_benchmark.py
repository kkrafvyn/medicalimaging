"""Small, CPU-only exploratory benchmark. Never enables inference or bypasses reviewed training.

The existing train_configured/readiness_gate pipeline is unchanged. This separate
benchmark records unverified patient splits and exports an explicitly disabled
receipt. It is not eligible for the reviewed inference router.
"""
import argparse
import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen, Request

import numpy as np
from datasets.deduplicate_npz import clean
from datasets.inspect_npz import inspect


def softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def forward(x, weights):
    hidden = np.maximum(x @ weights['w1'] + weights['b1'], 0)
    return hidden, softmax(hidden @ weights['w2'] + weights['b2'])


def metrics(y, probability, threshold):
    p = probability >= threshold
    positives, negatives = y == 1, y == 0
    tp, tn = int((p & positives).sum()), int((~p & negatives).sum())
    fp, fn = int((p & negatives).sum()), int((~p & positives).sum())
    sensitivity = tp / max(1, tp + fn)
    specificity = tn / max(1, tn + fp)
    return {'accuracy': (tp + tn) / len(y), 'balanced_accuracy': (sensitivity + specificity) / 2,
            'sensitivity': sensitivity, 'specificity': specificity,
            'confusion_matrix': [[tn, fp], [fn, tp]], 'samples': len(y)}


def loss_and_gradients(x, y, weights, class_weights):
    hidden, probability = forward(x, weights)
    sample_weights = class_weights[y]
    loss = float((-np.log(np.maximum(probability[np.arange(len(y)), y], 1e-8)) * sample_weights).mean())
    delta = probability.copy()
    delta[np.arange(len(y)), y] -= 1
    delta *= sample_weights[:, None] / len(y)
    hidden_delta = (delta @ weights['w2'].T) * (hidden > 0)
    gradients = {'w2': hidden.T @ delta, 'b2': delta.sum(axis=0),
                 'w1': x.T @ hidden_delta, 'b1': hidden_delta.sum(axis=0)}
    return loss, gradients


def download(config, root):
    root.mkdir(parents=True, exist_ok=True)
    path = root / (config['dataset_id'] + '.npz')
    if not path.exists():
        temporary = path.with_suffix('.download')
        print('Downloading public research benchmark:', config['url'], flush=True)
        offset = temporary.stat().st_size if temporary.exists() else 0
        headers = {'Range': f'bytes={offset}-'} if offset else {}
        with urlopen(Request(config['url'], headers=headers), timeout=180) as response:
            append = response.status == 206 and offset > 0
            output = temporary.open('ab' if append else 'wb')
            total = offset if append else 0
            print('Download starting at byte', total, flush=True)
            try:
                while chunk := response.read(64 * 1024):
                    total += len(chunk)
                    if total > 100_000_000:
                        raise ValueError('Benchmark exceeds 100 MB download limit')
                    output.write(chunk)
                    output.flush()
            finally:
                output.close()
        temporary.replace(path)
    if hashlib.md5(path.read_bytes()).hexdigest() != config['md5']:
        raise ValueError('Source checksum mismatch')
    return path


def train(config, data_root, output_root):
    if config['dataset_id'] != 'pneumoniamnist' or config['class_ids'] != ['normal', 'pneumonia']:
        raise ValueError('This exploratory binary benchmark only supports PneumoniaMNIST')
    source = download(config, data_root)
    output_root.mkdir(parents=True, exist_ok=False)
    source_audit = inspect(source, 2)
    cleaned = output_root / 'cleaned.npz'
    quarantine = clean(source, cleaned)
    audit = inspect(cleaned, 2)
    if any(s['cross_split_exact_duplicates'] for s in audit['splits'].values()):
        raise ValueError('Cross-split exact duplicates remain')
    with np.load(cleaned, allow_pickle=False) as dataset:
        splits = {}
        for split in ('train', 'val', 'test'):
            images = dataset[split + '_images']
            if images.dtype != np.uint8 or images.shape[1:] != (28, 28):
                raise ValueError('Unexpected input format')
            x = images.reshape(len(images), -1).astype(np.float32) / 255
            y = dataset[split + '_labels'][:, 0].astype(np.int64)
            splits[split] = (x, y)
    # All normalization statistics come exclusively from training images.
    mean = splits['train'][0].mean(axis=0)
    scale = np.maximum(splits['train'][0].std(axis=0), .1)
    splits = {s: ((x - mean) / scale, y) for s, (x, y) in splits.items()}
    x, y = splits['train']
    rng = np.random.default_rng(config['seed'])
    hidden = config['hidden_units']
    weights = {'w1': (rng.standard_normal((784, hidden)) * np.sqrt(2 / 784)).astype(np.float32),
               'b1': np.zeros(hidden, np.float32),
               'w2': (rng.standard_normal((hidden, 2)) * np.sqrt(2 / hidden)).astype(np.float32),
               'b2': np.zeros(2, np.float32)}
    counts = np.bincount(y, minlength=2)
    class_weights = (len(y) / (2 * counts)).astype(np.float32)
    moment = {k: np.zeros_like(v) for k, v in weights.items()}
    velocity = copy.deepcopy(moment)
    history, best, stale, step, best_weights, best_threshold = [], -1, 0, 0, None, .5
    print('CPU training started; cleaned split sizes:', {s: len(a[1]) for s, a in splits.items()}, flush=True)
    for epoch in range(1, config['epochs'] + 1):
        losses = []
        order = rng.permutation(len(y))
        for start in range(0, len(y), config['batch_size']):
            indices = order[start:start + config['batch_size']]
            loss, gradients = loss_and_gradients(x[indices], y[indices], weights, class_weights)
            losses.append(loss)
            step += 1
            for key, gradient in gradients.items():
                moment[key] = .9 * moment[key] + .1 * gradient
                velocity[key] = .999 * velocity[key] + .001 * gradient ** 2
                weights[key] -= config['learning_rate'] * (moment[key] / (1 - .9 ** step)) / (np.sqrt(velocity[key] / (1 - .999 ** step)) + 1e-8)
        xv, yv = splits['val']
        probability = forward(xv, weights)[1][:, 1]
        candidates = [(float(t), metrics(yv, probability, t)) for t in np.linspace(.1, .9, 33)]
        threshold, validation = max(candidates, key=lambda pair: pair[1]['balanced_accuracy'])
        row = {'epoch': epoch, 'training_loss': float(np.mean(losses)), 'validation': validation,
               'validation_selected_threshold': threshold}
        history.append(row)
        print(json.dumps(row), flush=True)
        if validation['balanced_accuracy'] > best:
            best, stale = validation['balanced_accuracy'], 0
            best_weights, best_threshold, best_epoch = copy.deepcopy(weights), threshold, epoch
        else:
            stale += 1
            if stale >= config['patience']:
                break
    # Test is accessed only after checkpoint and threshold selection are complete.
    xt, yt = splits['test']
    evaluation = metrics(yt, forward(xt, best_weights)[1][:, 1], best_threshold)
    np.savez_compressed(output_root / 'weights.npz', **best_weights, mean=mean, scale=scale,
                        class_ids=np.array(config['class_ids']), threshold=np.array(best_threshold))
    checksum = hashlib.sha256((output_root / 'weights.npz').read_bytes()).hexdigest()
    version = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    receipt = {'model_id': 'pneumoniamnist-mlp-28', 'name': 'Chest X-ray research baseline',
               'version': version, 'architecture': 'numpy_mlp_784_64_2', 'device': 'CPU',
               'region': 'chest', 'modality': config['modality'], 'task': 'single_label',
               'class_ids': config['class_ids'], 'dataset_id': config['dataset_id'],
               'description': 'A locally trained, low-resolution pediatric chest X-ray benchmark. Whole-image classification only; no lesion localization.',
               'checkpoint_sha256': checksum, 'checkpoint': 'weights.npz',
               'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
               'source_reference': config['source_reference'], 'license': config['license'],
               'evaluation': {'split': 'held-out benchmark test', 'metrics': evaluation,
                              'selection': 'checkpoint and threshold selected on validation balanced accuracy',
                              'best_epoch': best_epoch, 'threshold': best_threshold},
               'patient_split_verified': False, 'evaluation_reviewed': False,
               'research_enabled': False, 'clinical_enabled': False,
               'limitations': ['28 × 28 pediatric benchmark only; not validated on arbitrary uploads.',
                               'Patient-level split independence is unverified; exact pixel duplicates were quarantined.',
                               'No body-region detection, lesion localization, calibration, or clinical validation.',
                               'Model output is disabled pending independent review.']}
    for filename, value in [('model-card.json', receipt), ('history.json', history),
                            ('source-audit.json', source_audit), ('audit.json', audit),
                            ('quarantine.json', quarantine), ('config.json', config)]:
        (output_root / filename).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    print('TRAINING COMPLETE', json.dumps(evaluation), flush=True)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/research-baseline.json')
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    train(json.loads(Path(args.config).read_text()), args.data_root, args.output)
