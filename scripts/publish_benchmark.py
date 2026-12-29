"""Publish a completed local benchmark as a disabled model receipt and GitHub release.

No data images are uploaded. Publishing does not enable inference. Commit and push
the resulting api/data/model-status.json separately so normal CI can deploy it.
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def publish(run):
    card_path = run / 'model-card.json'
    card = json.loads(card_path.read_text(encoding='utf-8'))
    weights = run / 'weights.npz'
    if hashlib.sha256(weights.read_bytes()).hexdigest() != card['checkpoint_sha256']:
        raise ValueError('Checkpoint checksum mismatch')
    if any(card.get(k) is not False for k in ('research_enabled', 'clinical_enabled', 'evaluation_reviewed')):
        raise ValueError('This publisher only accepts disabled, unreviewed benchmark receipts')
    if card.get('dataset_id') != 'pneumoniamnist' or card.get('license') != 'CC BY 4.0':
        raise ValueError('Dataset/license not supported by this benchmark publisher')
    if card.get('evaluation', {}).get('split') != 'held-out benchmark test':
        raise ValueError('Held-out evaluation required')
    tag = 'research-' + card['model_id'] + '-' + card['version']
    notes = run / 'release-notes.md'
    m = card['evaluation']['metrics']
    notes.write_text(f'''Experimental research benchmark trained locally on CPU.

Dataset: PneumoniaMNIST, MedMNIST v2, CC BY 4.0.
Source: {card['source_reference']}
Attribution: Yang et al., MedMNIST v2, Scientific Data 10, 41 (2023), doi:10.1038/s41597-022-01721-8. Original chest X-ray dataset: Kermany et al., Cell 172 (2018).

Held-out benchmark test: {m['samples']} images. Accuracy: {m['accuracy']:.4f}; balanced accuracy: {m['balanced_accuracy']:.4f}; sensitivity: {m['sensitivity']:.4f}; specificity: {m['specificity']:.4f}.

Checkpoint SHA-256: {card['checkpoint_sha256']}

This 28x28 pediatric chest X-ray baseline is NOT a whole-body model, anatomy detector, lesion segmenter, or clinically validated diagnostic model. Patient-level independence is unverified. Exact cross-split pixel duplicates were quarantined. False positives remain substantial. Inference stays disabled pending independent review. Downloaded arrays use no pickle.
''', encoding='utf-8')
    assets = [weights, card_path, notes, run/'history.json', run/'audit.json', run/'quarantine.json', run/'config.json']
    subprocess.run(['gh', 'release', 'create', tag, '--repo', 'kkrafvyn/medicalimaging', '--target', 'main',
                    '--prerelease', '--title', 'Local CPU research baseline: PneumoniaMNIST',
                    '--notes-file', str(notes), *map(str, assets)], check=True)
    card['release_url'] = 'https://github.com/kkrafvyn/medicalimaging/releases/tag/' + tag
    destination = Path(__file__).resolve().parents[1] / 'api/data/model-status.json'
    current = json.loads(destination.read_text(encoding='utf-8'))
    current['models'] = [m for m in current.get('models', []) if m['model_id'] != card['model_id']] + [card]
    current['training_available'] = False
    destination.write_text(json.dumps(current, indent=2, allow_nan=False), encoding='utf-8')
    print('Published research release. Commit and push the updated model receipt to deploy it.')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    publish(parser.parse_args().run)
