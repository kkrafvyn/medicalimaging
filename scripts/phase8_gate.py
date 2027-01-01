"""Offline, fail-closed Phase 8 artifact and router audit; never publishes models."""
import argparse
import hashlib
import json
import math
from pathlib import Path

TASKS = ('brain', 'chest', 'abdomen', 'polyp')

def number(value, low, high):
    return type(value) in (int, float) and math.isfinite(value) and low <= value <= high

def audit(root):
    results = {}
    for task in TASKS:
        issues = []
        folder = root / task
        try:
            record = json.loads((folder / 'evaluation.json').read_text(encoding='utf-8'))
            name = record['file']
            if not isinstance(name, str) or Path(name).name != name:
                raise ValueError('Invalid artifact filename')
            artifact = (folder / name).resolve()
            if artifact.parent != folder.resolve() or not artifact.is_file():
                raise ValueError('Missing or external artifact')
            with artifact.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest != record['sha256']:
                issues.append('Artifact checksum mismatch')
            if not number(record.get('threshold'), 0, 1):
                issues.append('Invalid threshold')
            if task != 'polyp':
                if record.get('router_evaluation_passed') is not True:
                    issues.append('Router gate not passed')
                for split in ('val', 'test'):
                    metrics = record.get('router_evaluation', {}).get(split, {})
                    for key, low, high in [('positive_correct_route_coverage', .8, 1), ('positive_mean_dice', .45, 1), ('negative_slice_false_positive_rate', 0, .35)]:
                        if not number(metrics.get(key), low, high):
                            issues.append(f'{split}: missing or failing {key}')
                    for key in ('positive_slices', 'negative_slices'):
                        if type(metrics.get(key)) is not int or metrics[key] <= 0:
                            issues.append(f'{split}: missing {key}')
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            issues.append(str(exc))
        results[task] = {'artifact_router_checks_passed': not issues, 'issues': issues,
                         'healthy_control_validation': 'not assessed', 'clinical_enabled': False}
    return {'tasks': results, 'artifact_router_checks_passed': all(x['artifact_router_checks_passed'] for x in results.values()), 'clinical_enabled': False, 'publication_authorized': False}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = audit(args.runs_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
    return 0 if result['artifact_router_checks_passed'] else 1

if __name__ == '__main__':
    raise SystemExit(main())
