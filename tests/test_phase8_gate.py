import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from scripts.phase8_gate import audit, TASKS

class GateTests(unittest.TestCase):
    def test_missing_runs_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(audit(Path(tmp))['artifact_router_checks_passed'])
    def test_valid_receipts_and_missing_negative_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for task in TASKS:
                folder = root / task
                folder.mkdir()
                (folder / 'model.onnx').write_bytes(b'fixture only')
                m = dict(positive_correct_route_coverage=.9, positive_mean_dice=.6, negative_slice_false_positive_rate=.2, positive_slices=5, negative_slices=5)
                record = dict(file='model.onnx', sha256=hashlib.sha256(b'fixture only').hexdigest(), threshold=.5, router_evaluation_passed=True, router_evaluation={'val':m,'test':m})
                (folder/'evaluation.json').write_text(json.dumps(record))
            self.assertTrue(audit(root)['artifact_router_checks_passed'])
            self.assertFalse(audit(root)['publication_authorized'])
            path = root/'brain/evaluation.json'
            record = json.loads(path.read_text())
            record['router_evaluation']['test']['negative_slice_false_positive_rate'] = None
            path.write_text(json.dumps(record))
            self.assertFalse(audit(root)['artifact_router_checks_passed'])
            (root/'polyp/model.onnx').write_bytes(b'changed')
            self.assertFalse(audit(root)['tasks']['polyp']['artifact_router_checks_passed'])
