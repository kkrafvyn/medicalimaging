import unittest
from fastapi import HTTPException
from imaging_core.research_service import health,report,view,workstation,ReportRequest,SliceRequest
class ServiceTests(unittest.TestCase):
    def test_health(self): self.assertFalse(health()['clinical_enabled'])
    def test_report(self): self.assertTrue(report(ReportRequest(study_id='demo',findings=[]))['review_required'])
    def test_slice(self): self.assertTrue(view(SliceRequest(volume=[[[0,1],[2,3]]])).body.startswith(b'\x89PNG'))
    def test_invalid(self):
        with self.assertRaises(HTTPException): view(SliceRequest(volume=[[[0]]],index=3))
    def test_ui(self): self.assertIn('Synthetic demo only',workstation())
