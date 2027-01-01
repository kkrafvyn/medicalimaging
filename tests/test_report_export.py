import unittest, importlib.util, io
from imaging_core.report_export import pdf,fhir,dicom_sr,NOTICE
from imaging_core.report_versions import digest
class ExportTests(unittest.TestCase):
    def snapshot(self):
        b=dict(id='abc',study_id='study',created_at='2027-01-01T00:00:00+00:00',clinical_enabled=False,text='<test>',report=dict(clinical_enabled=False,findings=[],impression='No inference of normality.'))
        return dict(b,sha256=digest(b))
    def test_fhir(self):
        s=self.snapshot(); r=fhir(s); self.assertEqual(r['status'],'preliminary'); self.assertIn(NOTICE,r['conclusion']); s['text']='tampered'; self.assertRaises(ValueError,fhir,s)
    @unittest.skipUnless(importlib.util.find_spec('reportlab'),'reportlab unavailable')
    def test_pdf(self): self.assertTrue(pdf(self.snapshot()).startswith(b'%PDF'))
    @unittest.skipUnless(importlib.util.find_spec('pydicom'),'pydicom unavailable')
    def test_sr(self):
        import pydicom
        ds=pydicom.dcmread(io.BytesIO(dicom_sr(self.snapshot()))); self.assertEqual(ds.VerificationFlag,'UNVERIFIED'); self.assertIn(NOTICE,ds.ContentSequence[0].TextValue)
