import unittest
from scripts.phase8_controls import evaluate

def row(patient='p1',study='s1',outcome='negative'):
    return dict(task='brain',patient_id=patient,study_id=study,outcome=outcome,target_absent_reviewed=True,compatible_input=True)

class ControlsTests(unittest.TestCase):
    def test_patient_aggregation(self):
        r=evaluate(dict(development_patient_ids=['train'],controls=[row(),row(study='s2',outcome='positive'),row('p2','s3','abstained')]))['tasks']['brain']
        self.assertEqual(r['patients'],2)
        self.assertEqual(r['false_positive_patients'],1)
        self.assertEqual(r['abstained_patients'],1)
        self.assertEqual(r['false_positive_rate_resolved'],1)
    def test_overlap(self):
        with self.assertRaises(ValueError): evaluate(dict(development_patient_ids=['p1'],controls=[row()]))
    def test_duplicate(self):
        with self.assertRaises(ValueError): evaluate(dict(development_patient_ids=['train'],controls=[row(),row()]))
    def test_missing_cohort(self):
        r=evaluate(dict(development_patient_ids=['train'],controls=[]))['tasks']['brain']
        self.assertIsNone(r['false_positive_rate_all'])
        self.assertIsNone(r['conservative_failure_upper_95'])
    def test_unreviewed(self):
        with self.assertRaises(ValueError): evaluate(dict(development_patient_ids=['train'],controls=[dict(row(),target_absent_reviewed=False)]))
