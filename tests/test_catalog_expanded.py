import unittest,tempfile,csv,json
from pathlib import Path
from imaging_core.catalog_expanded import EXPANDED_CATALOG
from imaging_core.disease import CATALOG,targets
from imaging_core.anatomy import REGIONS,AnatomyLabel
from imaging_core.dataset_prepare import prepare
class CatalogTest(unittest.TestCase):
    def test_coverage(self):
        self.assertEqual(EXPANDED_CATALOG[:len(CATALOG)],CATALOG)
        self.assertEqual({a.region for d in EXPANDED_CATALOG for a in d.inputs},set(REGIONS))
        y,k=targets(AnatomyLabel('chest','XR'),{'pleural_effusion':True},EXPANDED_CATALOG)
        self.assertEqual(y.sum(),1); self.assertEqual(k.sum(),1)
    def test_prepare(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); (p/'a.png').write_bytes(b'a'); (p/'b.png').write_bytes(b'b')
            c=p/'a.csv'; c.write_text('patient_id,path,region,modality,effusion\np,a.png,chest,XR,1\np,b.png,chest,XR,0\n')
            report=prepare(c,p,p/'out.jsonl',source='test',mapping={'effusion':'pleural_effusion'})
            self.assertEqual(report['rows'],2)
            rows=[json.loads(x) for x in (p/'out.jsonl').read_text().splitlines()]; self.assertEqual(rows[0]['split'],rows[1]['split'])
            (p/'b.png').write_bytes(b'a')
            with self.assertRaisesRegex(ValueError,'Duplicate'): prepare(c,p,p/'out.jsonl',source='test',mapping={'effusion':'pleural_effusion'})
