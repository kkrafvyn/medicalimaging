import io
import tarfile
import tempfile
import unittest
from pathlib import Path

from datasets.msd_lesions import RemoteTar


class TarIndexTests(unittest.TestCase):
    def test_parallel_ranges_preserve_members_crossing_boundaries(self):
        buffer=io.BytesIO();expected={}
        with tarfile.open(fileobj=buffer,mode='w',format=tarfile.USTAR_FORMAT) as archive:
            for index in range(37):
                name=f'TaskSynthetic/imagesTr/case_{index:03}.nii.gz'
                payload=(bytes([index+1])*((index*7919)%180000+1000))
                info=tarfile.TarInfo(name);info.size=len(payload);archive.addfile(info,io.BytesIO(payload));expected[name]=payload
        raw=buffer.getvalue()
        with tempfile.TemporaryDirectory() as folder:
            remote=RemoteTar.__new__(RemoteTar);remote.root=Path(folder);remote.name='TaskSynthetic'
            remote.url='https://example.invalid/test.tar';remote.etag='test';remote.size=len(raw)
            remote.read_range=lambda start,length:raw[start:start+length]
            actual=remote.parallel_index(workers=4)
            self.assertEqual(set(actual),set(expected))
            for name,entry in actual.items():self.assertEqual(raw[entry['offset']:entry['offset']+entry['size']],expected[name])
            # A finished index is reused without fetching bytes again.
            remote.read_range=lambda *args: (_ for _ in ()).throw(AssertionError('unexpected network'))
            self.assertEqual(remote.parallel_index(workers=4),actual)


if __name__=='__main__':unittest.main()
