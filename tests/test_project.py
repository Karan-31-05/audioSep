"""Quick regression checks with no optimizer steps or saved model weights."""
import json
import io
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import numpy as np
import torch
import soundfile as sf

from evaluate import evaluate
from separate import separate
from voicesplit.data import catalog_signature

from voicesplit.data import DATA,ROOT,Mixtures,load_catalog,mix
from voicesplit.model import WaveSeparator
from voicesplit.metrics import pit_loss,improvement,matched_scores


class TestProject(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(51)
        torch.set_num_threads(2)
        cls.catalog=load_catalog(DATA,'pilot')

    def test_speaker_isolation(self):
        readers=set()
        for phase in ('train','valid','test'):
            ids=set(self.catalog[phase][1])
            self.assertFalse(readers.intersection(ids))
            readers.update(ids)
        self.assertEqual(len(readers),40)

    def test_reproducible_samples(self):
        a=Mixtures(self.catalog,'train',8,seconds=2)
        b=Mixtures(self.catalog,'train',2,seconds=2,offset=6)
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        self.assertTrue(torch.equal(a[7]['refs'],b[1]['refs']))
        self.assertNotEqual(a[7]['clip_a'].split('-')[0],a[7]['clip_b'].split('-')[0])

    def test_matched_conditions(self):
        a=Mixtures(self.catalog,'valid',2,gap=3)
        b=Mixtures(self.catalog,'valid',2,gap=9)
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        for n in range(2):
            x,y=a[n],b[n]
            for k in ('clip_a','clip_b','start_a','start_b'):
                self.assertEqual(x[k],y[k])
            for pair in (x,y):
                level=pair['refs'].square().mean(1).sqrt()
                self.assertAlmostEqual(float(20*torch.log10(level[0]/level[1])),pair['db'],places=4)
                self.assertLessEqual(float(pair['refs'].sum(0).abs().max()),0.951)
        with self.assertRaises(ValueError):
            mix(np.zeros(50),np.ones(50),0)

    def test_models(self):
        configs=[]
        for name in ['filters','depth']:
            configs.extend(json.loads((ROOT/'configs'/(name+'.json')).read_text(encoding='utf8')))
        x=torch.randn(2,2053)
        with torch.inference_mode():
            for cfg in configs:
                m=WaveSeparator(**cfg)
                n,d=cfg['filters'],cfg['depth']
                self.assertEqual(m.parameter_count,43824+564*n+3*n*n*(d-1))
                out,masks=m(x,return_masks=True)
                self.assertEqual(out.shape,(2,2,2053))
                self.assertEqual(masks.size(2),n)
                torch.testing.assert_close(out.sum(1),x,atol=1e-6,rtol=1e-6)
                torch.testing.assert_close(masks.sum(1),torch.ones_like(masks[:,0]))

    def test_loss_and_gradients(self):
        ref=torch.randn(2,2,1152)
        x=ref.sum(1)
        m=WaveSeparator(filters=64,depth=2)
        pred=m(x)
        loss=pit_loss(pred,ref)
        torch.testing.assert_close(loss,pit_loss(pred.flip(1),ref))
        loss.backward()  # gradient check only. No optimizer is created.
        for p in m.parameters():
            self.assertTrue(p.grad is not None and torch.isfinite(p.grad).all())

    def test_scores(self):
        ref=torch.randn(3,2,2048)
        raw=ref.sum(1,keepdim=True).expand_as(ref)
        torch.testing.assert_close(improvement(raw,ref),torch.zeros(3,2))
        self.assertTrue((matched_scores(ref.flip(1),ref)>70).all())

    def test_evaluate_and_separate(self):
        # Supply an untrained model in memory. No checkpoint files or optimizer updates.
        cfg = {'filters': 64, 'depth': 1}
        state = {
            'config': cfg,
            'model': WaveSeparator(**cfg).state_dict(),
            'settings': {
                'profile': 'pilot', 'seconds': 2, 'seed': 100, 'batch': 2,
                'catalog': catalog_signature(self.catalog),
            },
        }
        with TemporaryDirectory() as directory, patch('torch.load', return_value=state):
            root = Path(directory)
            with redirect_stdout(io.StringIO()):
                evaluate(root/'model.pt', DATA, 'valid', 2, 'cpu', root/'reports')
            report = json.loads((root/'reports'/'summary.json').read_text(encoding='utf8'))
            self.assertEqual([s['gap_db'] for s in report['scores']], [0,3,6,9])
            self.assertTrue(all(s['pairs'] == 2 for s in report['scores']))
            ds = Mixtures(self.catalog, 'valid', 1, seconds=2)
            self.addCleanup(ds.close)
            mixture = ds[0]['refs'].sum(0).numpy() * 0.1
            sf.write(root/'mix.wav', mixture, 16000, subtype='FLOAT')
            separate(root/'model.pt', root/'mix.wav', root/'out', 'cpu')
            first, rate = sf.read(root/'out'/'voice_1.wav')
            second, _ = sf.read(root/'out'/'voice_2.wav')
            self.assertEqual(rate, 16000)
            np.testing.assert_allclose(first + second, mixture, atol=7e-5)

if __name__=='__main__':
    unittest.main()
