"""Check data, CUDA and a single untrained forward pass. Never trains the model."""
import argparse
from pathlib import Path
import torch
from voicesplit.data import DATA, load_catalog, Mixtures
from voicesplit.model import WaveSeparator

@torch.inference_mode()
def check(a):
    torch.set_num_threads(3)
    catalog=load_catalog(a.data,a.profile)
    print(f'PyTorch {torch.__version__}. CUDA available: {torch.cuda.is_available()}')
    if a.device=='cuda':
        if not torch.cuda.is_available():
            raise SystemExit('This interpreter cannot see CUDA. Check GPU access and the PyTorch build.')
        print(torch.cuda.get_device_name(0))
    for split, (path, speakers) in catalog.items():
        ds=Mixtures(catalog,split,1,a.seconds)
        print(f'{split:5s} {path.name:22s} {len(ds.ids):3d} eligible speakers '
              f'{sum(map(len,ds.clips.values())):5d} eligible / {sum(map(len,speakers.values())):5d} total clips')
    ds=Mixtures(catalog,'train',1,a.seconds)
    target=ds[0]['refs'][None].to(a.device)
    ds.close()
    model=WaveSeparator(a.filters,a.depth).to(a.device).eval()
    mixture=target.sum(1)
    pred,masks=model(mixture,return_masks=True)
    assert pred.shape==target.shape and torch.isfinite(pred).all()
    assert torch.allclose(masks.sum(1), torch.ones_like(masks[:,0]), atol=1e-6)
    assert torch.allclose(pred.sum(1),mixture,atol=1e-6)
    print(f'OK. {model.parameter_count:,} parameters. {tuple(mixture.shape)} -> {tuple(pred.shape)}.')
    print('No weights were trained or saved.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=DATA)
    p.add_argument('--profile',choices=['pilot','full'],default='pilot')
    p.add_argument('--seconds',type=int,choices=[2,5],default=5)
    p.add_argument('--device',choices=['cuda','cpu'],default='cpu')
    p.add_argument('--filters',type=int,default=128)
    p.add_argument('--depth',type=int,default=1)
    check(p.parse_args())
