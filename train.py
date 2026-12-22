"""Train one model or a controlled width/depth sweep. Default device is CUDA."""
import argparse
from pathlib import Path
import json
import os
import time
import torch
from torch.utils.data import DataLoader
from voicesplit.data import DATA, ROOT, Mixtures, catalog_signature, load_catalog
from voicesplit.model import WaveSeparator
from voicesplit.metrics import pit_loss, improvement


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile', choices=['pilot','full'], required=True,
                   help='pilot uses disjoint readers from dev-clean; full uses official splits')
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--out', type=Path, default=ROOT/'runs')
    p.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    p.add_argument('--filters', type=int, default=128)
    p.add_argument('--depth', type=int, default=1)
    p.add_argument('--sweep', choices=['filters','depth'])
    p.add_argument('--seconds', type=int, choices=[2,5], default=5)
    p.add_argument('--max-gap', type=float, default=5, help='Uniform relative level in +/- this many dB')
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--workers', type=int, default=0, help='Start at zero on Windows')
    p.add_argument('--every', type=int, default=150, help='Validate and checkpoint every N updates')
    p.add_argument('--valid-cases', type=int, default=32, help='Same pairs at each validation gap')
    p.add_argument('--lr', type=float, default=0.002)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--plan', action='store_true', help='Print the plan without training or writing anything')
    a = p.parse_args()
    if min(a.depth,a.filters,a.steps,a.batch,a.every,a.valid_cases,a.lr)<=0 or a.workers<0 or not 0<=a.max_gap<=30:
        p.error('Invalid training settings')
    return a


def plan(a):
    if not a.sweep:
        return [{'depth':a.depth, 'filters':a.filters}]
    configs = json.loads((ROOT/'configs'/(a.sweep+'.json')).read_text(encoding='utf8'))
    if a.sweep == 'depth':
        for config in configs:
            config['filters'] = a.filters
    return configs


def run_path(a,net):
    return a.out / a.profile / (a.sweep or 'single') / (
        f"f{net['filters']}_d{net['depth']}_{a.seconds}s_gap{a.max_gap:g}_seed{a.seed}")


def loader(ds, a):
    # Isolate DataLoader seeding from model initialization and checkpoint state.
    g=torch.Generator().manual_seed(a.seed)
    return DataLoader(ds,batch_size=a.batch,shuffle=False,num_workers=a.workers,
                      pin_memory=a.device=='cuda',generator=g)


@torch.inference_mode()
def validate(model, batches, device):
    model.eval()
    rows=[]
    for ref in batches:
        ref=ref.to(device)
        rows.append(improvement(model(ref.sum(1)),ref).cpu())
    return torch.cat(rows).mean().item()


def save(payload, path):
    tmp=path.with_suffix('.part')
    torch.save(payload,tmp)
    os.replace(tmp,path)


def train(a, cfg, catalog):
    torch.manual_seed(a.seed)
    model=WaveSeparator(**cfg).to(a.device)
    optim=torch.optim.AdamW(model.parameters(),lr=a.lr)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=a.steps,eta_min=a.lr/10)
    settings={k:v for k,v in vars(a).items() if k not in
              ['data','out','device','workers','resume','plan','filters','depth','sweep']}
    settings.update(cfg)
    settings['catalog']=catalog_signature(catalog)
    out=run_path(a,cfg)
    state_path=out/'last.pt'
    if out.exists() and any(out.iterdir()) and not (a.resume and state_path.is_file()):
        raise FileExistsError(f'{out} already contains files. Use --resume or another --out directory.')
    history=[]
    first=0
    best=-float('inf')
    if a.resume and state_path.exists():
        state=torch.load(state_path,map_location='cpu',weights_only=True)
        if state['settings']!=settings:
            raise ValueError('Training arguments or data changed. Start a fresh run with another --out.')
        model.load_state_dict(state['model'])
        optim.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        first,best,history=state['step'],state['best'],state['history']
        if first==a.steps:
            print('Already complete',out)
            return
    out.mkdir(parents=True,exist_ok=True)
    (out/'settings.json').write_text(json.dumps(settings,indent=2),encoding='utf8')
    # Cache a small fixed validation set in CPU memory. Hold test audio out of training.
    batches=[]
    for gap in [0,3,6,9]:
        valid=Mixtures(catalog,'valid',a.valid_cases,a.seconds,a.seed,gap)
        batches.extend(d['refs'] for d in loader(valid,a))
        valid.close()
    ds=Mixtures(catalog,'train',(a.steps-first)*a.batch,a.seconds,a.seed,a.max_gap,
                offset=first*a.batch)
    if a.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    tick=time.perf_counter()
    print(f'{out} | {model.parameter_count:,} parameters | {a.device}',flush=True)
    accumulated=torch.zeros((),device=a.device)
    count=0
    for step,item in enumerate(loader(ds,a),first+1):
        model.train()
        target=item['refs'].to(a.device,non_blocking=True)
        mixture=target.sum(1)
        optim.zero_grad(set_to_none=True)
        loss=pit_loss(model(mixture),target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.0,error_if_nonfinite=True)
        optim.step()
        scheduler.step()
        accumulated+=loss.detach()
        count+=1
        if step % a.every and step!=a.steps:
            continue
        val=validate(model,batches,a.device)
        if not (-float('inf')<val<float('inf')):
            raise ValueError('Non-finite validation score')
        row={'step':step,'loss':accumulated.item()/count,'validation_si_sdri_db':val,
             'elapsed_this_session_s':round(time.perf_counter()-tick,2)}
        row['parameters'] = model.parameter_count
        row['peak_cuda_mib'] = (round(torch.cuda.max_memory_allocated() / 2**20, 1)
                                if a.device == 'cuda' else None)
        history.append(row)
        payload={'model':model.state_dict(),'config':cfg,'settings':settings,'step':step,
                 'validation_si_sdri_db':val}
        if val>best:
            best=val
            save(payload,out/'best.pt')
        save(dict(payload,optimizer=optim.state_dict(),scheduler=scheduler.state_dict(),
                  best=best,history=history),state_path)
        (out/'history.json').write_text(json.dumps(history,indent=2),encoding='utf8')
        print(json.dumps(row),flush=True)
        accumulated.zero_()
        count=0
    ds.close()


def main():
    a=options()
    torch.set_num_threads(3)
    configs=plan(a)
    if a.plan:
        for cfg in configs:
            print(run_path(a,cfg),f"{WaveSeparator(**cfg).parameter_count:,} parameters")
        return
    if a.device=='cuda' and not torch.cuda.is_available():
        raise SystemExit('No CUDA GPU detected. Install GPU-enabled PyTorch on your GPU host or choose --device cpu.')
    catalog=load_catalog(a.data,a.profile)
    for cfg in configs:
        train(a,cfg,catalog)


if __name__=='__main__':
    main()
