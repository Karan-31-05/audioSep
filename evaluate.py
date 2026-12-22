"""Compare matching validation or test clips for any trained best.pt."""
import argparse, csv, json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from voicesplit.data import DATA, load_catalog, catalog_signature, Mixtures
from voicesplit.inference import load_run
from voicesplit.metrics import improvement


@torch.inference_mode()
def evaluate(checkpoint, data, split, count, device, output):
    if count<=0:
        raise ValueError('Count must be positive')
    model, cfg=load_run(checkpoint,device)
    catalog=load_catalog(data,cfg['profile'])
    if cfg['catalog']!=catalog_signature(catalog):
        raise ValueError('Dataset differs from the training run')
    rows, report=[], []
    for gap in (0,3,6,9):
        ds=Mixtures(catalog,split,count,cfg['seconds'],cfg['seed'],gap)
        per_pair=[]
        for b in DataLoader(ds,batch_size=cfg['batch'],shuffle=False):
            ref=b['refs'].to(device)
            db=improvement(model(ref.sum(1)),ref).cpu()
            for i,(a,c) in enumerate(db.tolist()):
                row={k:b[k][i] for k in ('clip_a','clip_b')}
                row.update({k:int(b[k][i]) for k in ('case','start_a','start_b')})
                level=float(b['db'][i])
                quiet=None if level==0 else (a if level<0 else c)
                row.update(gap_db=gap,a_relative_to_b_db=level,a_si_sdri=a,b_si_sdri=c,
                           quiet_si_sdri=quiet,mean_si_sdri=(a+c)/2)
                per_pair.append(row)
        ds.close()
        rows.extend(per_pair)
        summary={'gap_db':gap,'pairs':count,
                 'mean_si_sdri_db':sum(r['mean_si_sdri'] for r in per_pair)/count,
                 'quiet_si_sdri_db':None if gap==0 else sum(r['quiet_si_sdri'] for r in per_pair)/count,
                 'positive_pairs':sum(r['mean_si_sdri']>0 for r in per_pair)}
        print(json.dumps(summary))
        report.append(summary)
    output.mkdir(parents=True,exist_ok=False)
    with (output/'scores.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result={'split':split,'settings':cfg,'parameters':model.parameter_count,'scores':report}
    (output/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('--data',type=Path,default=DATA)
    p.add_argument('--split',choices=['valid','test'],default='valid')
    p.add_argument('--count',type=int,default=200)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(3)
    evaluate(args.checkpoint,args.data,args.split,args.count,args.device,args.out)
