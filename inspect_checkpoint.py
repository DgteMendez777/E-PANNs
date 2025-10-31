from pathlib import Path
import torch
p = Path('outputs/model_history.pt')
print('checkpoint path:', p.resolve())
print('exists:', p.exists())
if not p.exists():
    raise SystemExit(1)
ck = torch.load(str(p), map_location='cpu')
print('type:', type(ck))
if isinstance(ck, dict):
    print('keys:', list(ck.keys())[:50])
    # pick likely state dict
    for k in ['state_dict','model_state','model_state_dict','net','params']:
        if k in ck:
            sd = ck[k]
            print('Using key', k, 'as state_dict. sample keys:', list(sd.keys())[:20])
            break
    else:
        # treat ck as state_dict
        sd = ck
        print('Treating whole checkpoint as state_dict; sample keys:', list(sd.keys())[:20])
    # show a few parameter shapes
    for i, name in enumerate(list(sd.keys())[:20]):
        v = sd[name]
        try:
            print(i, name, getattr(v, 'shape', type(v)))
        except Exception as e:
            print(i, name, 'error getting shape:', e)
else:
    print('Checkpoint is not a dict; repr length:', len(repr(ck)))
print('done')
