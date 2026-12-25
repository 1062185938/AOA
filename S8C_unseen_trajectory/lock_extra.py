"""Secondary historical measured-control arm; sealed before any held-out label reads."""
from setup import *
previous=records(out/'checkpoints.csv')
assert not (out/'freeze.json').exists()
t=stage('S7B3')/'run01'
control=min([r for r in records(t/'summary.csv') if r['state']=='measured'],key=lambda r:float(r['MDE_mean']))
assert (control['screen'],control['kind'],control['scale'])==('Adaptive-Floor','Huber','0.4')
for seed in [10,11,12]:
    path=t/f'formal/measured/Adaptive-Floor/Huber_0.4/seed{seed}'
    status=read(path/'train_status.json')
    match=next(r for r in previous if r['method']=='D2' and int(r['seed'])==seed)
    assert match['first_triplets']==status['epoch1_triplets_sha256'] and status['stage']=='formal'
    previous.append(dict(method='S7-B3',seed=seed,preprocess='Local',folder=str(path.relative_to(root)),sha256=sha(path/'model.pth'),first_triplets=status['epoch1_triplets_sha256']))
table('frozen_registry',previous)
write('measured_control',control)
print('Selected before ground truth:',read(out/'lock.json')['s7_primary'],control['MDE_mean'])
print('Frozen weights',len(previous))

