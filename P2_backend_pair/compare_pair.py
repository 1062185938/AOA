"""Verify the saved packed runs against the live legacy traces and report raw scores."""

import csv
import hashlib
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
import torch

from run_legacy import AUDIT, DATA, HIST, OUT, TERMS, csv_write, digest, init_hash, json_read, json_write

S5B = Path('../S5B_joint_training')
SEEDS = (10,11,12)


def csv_read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def pack_folder(seed):
    return S5B/'run01/formal/P2-none-Q0-h0-v0'/f'seed{seed}'


def hand(x, y):
    x=x.astype(np.float64); y=y.astype(np.float64)
    cov=(x-x.mean(0)).T@(y-y.mean(0))
    s=np.linalg.svd(cov,compute_uv=False)
    ratio=float(s[1]/s[0]) if s[0]>0 else 0.
    det=float(np.linalg.det(cov))
    return ('反' if det<0 else '正') if ratio>1e-8 and det!=0 else '未定',det,ratio


def distance(pred, gt):
    err=np.linalg.norm(pred-gt,axis=1)
    return float(err.mean()),float(np.percentile(err,95))


def replay_schedule(cfg, train, test, time, power):
    sys.path.insert(0,str(S5B.resolve()))
    from packed_training import build_seed
    from utils.loss_helpers import get_pos_neg_edges
    fit=SimpleNamespace(index=train,edges=get_pos_neg_edges(time[train],cfg['tc_s'],np.inf,[0]))
    data=SimpleNamespace(cfg=cfg,obs={'stride5_index':np.arange(len(time))},test=test)
    assert len(fit.edges[0])==13345
    qualified=power>15
    pairs=(qualified[:,:,None]&qualified[:,None,:]&(power[:,:,None]-power[:,None,:]>3)).sum((1,2))
    boxes=qualified.any(1)
    slots=np.arange(300)[None]
    result={};stat_rows=[]
    for seed in SEEDS:
        trace=json_read(OUT/f'legacy_seed{seed}/trace.json')
        status=json_read(pack_folder(seed)/'train_status.json')
        assert (status['seed'],status['epochs_completed'],status['steps'],status['base'],status['direction'])==(seed,100,134,'P2','none')
        assert status['lambda_h']==status['lambda_v']==0 and not status['nonfinite']
        p=build_seed(data,fit,seed,100)
        assert p.steps==134 and p.epochs==100
        assert trace['initial_sha256']==init_hash(p.initial.items())
        assert p.hash==status['epoch1_triplets_sha256']==trace['epoch_triplet_sha256'][0]
        np.testing.assert_array_equal(p.refs,status['b2_reference_indices'])
        for epoch in range(100):
            h=hashlib.sha256()
            for j in range(epoch*134,(epoch+1)*134):
                t=p.index[j,p.mapped[j,:int(p.counts[j,1])]].astype(np.int32)
                h.update(t.tobytes())
            h=h.hexdigest()
            assert h==trace['epoch_triplet_sha256'][epoch],(seed,epoch)
            stat_rows.append(dict(seed=seed,epoch=epoch+1,legacy_sha256=trace['epoch_triplet_sha256'][epoch],reconstructed_packed_sha256=h))
        valid=slots<p.counts[:,0,None]
        count=np.column_stack((p.counts[:,0],(pairs[p.index]*valid).sum(1),(boxes[p.index]*valid).sum(1)))
        logs=csv_read(OUT/f'legacy_seed{seed}/batch_counts.csv')
        np.testing.assert_array_equal(count,[[int(r[k]) for k in ('unique_records','ap_pairs','boxes')] for r in logs])
        first=csv_read(pack_folder(seed)/'gradients.csv')[0]
        gaps={k:float(trace['first_batch_components'][k])-float(first[k]) for k in TERMS}
        np.testing.assert_allclose(list(gaps.values()),0,atol=1e-5)
        grad_gap=trace['first_total_grad_l2']-float(first['grad_total'])
        assert abs(grad_gap)<1e-5
        result[str(seed)]=dict(initial_sha256=trace['initial_sha256'],all_100_triplet_epochs_match=True,
                               packed_training_archive_epoch1_match=True,packed_rng_endpoint_reference_match=True,
                               all_batch_effective_counts_match=True,initial_loss_delta_legacy_minus_packed=gaps,
                               initial_total_grad_l2_legacy=trace['first_total_grad_l2'],
                               initial_total_grad_l2_packed=float(first['grad_total']),
                               first_adam_update_l2_legacy=trace['first_adam_update_l2'])
        print(f'Validated seed {seed}: initialization, 100 epoch hashes, 13,400 batch counts and existing packed trace',flush=True)
    csv_write(OUT/'epoch_triplets.csv',stat_rows)
    return result


def collect(train,test,truth,csi):
    from utils.cc_helpers import FeatureExtractor
    from utils.nn_models import FCNet,predict
    device=torch.device('cuda:0')
    x=FeatureExtractor('abs').feature_extract(torch.from_numpy(csi),4)
    rows=[];losses=[];coords=[]
    for seed in SEEDS:
        for backend in ('legacy','packed'):
            if backend=='legacy':
                folder=OUT/f'legacy_seed{seed}'
                p,=folder.glob('evaluation/*/test_chart.npz')
                weights,=folder.glob('network_params/*.pth')
                with np.load(p) as d:
                    xy=d['coordinates']
                    np.testing.assert_array_equal(test,d['sample_indices'])
                    np.testing.assert_array_equal(truth[test],d['ground_truth'])
                recorded=json_read(p.with_name('metrics.json'))
                assert not recorded['affine_aligned'] and recorded['triplet_time_window']==5
                assert recorded['lambda_b']==recorded['lambda_box']==1 and recorded['seed']==seed
            else:
                folder=pack_folder(seed)
                weights=folder/'model.pth'
                with np.load(folder/'prediction.npz') as d:
                    xy=d['xy']
                    np.testing.assert_array_equal(test,d['index'])
            network=FCNet(416,(416,208,104,52,26),2).to(device)
            network.load_state_dict(torch.load(weights,map_location=device,weights_only=True))
            model=SimpleNamespace(device=device,network=network,par=SimpleNamespace(batch_size=100,out_features=2))
            np.testing.assert_array_equal(predict(model,x[test]).numpy(),xy)
            train_xy=predict(model,x[train]).numpy()
            test_sign, det, ratio=hand(xy,truth[test])
            train_sign,_,_=hand(train_xy,truth[train])
            mde,p95=distance(xy,truth[test]);tm,tp=distance(train_xy,truth[train])
            curve=csv_read(folder/'loss.csv')
            assert [int(r['epoch']) for r in curve]==list(range(1,101)) and all(r['steps']=='134' for r in curve)
            if backend=='packed':
                d=json_read(folder/'test_base.json')
                np.testing.assert_allclose([mde,p95],[d['MDE'],d['P95']],atol=2e-6)
                dest=OUT/f'verified_packed_seed{seed}'
                dest.mkdir(exist_ok=True)
                for name in ('train_status.json','loss.csv','gradients.csv','prediction.npz','model.pth'):
                    shutil.copy2(folder/name,dest/name)
            rows.append(dict(seed=seed,backend=backend,MDE_m=mde,P95_m=p95,handedness_test=test_sign,handedness_train=train_sign,
                             test_det_cross_cov=det,test_singular_ratio=ratio,train_MDE_m=tm,train_P95_m=tp,
                             **{f'loss_epoch_{i}':float(curve[i-1]['total']) for i in (1,25,50,75,100)},
                             weights_sha256=digest(weights)))
            coords.append(xy)
            losses.extend(dict(seed=seed,backend=backend,**{k:r[k] for k in ('epoch','steps','lr','total',*TERMS)}) for r in curve)
    for seed in SEEDS:
        la=[float(r['lr']) for r in losses if r['seed']==seed and r['backend']=='legacy']
        lb=[float(r['lr']) for r in losses if r['seed']==seed and r['backend']=='packed']
        np.testing.assert_allclose(la,lb,atol=1e-18,rtol=1e-14)
    csv_write(OUT/'pair_scores.csv',rows)
    csv_write(OUT/'loss_curves.csv',losses)
    np.savez_compressed(OUT/'raw_test_charts.npz',xy=np.stack(coords),test_index=test,true_xy=truth[test],
                        seed=[r['seed'] for r in rows],backend=[r['backend'] for r in rows])
    return rows,losses,np.stack(coords)


def plot(rows,losses,coords,true):
    fig,axes=plt.subplots(3,4,figsize=(14,8.7),layout='constrained')
    for i,seed in enumerate(SEEDS):
        for j,term in enumerate(('total',*TERMS)):
            ax=axes[i,j]
            for b,c in [('legacy','#136c92'),('packed','#b65c24')]:
                a=[r for r in losses if r['seed']==seed and r['backend']==b]
                ax.plot([int(r['epoch']) for r in a],[float(r[term]) for r in a],label=b,color=c,lw=1)
            ax.set(yscale='log',title=f'Seed {seed} · {term}',xlabel='Epoch')
            ax.grid(alpha=.2)
            if i==0 and j==0: ax.legend(frameon=False)
    fig.savefig(OUT/'paired_losses.png',dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(10.5,7.4),sharex=True,sharey=True,layout='constrained')
    for row,x in zip(rows,coords):
        ax=axes[int(row['backend']=='packed'),SEEDS.index(row['seed'])]
        ax.scatter(*true.T,s=3,color='#333333',alpha=.25,label='Reference')
        ax.scatter(*x.T,s=3,color='#146e9a',alpha=.55,label='Raw output')
        ax.set(title=f'{row["backend"]} · seed {row["seed"]} · {row["MDE_m"]:.2f} m',aspect='equal',xlabel='x (m)',ylabel='y (m)')
    axes[0,0].legend(loc='lower left',frameon=False)
    fig.savefig(OUT/'paired_raw_charts.png',dpi=150)
    plt.close(fig)


def main():
    cfg=json_read(S5B/'config.json')
    m=json_read(AUDIT/'input_manifest.json')
    for name in ('packed_training.py','train_s5b.py','config.json'):
        assert digest(S5B/name)==m['s5b_sources'][name]['sha256'],name
    with np.load(S5B/'run01/split_indices.npz') as d:
        tr,te=d['original_train'],d['test']
    for a,name in [(tr,'train'),(te,'test')]:
        assert hashlib.sha256(a.tobytes()).hexdigest()==m[f'{name}_indices_sha256']
    csi=np.load(DATA/'H.npy')
    power=20*np.log10(np.linalg.norm(csi[tr].reshape(len(tr),4,104),ord=2,axis=-1))
    checks=replay_schedule(cfg,tr,te,np.load(DATA/'timestamps.npy'),power)
    truth=np.load(DATA/'UE_pos.npy')[:,:2].astype(np.float32)
    rows,losses,coords=collect(tr,te,truth,csi)
    plot(rows,losses,coords,truth[te])
    json_write(OUT/'pair_verification.json',dict(seeds=list(SEEDS),checks=checks,raw_checkpoint_replays_exact=6,
               test_indices_match=True,lrs_match=True,packed_reused=3,legacy_new=3,
               historical_seed10_trace=json_read(OUT/'legacy_seed10/trace.json'),
               torch=str(torch.__version__),numpy=np.__version__,gpu=torch.cuda.get_device_name()))


if __name__=='__main__':
    main()
