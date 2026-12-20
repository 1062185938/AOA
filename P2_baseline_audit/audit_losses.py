"""Replay triplet selection and compare P2 loss operations on frozen parameters."""

import ast
import csv
import hashlib
import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.functional import triplet_margin_loss

from audit_p2 import SavedInputs, configure_pairs, load_network, read_json, write_csv, write_json


TERMS=('total','triplet','bilateration','box')


def replay_first_epoch(a, seed, edges, retain_batches):
    from utils.loss_helpers import get_triplet_batch
    from utils.nn_models import FCNet
    torch.manual_seed(seed)
    # The original FCNet initialization advances the CPU RNG before sampler creation.
    FCNet(416,(416,208,104,52,26),2)
    np.random.seed(a.current['split_seed'])
    np.testing.assert_array_equal(np.random.choice(len(a.xy),len(a.test),False),a.test)
    anchor,pos,neg=edges
    loader=torch.utils.data.DataLoader(torch.arange(len(anchor)),batch_size=a.current['batch_size'],shuffle=True)
    digest=hashlib.sha256()
    kept=[]
    positives,negatives,cross_file=[],[],[]
    files=a.s5b_split['file_number']
    for i,ids in enumerate(loader):
        t=get_triplet_batch(anchor[ids],pos[ids],neg[ids],1)
        digest.update(t.tobytes())
        if retain_batches and (i<retain_batches-1 or i==len(loader)-1):
            kept.append((i+1,t))
        k,p,n=a.train[t].T
        positives.append(np.abs(a.time[p]-a.time[k]))
        negatives.append(np.abs(a.time[n]-a.time[k]))
        cross_file.append(files[n]!=files[k])
    pos_time,neg_time,cross=map(np.concatenate,(positives,negatives,cross_file))
    h=digest.hexdigest()
    assert h==a.status[seed]['epoch1_triplets_sha256']
    tc=a.current['tc_s']
    summary=dict(seed=seed,batches=len(loader),triplets=len(pos_time),sha256_legacy_sampler=h,
                 exact_match_to_s5b=True,positive_time_eq0=int((pos_time==0).sum()),positive_time_gt5=int((pos_time>tc).sum()),
                 negative_time_le5=int((neg_time<=tc).sum()),negative_time_eq5=int((neg_time==tc).sum()),
                 negative_cross_capture_count=int(cross.sum()),negative_cross_capture_fraction=float(cross.mean()),
                 negative_time_median_s=float(np.median(neg_time)))
    return kept,summary


def original_terms(a, net, settings, batch):
    from utils.loss_helpers import bb_loss
    from utils.nn_models import triplet_pass
    model=SimpleNamespace(network=net,device=a.device,par=a.train_par)
    xy,mapper,ids,triplet=triplet_pass(model,settings.cpu_x,batch)
    users,near,far=np.where(settings.pairs[ids])
    if len(users):
        bilateral=triplet_margin_loss(xy[users],settings.ap[near],settings.ap[far],margin=a.train_par.M_b)
    else:
        bilateral=xy.new_zeros(())
    within=settings.use_box[ids]
    if within.any():
        box=bb_loss(xy[within],settings.box[settings.box_index[ids[within]]])
    else:
        box=xy.new_zeros(())
    assert torch.equal(mapper[ids],torch.arange(len(ids),device=a.device))
    return torch.stack((triplet+bilateral+box,triplet,bilateral,box))


def packed_forward_ast(path):
    syntax=ast.parse(path.read_text())
    cls=next(x for x in syntax.body if isinstance(x,ast.ClassDef) and x.name=='PackedFit')
    train=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='train')
    node=next(x for x in train.body if isinstance(x,ast.FunctionDef) and x.name=='forward')
    return compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec')


def packed_terms(a, net, settings, batch, forward):
    device=a.device
    size=a.current['batch_size']
    width=3*size
    selected,rev=np.unique(batch,return_inverse=True)
    xi=np.zeros((1,1,width),dtype=np.int16)
    xi[0,0,:len(selected)]=selected
    tri=np.zeros((1,1,size,3),dtype=np.int16)
    tri[0,0,:len(batch)]=rev.reshape(-1,3)
    values=[v.detach().clone().unsqueeze(0).requires_grad_(True) for v in net.parameters()]
    inputs=dict(torch=torch,triplet_margin_loss=triplet_margin_loss,
                cfg=a.current,fit=SimpleNamespace(x=settings.gpu_x),values=values,width=width,size=size,
                idx=torch.as_tensor(xi,device=device),local=torch.as_tensor(tri,device=device),
                counts=torch.tensor([[[len(selected),len(batch)]]],dtype=torch.int16,device=device),
                record=torch.zeros(1,dtype=torch.long,device=device),
                outer=torch.arange(1,device=device)[:,None],index_x=torch.arange(width,device=device)[None,:],
                index_t=torch.arange(size,device=device)[None,:],
                runs=[None],ap=settings.ap,p2=True,pair_idx=settings.pair_idx,pair_count=settings.pair_count,
                pair_slots=torch.arange(6,device=device)[None,None,:],
                box_idx=settings.gpu_box_index,box_mask=settings.gpu_box_mask,
                self=SimpleNamespace(data=SimpleNamespace(box=settings.box)),
                params=SimpleNamespace(lambda_b=1.,lambda_box=1.),
                treatment=SimpleNamespace(direction='none',lambda_h=0.,lambda_v=0.))
    exec(forward,inputs)
    return inputs['forward']()[:4,0],values


def gradients(terms, params):
    out=[]
    for value in terms.unbind(0):
        arrays=torch.autograd.grad(value,params,allow_unused=True,retain_graph=True)
        flat=torch.cat([v.detach().reshape(-1) if v is not None else torch.zeros_like(p).reshape(-1)
                        for p,v in zip(params,arrays)])
        out.append(flat)
    return torch.stack(out)


def loss_parity(a, first_batches, seed_batches):
    from utils.cc_helpers import FeatureExtractor
    x=FeatureExtractor('abs').feature_extract(torch.from_numpy(a.csi[a.train]),4)
    power=20*np.log10(np.linalg.norm(a.csi[a.train].reshape(len(a.train),4,104),axis=-1))
    qualified,pairs=configure_pairs(power,15,3)
    as_tensor=lambda data:torch.as_tensor(data,device=a.device)
    strongest=power.argmax(axis=1)
    use_box=qualified.any(axis=1)
    settings=SimpleNamespace(cpu_x=x,gpu_x=x.to(a.device),pairs=pairs,ap=as_tensor(a.ap),box=as_tensor(a.box),
                             box_index=strongest,use_box=use_box,
                             pair_idx=as_tensor(np.argsort(~pairs.reshape(-1,16),axis=1,kind='stable')[:,:6]),
                             pair_count=as_tensor(pairs.sum(axis=(1,2))),
                             gpu_box_index=as_tensor(strongest),gpu_box_mask=as_tensor(use_box))
    forward=packed_forward_ast(a.s5b/'packed_training.py')
    records=[]
    for cohort,seed,checkpoint in [('fresh_seed10_no_updates',10,None),*a.labels()]:
        net=load_network(a,checkpoint,initial_seed=10 if checkpoint is None else None)
        for batch_num,batch in first_batches:
            regular=original_terms(a,net,settings,batch)
            packed,values=packed_terms(a,net,settings,batch,forward)
            gr,gp=gradients(regular,tuple(net.parameters())),gradients(packed,values)
            grad_delta=torch.linalg.vector_norm(gr-gp,dim=1)
            grad_base=torch.linalg.vector_norm(gr,dim=1)
            grad_packed=torch.linalg.vector_norm(gp,dim=1)
            used=np.unique(batch)
            for j,term in enumerate(TERMS):
                records.append(dict(cohort=cohort,seed=seed,legacy_batch=batch_num,anchors=len(batch),
                                    unique_ue=len(used),eligible_pairs=int(pairs[used].sum()),eligible_boxes=int(use_box[used].sum()),
                                    term=term,original_loss=float(regular[j].detach()),packed_loss=float(packed[j].detach()),
                                    absolute_loss_difference=float(torch.abs(regular[j]-packed[j]).detach()),
                                    original_grad_l2=float(grad_base[j]),packed_grad_l2=float(grad_packed[j]),
                                    grad_vector_absolute_l2=float(grad_delta[j]),
                                    grad_vector_relative_l2=float(grad_delta[j]/grad_base[j].clamp(min=1e-6))))
    write_csv(a.out/'frozen_checkpoint_loss_parity.csv',records)
    trace_matches=[]
    for seed,batch in seed_batches.items():
        net=load_network(a,None,initial_seed=seed)
        legacy=original_terms(a,net,settings,batch)
        grad=torch.linalg.vector_norm(gradients(legacy,tuple(net.parameters())),dim=1)
        logged=next(r for r in csv_rows(a.formal/f'seed{seed}'/'gradients.csv') if (r['epoch'],r['batch'])==('1','1'))
        for j,term in enumerate(TERMS):
            legacy_value=float(legacy[j].detach());legacy_grad=float(grad[j])
            archived_value=float(logged[term]);archived_grad=float(logged[f'grad_{term}'])
            trace_matches.append(dict(seed=seed,term=term,legacy_loss=legacy_value,archived_s5b_loss=archived_value,
                                      abs_loss_delta=abs(legacy_value-archived_value),
                                      legacy_grad_l2=legacy_grad,archived_s5b_grad_l2=archived_grad,
                                      abs_grad_l2_delta=abs(legacy_grad-archived_grad)))
    write_csv(a.out/'initial_batch_archive_parity.csv',trace_matches)
    initial_first=next(r for r in records if r['cohort']=='fresh_seed10_no_updates' and r['legacy_batch']==1 and r['term']=='total')
    current_init=next(iter(csv_rows(a.formal/'seed10/gradients.csv')))
    meta=dict(original_and_packed_losses_executed=True,original_gpu_forward='triplet_pass / FCNet',
              packed_forward_from_ast='PackedFit.train.forward',gradient_computation='autograd.grad only, no optimizer',
              matched_batches=[int(i) for i,_ in first_batches],
              max_absolute_loss_difference=float(max(r['absolute_loss_difference'] for r in records)),
              max_parameter_gradient_delta_l2=float(max(r['grad_vector_absolute_l2'] for r in records)),
              max_parameter_gradient_delta_relative=float(max(r['grad_vector_relative_l2'] for r in records)),
              max_initial_loss_delta_to_s5b_archive=float(max(r['abs_loss_delta'] for r in trace_matches)),
              max_initial_grad_norm_delta_to_s5b_archive=float(max(r['abs_grad_l2_delta'] for r in trace_matches)),
              original_first_batch_total=initial_first['original_loss'],packed_first_batch_total=initial_first['packed_loss'],
              recorded_s5b_seed10_first_batch_total=float(current_init['total']))
    write_json(a.out/'frozen_loss_parity_summary.json',meta)
    print('Frozen loss / gradient parity:',meta,flush=True)


def csv_rows(path):
    with path.open(newline='',encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def trace_archive(a):
    history=[]
    gradient=[]
    for i,loss in enumerate(a.hist_xy['loss'],start=1):
        history.append(dict(cohort='historical',seed=10,epoch=i,steps=134,lr=.001*.1**((i-1)//25),
                            total=float(loss),triplet=None,bilateration=None,box=None))
    for seed in a.seeds:
        for r in csv_rows(a.formal/f'seed{seed}'/'loss.csv'):
            history.append(dict(cohort='S5B',seed=seed,**{k:r[k] for k in ('epoch','steps','lr',*TERMS)}))
        for r in csv_rows(a.formal/f'seed{seed}'/'gradients.csv'):
            gradient.append(dict(cohort='S5B',seed=seed,epoch=r['epoch'],batch=r['batch'],
                                 **{k:r[k] for k in (*TERMS,*(f'grad_{k}' for k in TERMS))}))
    write_csv(a.out/'training_loss_history.csv',history)
    write_csv(a.out/'training_gradient_history.csv',gradient)
    step_rows=[]
    for epoch in (1,25,50,75,100):
        for term in TERMS:
            y=np.array([float(r[term]) for r in history if r['cohort']=='S5B' and int(r['epoch'])==epoch])
            g=np.array([float(r[f'grad_{term}']) for r in gradient if int(r['epoch'])==epoch and int(r['batch'])==1])
            ref=float(a.hist_xy['loss'][epoch-1]) if term=='total' else None
            step_rows.append(dict(epoch=epoch,term=term,s5b_seeds=len(y),epoch_loss_mean=float(y.mean()),
                                  epoch_loss_sd=float(y.std(ddof=1)),first_batch_gradient_mean_L2=float(g.mean()),
                                  first_batch_gradient_sd_L2=float(g.std(ddof=1)),historical_epoch_loss_seed10=ref))
    write_csv(a.out/'loss_gradient_summary.csv',step_rows)
    write_json(a.out/'training_backend_audit.json',dict(
        historical='original utils/nn_models.py: dynamic FCNet nn.Linear + Adam normal eager StepLR',
        s5b='PackedFit.train: zero padded fixed-width per-seed baddbmm + capture-ready Adam and scalar device LR',
        adam_runtime_class_file=inspect.getsourcefile(torch.optim.Adam),
        adam_runtime_signature=str(inspect.signature(torch.optim.Adam)),
        current_torch=str(torch.__version__),
        checkpoint_optimizer_state_archived=False,
        historical_component_or_gradient_trace_archived=False,
        original_biases= 'PyTorch Linear default; hidden weights He initialization; output weights Xavier',
        current_matmul_precision=torch.get_float32_matmul_precision(),
        current_cuda_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32)))


def main():
    a=SavedInputs(read_json('config.json'))
    from utils.loss_helpers import get_pos_neg_edges
    edges=get_pos_neg_edges(a.time[a.train],a.train_par.Tc,a.train_par.Tf,a.train_par.segment_start_idcs)
    assert len(edges[0])==len(a.train)==13345
    audit=[]
    seed_batches={}
    for seed in a.seeds:
        batches,stats=replay_first_epoch(a,seed,edges,a.cfg['loss_probe_batches'] if seed==10 else 2)
        audit.append(stats)
        seed_batches[seed]=batches[0][1]
        if seed==10:
            first=batches
    write_csv(a.out/'sampler_replay.csv',audit)
    trace_archive(a)
    loss_parity(a,first,seed_batches)


if __name__=='__main__':
    main()
