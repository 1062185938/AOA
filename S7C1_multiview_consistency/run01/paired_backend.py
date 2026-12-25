"""Batch independent model seeds on the GPU, retaining the original sample and Adam schedule."""

LOG_TERMS=('total','triplet','consistency','weighted_consistency','h','v')
from dataclasses import asdict
import hashlib
from types import SimpleNamespace
import time

import numpy as np
import torch
from torch import nn
from torch.nn.functional import triplet_margin_loss

from train_s5b import model_params, read_json, write_csv, write_json
from utils.loss_helpers import get_triplet_batch
from utils.nn_models import FCNet


def build_seed(data, fit, seed, epochs):
    cfg=data.cfg
    torch.manual_seed(seed)
    np.random.seed(cfg['split_seed'])
    np.testing.assert_array_equal(np.random.choice(len(data.obs['stride5_index']),len(data.test),False),data.test)
    net=FCNet(416,(416,208,104,52,26),2)
    initial={name:par.detach().clone() for name,par in net.named_parameters()}
    anchors,positive,negative=fit.edges
    size=cfg['batch_size']
    loader=torch.utils.data.DataLoader(torch.arange(len(anchors)),batch_size=size,shuffle=True)
    steps=len(loader)
    total=epochs*steps
    index=np.zeros((total,3*size),np.int16)
    mapped=np.zeros((total,size,3),np.int16)
    counts=np.zeros((total,2),np.int16)
    checksum=hashlib.sha256()
    for epoch in range(epochs):
        for step, anchor_ids in enumerate(loader):
            k=epoch*steps+step
            t=get_triplet_batch(anchors[anchor_ids],positive[anchor_ids],negative[anchor_ids],1)
            if epoch==0:
                checksum.update(t.tobytes())
            times,rev=np.unique(t,return_inverse=True)
            index[k,:len(times)]=times
            mapped[k,:len(t)]=rev.reshape(-1,3)
            counts[k]=len(times),len(t)
    ref=fit.index[np.random.choice(len(fit.index),cfg['ref_count_b2'],replace=False)]
    return SimpleNamespace(initial=initial,index=index,mapped=mapped,counts=counts,steps=steps,refs=ref,
                           hash=checksum.hexdigest(),epochs=epochs)


class PackedFit:
    def __init__(self,data,stage,seeds,epochs=None):
        self.data=data
        self.stage=stage
        self.fit=data.sets[stage]
        self.epochs=epochs or data.cfg['epochs']
        self.cache={}
        t=time.monotonic()
        for seed in seeds:
            self.cache[seed]=build_seed(data,self.fit,seed,self.epochs)
        print(f'{stage} precomputed original sampler for {len(seeds)} seeds in {time.monotonic()-t:.1f}s',flush=True)

    def train(self,treatment,paths):
        pending={s:p for s,p in paths.items() if not (p/'train_status.json').exists()}
        if not pending:
            return {s:read_json(p/'train_status.json') for s,p in paths.items()}
        device=self.data.device
        cfg=self.data.cfg
        seeds=list(pending)
        runs=[self.cache[s] for s in seeds]
        steps=runs[0].steps
        epochs=self.epochs
        size=cfg['batch_size']
        width=3*size
        fit=self.fit
        params=model_params(cfg,self.data.ap,treatment,epochs)
        parameter_keys=list(runs[0].initial)
        values=[nn.Parameter(torch.stack([r.initial[key] for r in runs]).to(device)) for key in parameter_keys]
        initial=[p.detach().clone() for p in values]
        # Step dimension comes first so step indexing takes a single dense slice.
        idx=torch.as_tensor(np.stack([r.index for r in runs],axis=1),device=device)
        local=torch.as_tensor(np.stack([r.mapped for r in runs],axis=1),device=device)
        counts=torch.as_tensor(np.stack([r.counts for r in runs],axis=1),device=device)
        outer=torch.arange(len(runs),device=device)[:,None]
        index_x=torch.arange(width,device=device)[None,:]
        index_t=torch.arange(size,device=device)[None,:]
        lr=torch.tensor(cfg['lr'],dtype=torch.float32,device=device)
        opt=torch.optim.Adam(values,lr=lr,capturable=True)
        record=torch.zeros(1,dtype=torch.long,device=device)
        running=torch.zeros((6,len(runs)),device=device)
        ap=torch.as_tensor(self.data.ap,device=device)
        p2=treatment.base=='P2'
        if p2:
            pair_idx=torch.as_tensor(fit.pairs[:,:6],device=device)
            pair_count=torch.as_tensor(fit.pair_count,device=device)
            box_idx=torch.as_tensor(fit.box_index,device=device)
            box_mask=torch.as_tensor(fit.use_box,device=device)
            pair_slots=torch.arange(6,device=device)[None,None,:]
        if treatment.direction!='none':
            w=fit.w[treatment.quality].clone()
            if not treatment.lambda_v:
                w[:,:,1]=0
            target=fit.q[treatment.direction]
            g=self.data.geometry

        paired=self.family in ("C2","C3")
        mixed=self.family in ("C1","C3")
        decision=self.schedule
        view_x,view_q,view_w=self.views
        ramp=self.ramp

        def network(x):
            for layer,(weight,bias) in enumerate(zip(values[::2],values[1::2])):
                x=torch.baddbmm(bias[:,None,:],x,weight.transpose(-2,-1))
                if layer < len(values)//2-1:
                    x=torch.relu(x)
            return x

        def forward():
            xi=idx.index_select(0,record).squeeze(0).long()
            ti=local.index_select(0,record).squeeze(0).long()
            count=counts.index_select(0,record).squeeze(0).long()
            valid_sample=index_x<count[:,:1]
            valid_triplet=index_t<count[:,1:]
            epoch_id=torch.div(record,steps,rounding_mode='floor')
            choice=decision.index_select(0,epoch_id).squeeze(0)[outer,xi].long()
            noisy=choice%11
            clean_flag=choice>=11
            view=torch.where(clean_flag,0,noisy) if mixed else torch.zeros_like(noisy)
            consistency=fit.x.new_zeros(len(runs))
            if paired:
                clean,student=network(torch.cat([view_x[0,xi],view_x[noisy,xi]],dim=1)).split(width,dim=1)
                x=torch.where(clean_flag[:,:,None],clean,student) if mixed else clean
                consistency=((student-clean.detach()).square().sum(-1)*valid_sample).sum(-1)/count[:,0]
            else:
                x=network(view_x[view,xi])
            a,p,n=ti.unbind(dim=-1)
            residual=triplet_margin_loss(x[outer,a].reshape(-1,2),x[outer,p].reshape(-1,2),
                                         x[outer,n].reshape(-1,2),margin=cfg['triplet_margin'],reduction='none').reshape(-1,size)
            triplet=(residual*valid_triplet).sum(dim=-1)/count[:,1]
            zero=x.new_zeros(len(runs))
            bilateral=box=horizontal=vertical=zero
            if p2:
                pairs=pair_idx[xi]
                active=pair_slots<pair_count[xi][:,:,None]
                active=active & valid_sample[:,:,None]
                y=x[:,:,None,:].expand(-1,-1,6,-1).reshape(-1,2)
                errors=triplet_margin_loss(y,ap[pairs//4].reshape(-1,2),ap[pairs%4].reshape(-1,2),
                                           margin=cfg['p2']['bilateration_margin'],reduction='none').reshape(-1,width,6)
                bilateral=(errors*active).sum(dim=(1,2))/active.sum(dim=(1,2)).clamp(min=1)
                selected=self.data.box[box_idx[xi]]
                gap=torch.maximum(selected[:,:,0,:]-x,x-selected[:,:,1,:]).clamp(min=0).square()
                visible=box_mask[xi]&valid_sample
                box=(gap.sum(dim=-1)*visible).sum(dim=-1)/visible.sum(dim=-1).clamp(min=1)
            if treatment.direction!='none':
                observation_weights=view_w[view,xi]*valid_sample[:,:,None,None]
                pred=g.project(x.reshape(-1,2)).reshape(len(runs),width,4,2)
                if treatment.direction=='phase':
                    pred=pred*g.wavenumber_spacing
                    item=1-torch.cos(pred-target[xi])
                else:
                    item=(pred-view_q[view,xi]).square()
                axis_scores=(observation_weights*item).sum(dim=(1,2))/(observation_weights.sum(dim=(1,2))+1e-8)
                horizontal,vertical=axis_scores.unbind(dim=-1)
            total=triplet+params.lambda_b*bilateral+params.lambda_box*box+treatment.lambda_h*horizontal+treatment.lambda_v*vertical
            lam=ramp.index_select(0,record).squeeze(0)*self.strength
            return torch.stack((total+lam*consistency,triplet,consistency,lam*consistency,horizontal,vertical))

        def update():
            opt.zero_grad(set_to_none=True)
            terms=forward()
            terms[0].sum().backward()
            opt.step()
            running.add_(terms.detach())
            record.add_(1)

        def reset():
            with torch.no_grad():
                for p,orig in zip(values,initial):
                    p.copy_(orig)
                    for state in opt.state[p].values():
                        state.zero_()
                record.zero_()
                running.zero_()
                opt.zero_grad(set_to_none=True)

        t=time.monotonic()
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            update()
            reset()
        torch.cuda.current_stream().wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            update()
        reset()
        losses=[[] for _ in seeds]
        gradients=[[] for _ in seeds]
        current_lr=cfg['lr']
        for epoch in range(epochs):
            running.zero_()
            for step in range(steps):
                if (epoch==0 and step<3) or (step==0 and epoch in (24,49,74,99)):
                    terms=forward()
                    components=terms.detach().cpu().numpy()
                    magnitudes=[]
                    for component in terms.unbind():
                        if component.requires_grad:
                            grad=torch.autograd.grad(component.sum(),values,retain_graph=True)
                            norm=torch.stack([v.detach().reshape(len(seeds),-1).square().sum(-1) for v in grad]).sum(0).sqrt()
                        else:
                            norm=torch.zeros(len(seeds),device=device)
                        magnitudes.append(norm.cpu().numpy())
                    for i in range(len(seeds)):
                        gradients[i].append(dict(epoch=epoch+1,batch=step+1,**dict(zip(LOG_TERMS,components[:,i])),
                                                 **{f'grad_{k}':v[i] for k,v in zip(LOG_TERMS,magnitudes)}))
                graph.replay()
            cols=running.cpu().numpy()/steps
            for i in range(len(seeds)):
                losses[i].append(dict(epoch=epoch+1,steps=steps,lr=current_lr,**dict(zip(LOG_TERMS,cols[:,i]))))
            if (epoch+1)%cfg['step_lr_period']==0:
                current_lr*=.1
                lr.fill_(current_lr)
        for i,(seed,path) in enumerate(pending.items()):
            path.mkdir(parents=True,exist_ok=True)
            write_csv(path/'loss.csv',losses[i])
            write_csv(path/'gradients.csv',gradients[i])
            tmp=path/'model.partial'
            torch.save({key:val[i].detach().cpu() for key,val in zip(parameter_keys,values)},tmp)
            tmp.replace(path/'model.pth')
            info=dict(**asdict(treatment),seed=seed,stage=self.stage,epochs_completed=epochs,steps=steps,
                      nonfinite=not bool(np.isfinite(losses[i][-1]['total'])),seconds=round(time.monotonic()-t,3),
                      training_backend='packed_cuda_independent_adam',b2_reference_indices=runs[i].refs.tolist(),
                      epoch1_triplets_sha256=runs[i].hash)
            write_json(path/'train_status.json',info)
        print(f'{self.stage} {treatment.key()} {len(seeds)} seeds in {time.monotonic()-t:.1f}s',flush=True)
        return {s:read_json(p/'train_status.json') for s,p in paths.items()}
