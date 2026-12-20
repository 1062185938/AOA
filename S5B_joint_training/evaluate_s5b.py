"""Compute per-seed, paired and grouped scores for the frozen S5-B plan."""

import argparse
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree

from train_s5b import Treatment, read_json, read_npz, write_csv, write_json
from utils.cc_helpers import evaluate_cc


STRUCTURE = ('TW','CT','KS','RD','KNN10')
POSITION = ('MDE','RMSE','median_m','P95','lt_0p5m','lt_1m','lt_2m')


def position_scores(values):
    if values is None or len(values)==0 or not np.isfinite(values).all():
        return dict.fromkeys(POSITION)
    e = values.astype(np.float64)
    return dict(MDE=float(e.mean()), RMSE=float(np.sqrt((e**2).mean())),
                median_m=float(np.median(e)), P95=float(np.percentile(e,95)),
                lt_0p5m=float((e<.5).mean()), lt_1m=float((e<1).mean()), lt_2m=float((e<2).mean()))


def nearest_ten(xy):
    rows = cKDTree(xy).query(xy,k=11)[1]
    return np.stack([r[r!=i][:10] for i,r in enumerate(rows)])


class Evaluator:
    def __init__(self,cfg,root):
        self.cfg = cfg
        self.root = root
        s5a = Path(cfg['s5a_dir'])
        ics = read_npz(root/'split_indices.npz')
        self.ids = ics['test']
        self.file = ics['file_number'][self.ids]
        self.raw_index = ics['raw_index'][self.ids]
        self.timestamp = ics['timestamp_s'][self.ids]
        self.truth = np.load(Path(cfg['data_dir'])/'UE_pos.npy')[self.ids,:2].astype(np.float32)
        self.truth_knn = nearest_ten(self.truth)
        meta = read_json(s5a/'geometry_s1_snapshot.json')
        self.rotation = np.asarray(read_json(s5a/'run01/alignment.json')['legacy_rotation'])
        self.bounds = np.asarray(read_json(s5a/'run01/grid_definition.json')['grid_bounds_m'])
        self.ap = np.array([a['center_m'] for a in meta['aps']])
        self.axes = np.asarray([[a['right'],a['up']] for a in meta['aps']])
        self.axes /= np.linalg.norm(self.axes,axis=-1,keepdims=True)
        self.wave = 2*np.pi*meta['carrier_hz']/299792458.*np.array([a['spacing_m'] for a in meta['aps']])
        raw = read_npz(s5a/'run01/observations.npz')
        self.q = np.stack((raw['q_h'][self.ids], raw['q_v'][self.ids]),axis=-1)
        self.phase = np.stack((raw['phase_h'][self.ids], raw['phase_v'][self.ids]),axis=-1)
        self.gate = np.stack((raw['h_pass'][self.ids], raw['v_pass'][self.ids]),axis=-1)
        self.ap_count_h = self.gate[:,:,0].sum(axis=-1)
        self.ap_count_hv = self.gate.any(axis=-1).sum(axis=-1)

    def project(self, xy):
        world = xy @ self.rotation.T
        xyz = np.column_stack((world,np.full(len(world),self.cfg['height_m'])))
        delta = xyz[:,None,:]-self.ap
        direction = delta/(np.linalg.norm(delta,axis=-1,keepdims=True)+1e-8)
        return np.einsum('nad,axd->nax',direction,self.axes)

    def result(self, path, restriction):
        pred = read_npz(path/'prediction.npz')
        np.testing.assert_array_equal(self.ids,pred['index'])
        info = read_json(path/'train_status.json')
        aligned = restriction=='B2'
        is_position = aligned or restriction=='position'
        tag = 'b2' if aligned else 'base'
        metrics_path = path/f'test_{tag}.json'
        if metrics_path.exists():
            return read_json(metrics_path)
        xy = pred['b2_xy'] if aligned else pred['xy']
        finite = np.isfinite(xy).all(axis=1)
        score = dict.fromkeys(STRUCTURE)
        degenerate = True
        nearly_linear = None
        long_sd = None
        oob = None
        if finite.all():
            sv = np.linalg.svd(xy-xy.mean(axis=0),compute_uv=False)/np.sqrt(len(xy))
            long_sd = float(sv[0])
            nearly_linear = 0. if sv[0]<1e-8 else float(sv[1]/sv[0])
            degenerate = bool(nearly_linear < self.cfg['collapse_short_ratio'] or
                              (is_position and long_sd < self.cfg['collapse_long_sd_m']))
            if sv[0] > 1e-8:
                tw, ct = evaluate_cc(self.truth,xy,'TW-CT')
                ks, rd = evaluate_cc(self.truth,xy,'KS-RD')
                overlap = (self.truth_knn[:,:,None]==nearest_ten(xy)[:,None,:]).any(axis=-1).mean()
                score.update(TW=float(tw),CT=float(ct),KS=float(ks),RD=float(rd),KNN10=float(overlap))
            if is_position:
                world=xy@self.rotation.T
                oob=float(((world<self.bounds[:,0])|(world>self.bounds[:,1])).any(axis=1).mean())
        errors = np.linalg.norm(xy-self.truth,axis=-1) if is_position and finite.all() else None
        score.update(position_scores(errors))
        score.update(records=len(xy), abnormal_ratio=float((~finite).mean()), out_of_bounds_ratio=oob,
                     collapsed=int(degenerate), rank_ratio=nearly_linear, chart_long_sd=long_sd,
                     nonfinite_training=int(info['nonfinite']))
        angles = {f'{quantity}_{axis}':None for axis in ('h','v')
                  for quantity in ('csi_cos_mae','csi_phase_mae_deg','csi_cos_loss','csi_phase_loss','truth_cos_mae','truth_phase_mae_deg')}
        arrays = dict(stride5_index=self.ids,file_number=self.file,raw_index=self.raw_index,timestamp_s=self.timestamp,
                      predicted_xy=xy,true_xy=self.truth, qualified_ap_h=self.ap_count_h,qualified_ap_hv=self.ap_count_hv,
                      h_mask=self.gate[:,:,0],v_mask=self.gate[:,:,1],raw_network_xy=pred['xy'])
        if errors is not None:
            arrays['position_error_m']=errors
            q_hat=self.project(xy)
            q_true=self.project(self.truth)
            dq_csi=q_hat-self.q
            dq_true=q_hat-q_true
            dangle_csi=np.angle(np.exp(1j*(self.wave*q_hat-self.phase)))
            dangle_true=np.angle(np.exp(1j*self.wave*dq_true))
            arrays.update(predicted_q=q_hat, cosine_error_to_csi=dq_csi, cosine_error_to_true=dq_true,
                          circular_phase_error_to_csi_rad=dangle_csi, circular_phase_error_to_true_rad=dangle_true)
            for a, axis in enumerate(('h','v')):
                ok=self.gate[:,:,a]
                d=dq_csi[:,:,a][ok]
                ph=dangle_csi[:,:,a][ok]
                angles.update({f'csi_cos_mae_{axis}':float(np.abs(d).mean()),f'csi_phase_mae_deg_{axis}':float(np.degrees(np.abs(ph)).mean()),
                               f'csi_cos_loss_{axis}':float((d**2).mean()),f'csi_phase_loss_{axis}':float((1-np.cos(ph)).mean()),
                               f'truth_cos_mae_{axis}':float(np.abs(dq_true[:,:,a][ok]).mean()),
                               f'truth_phase_mae_deg_{axis}':float(np.degrees(np.abs(dangle_true[:,:,a][ok])).mean())})
        np.savez_compressed(path/f'test_{tag}.npz',**arrays)
        groups=[]
        for axis, count in [('H',self.ap_count_h),('HV',self.ap_count_hv)]:
            for n in range(5):
                use=count==n
                groups.append(dict(axis=axis,ap_count=n,records=int(use.sum()),**position_scores(None if errors is None else errors[use])))
        score.update(angles,groups=groups)
        write_json(metrics_path,score)
        return score


def summarize(rows):
    fields=[k for k in rows[0] if k not in ('method','seed','records')]
    out=[]
    for method in dict.fromkeys(r['method'] for r in rows):
        run=[r for r in rows if r['method']==method]
        row=dict(method=method,seeds=len(run),collapse_count=sum(r['collapsed'] for r in run),
                 nonfinite_training_count=sum(r['nonfinite_training'] for r in run))
        for field in fields:
            vals=[r[field] for r in run if r[field] is not None]
            row[f'{field}_n']=len(vals)
            row[f'{field}_mean']=float(np.mean(vals)) if vals else None
            row[f'{field}_sd']=float(np.std(vals,ddof=1)) if len(vals)>1 else None
        out.append(row)
    return out


def compare_pairs(rows,plan):
    by={(r['method'],r['seed']):r for r in rows}
    pairs=[('B1','D1'),('D1','D2'),('D2','D3'),('D2','D4'),('D4','D5'),('P2','D6'),('P2','D6_CSI'),
           ('B2',plan['best_direction_val_xy'])]
    pairs.extend(('Q1',f'Q{q}') for q in (0,2,3,4,5))
    pairs.extend((f'D{i}',f'D{i}_CSI') for i in range(1,7))
    output=[]
    for reference,test in pairs:
        for metric in (*STRUCTURE,*POSITION,'csi_phase_mae_deg_h','csi_phase_mae_deg_v'):
            diffs=[]
            for seed in plan['formal_seeds']:
                a=by[(reference,seed)][metric]
                b=by[(test,seed)][metric]
                if a is not None and b is not None:
                    diffs.append(b-a)
            output.append(dict(reference=reference,test=test,metric=metric,n=len(diffs),
                               mean_test_minus_reference=float(np.mean(diffs)) if diffs else None,
                               sd_test_minus_reference=float(np.std(diffs,ddof=1)) if len(diffs)>1 else None,
                               lower_count=sum(x<0 for x in diffs),higher_count=sum(x>0 for x in diffs)))
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('config.json'))
    parser.add_argument('--watch', action='store_true')
    args=parser.parse_args()
    cfg=read_json(args.config)
    root=Path(cfg['output_dir'])
    plan=read_json(root/'selected_plan.json')
    ev=Evaluator(cfg,root)
    remaining={(label,seed):Treatment(**setting) for label,setting in plan['methods'].items() for seed in plan['formal_seeds']}
    scores={}
    grouped=[]
    while remaining:
        for label,seed in list(remaining):
            treatment=remaining[(label,seed)]
            path=root/'formal'/treatment.key()/f'seed{seed}'
            if not (path/'prediction.npz').is_file():
                continue
            restriction='B2' if label=='B2' else ('B1' if label=='B1' else 'position')
            result=ev.result(path,restriction)
            grouped.extend(dict(method=label,seed=seed,**r) for r in result.pop('groups'))
            scores[(label,seed)]=dict(method=label,seed=seed,**result)
            del remaining[(label,seed)]
        if scores:
            write_csv(root/'per_seed_scores.csv',list(scores.values()))
        if remaining:
            if not args.watch:
                raise RuntimeError(f'{len(remaining)} evaluation rows still need trained predictions')
            time.sleep(15)
    rows=[scores[k] for k in [(label,seed) for label in plan['methods'] for seed in plan['formal_seeds']]]
    write_csv(root/'per_seed_scores.csv',rows)
    write_csv(root/'summary_scores.csv',summarize(rows))
    write_csv(root/'paired_differences.csv',compare_pairs(rows,plan))
    write_csv(root/'ap_count_scores_by_seed.csv',grouped)
    group_means=[]
    for method in plan['methods']:
        for axis in ('H','HV'):
            for count in range(5):
                group=[r for r in grouped if r['method']==method and r['axis']==axis and r['ap_count']==count]
                stat=dict(method=method,axis=axis,ap_count=count,records=group[0]['records'])
                for field in POSITION:
                    vals=[r[field] for r in group if r[field] is not None]
                    stat[f'{field}_mean']=float(np.mean(vals)) if vals else None
                    stat[f'{field}_sd']=float(np.std(vals,ddof=1)) if len(vals)>1 else None
                group_means.append(stat)
    write_csv(root/'ap_count_summary.csv',group_means)
    write_json(root/'evaluation_complete.json',{'per_seed_rows':len(rows),'methods':list(plan['methods']),
                                                'formal_seeds':plan['formal_seeds']})


if __name__=='__main__':
    main()
