"""Read saved P2 weights and data without creating or updating an optimizer."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import sys
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
import torch


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def write_csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key:data[key] for key in data.files}


def fingerprint(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024), b''):
            digest.update(chunk)
    stat = path.stat()
    return dict(path=str(path), sha256=digest.hexdigest(), bytes=stat.st_size, mtime_epoch=stat.st_mtime)


def exact_difference(a,b):
    return float(np.abs(a-b).max())


def path_in(asset):
    match, = asset
    return match


class SavedInputs:
    def __init__(self, cfg):
        self.cfg = cfg
        self.out = Path(cfg['output_dir'])
        self.out.mkdir(exist_ok=True,parents=True)
        self.hist = Path(cfg['historical_run']).resolve()
        self.s5b = Path(cfg['s5b_dir']).resolve()
        self.s5a = Path(cfg['s5a_dir']).resolve()
        self.raw = Path(cfg['raw_data_dir']).resolve()
        self.hist_main = self.hist/'source/main_p2.py'
        self.hist_root = self.hist/'p2'
        self.hist_w = path_in((self.hist_root/'network_params').glob('*.pth'))
        self.hist_p = path_in((self.hist_root/'training_testing_params').glob('*.pckl'))
        self.hist_xy_file = path_in((self.hist_root/'evaluation').glob('*/test_chart.npz'))
        self.hist_xy = read_npz(self.hist_xy_file)
        self.hist_metrics = read_json(self.hist_root/'verified_metrics.json')
        self.current = read_json(self.s5b/'config.json')
        self.plan = read_json(self.s5b/'run01/selected_plan.json')
        self.s5b_split = read_npz(self.s5b/'run01/split_indices.npz')
        self.s5a_data = read_npz(self.s5a/'run01/observations.npz')
        self.seeds = self.plan['formal_seeds']
        assert self.seeds == list(range(10,20))
        assert self.plan['methods']['P2'] == dict(base='P2',direction='none',quality='Q0',lambda_h=0.,lambda_v=0.)
        self.formal = self.s5b/'run01/formal/P2-none-Q0-h0-v0'
        self.status = {s:read_json(self.formal/f'seed{s}'/'train_status.json') for s in self.seeds}
        assert all(v['base']=='P2' and v['direction']=='none' and v['steps']==134 and v['epochs_completed']==100
                   for v in self.status.values())
        self.data = Path(self.current['data_dir']).resolve()
        assert Path(self.hist_metrics['data_dir']).resolve()==self.data
        self.csi = np.load(self.data/'H.npy')
        self.time = np.load(self.data/'timestamps.npy')
        self.xyz = np.load(self.data/'UE_pos.npy')
        self.xy = self.xyz[:,:2].astype(np.float32)
        self.ap3 = np.load(self.data/'AP_pos.npy')
        self.ap = self.ap3[:,:2].astype(np.float32)
        self.box = np.load(self.data/'bounding_boxes_APs.npy').astype(np.float32)
        self.train = self.s5b_split['original_train']
        self.test = self.s5b_split['test']
        sys.path.insert(0,str(self.hist/'source'))
        # This is the local, user-owned Parameter archive from the known historical run.
        with self.hist_p.open('rb') as stream:
            self.train_par,self.test_par=pickle.load(stream)
        np.testing.assert_equal(self.csi.shape,(16681,32,13))
        np.testing.assert_equal(self.csi.dtype,np.dtype('complex64'))
        np.testing.assert_array_equal(self.train,self.train_par.dataset_idcs)
        np.testing.assert_array_equal(self.test,self.test_par.dataset_idcs)
        np.testing.assert_array_equal(self.test,self.hist_xy['sample_indices'])
        np.testing.assert_array_equal(self.xy[self.test],self.hist_xy['ground_truth'])
        np.testing.assert_array_equal(self.time[self.train],self.train_par.UE_timestamps)
        np.testing.assert_array_equal(self.xy[self.train],self.train_par.UE_pos)
        np.testing.assert_array_equal(self.ap,self.train_par.ap_pos)
        np.testing.assert_array_equal(self.test,np.random.RandomState(10).choice(len(self.xy),3336,False))
        for key in ('raw_index','file_number','timestamp_s','stride5_index'):
            np.testing.assert_array_equal(self.s5b_split[key],self.s5a_data[key])
        np.testing.assert_array_equal(self.time,self.s5b_split['timestamp_s'])
        np.testing.assert_array_equal(np.sort(np.r_[self.train,self.test]),np.arange(len(self.xy)))
        np.testing.assert_array_equal(np.sort(np.r_[self.s5b_split['train'],self.s5b_split['validation']]),self.train)
        self.device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    def labels(self):
        return [('historical',10,self.hist_w)]+[('S5B',s,self.formal/f'seed{s}'/'model.pth') for s in self.seeds]


def source_and_data_check(a):
    from utils.cc_helpers import FeatureExtractor
    cfg=a.current
    par=a.train_par
    s5a_alignment=read_json(a.s5a/'run01/alignment.json')
    raw_spec=read_json(a.raw/'spec.json')
    geometry=read_json(a.s5a/'geometry_s1_snapshot.json')['aps']
    raw_ap=np.array([r['location'] for r in raw_spec['antennas']])
    np.testing.assert_allclose(raw_ap,np.array([x['center_m'] for x in geometry]),atol=1e-12)
    ap_mapping=np.array([r['assignments'] for r in raw_spec['antennas']])
    np.testing.assert_array_equal(ap_mapping,np.array([x['channels'] for x in geometry]))
    np.testing.assert_array_equal(np.sort(ap_mapping.ravel()),np.arange(32))
    rot=np.asarray(s5a_alignment['legacy_rotation'])
    aligned=raw_ap.copy()
    aligned[:,:2]=raw_ap[:,:2]@rot
    np.testing.assert_allclose(a.ap3,aligned,atol=1e-12)
    truth_original=read_npz(a.s5a/'run01/truth_eval.npz')['ue_xyz_m']
    np.testing.assert_allclose(truth_original[:,:2]@rot,a.xyz[:,:2],atol=1e-12)
    np.testing.assert_array_equal(truth_original[:,2],a.xyz[:,2])
    np.testing.assert_array_equal(a.box,np.array([[[-5.5,-13.5],[-0.5,-1]],[[-13,-7.5],[-0.5,-1]]]*2))
    axes=np.array([[x[k] for k in ('right','up','front')] for x in geometry])
    axes[..., :2]=axes[..., :2]@rot
    coord_rows=[]
    for i, x in enumerate(geometry):
        lo,hi=a.box[i]
        coord_rows.append(dict(ap=x['ap'],h_columns=f'{8*i}-{8*i+7}',raw_antenna_order=' '.join(map(str,ap_mapping[i].ravel())),
                               ap_x=float(a.ap3[i,0]),ap_y=float(a.ap3[i,1]),ap_z=float(a.ap3[i,2]),
                               box_label='AC' if i%2==0 else 'BD',box_xmin=lo[0],box_ymin=lo[1],
                               box_xmax=hi[0],box_ymax=hi[1],
                               **{k:' '.join(f'{v:.7f}' for v in w) for k,w in zip(('right_xy_z','up_xy_z','front_xy_z'),axes[i])}))
    write_csv(a.out/'ap_coordinate_mapping.csv',coord_rows)
    a.x_all=FeatureExtractor('abs').feature_extract(torch.from_numpy(a.csi),4)
    for ix in (a.train,a.test):
        x_old=par.fe.feature_extract(torch.from_numpy(a.csi[ix].astype(np.complex64)[:,:,:par.W]),4)
        torch.testing.assert_close(a.x_all[ix],x_old,rtol=0,atol=0)
    assert par.fe.feature_extraction_method=='abs' and a.x_all.shape==(16681,416)
    assert torch.isfinite(a.x_all).all()
    assert (par.lambda_b,par.lambda_box,par.Tc,par.M_t,par.M_b,par.M_p,par.P_thresh)==(1,1,5,.5,.5,3,15)
    assert (par.num_epochs,par.batch_size,par.learning_rate,par.use_scheduler,par.scheduler_param)==(100,100,.001,1,25)
    assert (par.in_features,par.hidden_features,par.out_features)==(416,(416,208,104,52,26),2)
    assert len(par.segment_start_idcs)==1 and par.segment_start_idcs[0]==0 and np.isinf(par.Tf)
    assert par.bb_src=='ap' and par.box_mode==1 and par.epoch_L1_on==0
    p2=cfg['p2']
    assert (p2['lambda_b'],p2['lambda_box'],cfg['tc_s'],cfg['triplet_margin'],p2['bilateration_margin'],
            p2['margin_db'],p2['power_min_db'])==(1,1,5,.5,.5,3,15)
    assert (cfg['epochs'],cfg['batch_size'],cfg['lr'],cfg['step_lr_period'],cfg['split_seed'])==(100,100,.001,25,10)
    assert a.hist_metrics['epoch_Lt_on']==0 and not a.hist_metrics['affine_aligned']
    source_old={p.name:fingerprint(p) for p in sorted((a.hist/'source/utils').glob('*.py'))}
    source_new={p.name:fingerprint(p) for p in sorted((a.s5b/'legacy/utils').glob('*.py'))}
    assert {k:v['sha256'] for k,v in source_old.items()}=={k:v['sha256'] for k,v in source_new.items()}
    legacy_repo=Path(a.cfg['legacy_repo'])
    orig_prep=fingerprint(legacy_repo/'preprocess_dichasus.py')
    assert orig_prep['sha256']==s5a_alignment['preprocessing_sha256']
    historical_prep=Path(a.cfg['preprocessing_run'])
    assert (historical_prep/'preprocess-stride5.exit').read_text().strip()=='0'
    assert (a.hist/'suite.exit').read_text().strip()=='0'
    call=(historical_prep/'preprocess_stride.sh').read_text()
    assert '--compensate-global-sto' in call
    data_files={f.name:{**fingerprint(f),'shape':list(arr.shape),'dtype':str(arr.dtype)}
               for f,arr in [(a.data/'H.npy',a.csi),(a.data/'timestamps.npy',a.time),(a.data/'UE_pos.npy',a.xyz),
                             (a.data/'AP_pos.npy',a.ap3),(a.data/'bounding_boxes_APs.npy',a.box)]}
    assert len(a.time)==16681 and np.all(np.diff(a.time)>=0)
    write_json(a.out/'input_manifest.json',
               dict(legacy_base_commit=(a.hist/'source/base-commit.txt').read_text().strip(),
                    historical_files={key:fingerprint(p) for key,p in
                                      [('main',a.hist_main),('config_generator',a.hist/'run.py'),
                                       ('train_log',a.hist_root/'train.log'),('parameter_pickle',a.hist_p),
                                       ('test_prediction',a.hist_xy_file),('weights',a.hist_w)]},
                    original_utils=source_old, s5b_legacy_utils=source_new,
                    s5b_sources={f:fingerprint(a.s5b/f) for f in ['packed_training.py','train_s5b.py','run_s5b.py','config.json']},
                    preprocessing_source=orig_prep,preprocessing_invocation=fingerprint(historical_prep/'preprocess_stride.sh'),
                    original_preprocessing_log=fingerprint(historical_prep/'preprocess-stride5.log'),
                    raw_size_mtimes={p.name:dict(bytes=p.stat().st_size,mtime_epoch=p.stat().st_mtime)
                                     for p in sorted(a.raw.glob('dichasus-cf0[234].tfrecords'))},
                    data_files=data_files,prediction_device=str(a.device),torch_version=str(torch.__version__),
                    train_indices_sha256=hashlib.sha256(a.train.tobytes()).hexdigest(),
                    test_indices_sha256=hashlib.sha256(a.test.tobytes()).hexdigest(),
                    test_indices_same_order=True,train_indices_same_order=True,timestamps_equal=True,
                    features_exact_equal=True,copy_utils_exact_equal=True,
                    snapshot=[10],formal_seeds=a.seeds))
    dest=a.out/'historical_seed10'
    dest.mkdir(exist_ok=True)
    for path in (a.hist_main,a.hist_w,a.hist_p,a.hist_xy_file,a.hist_root/'verified_metrics.json',
                 a.hist_root/'train.log',a.hist/'run.py',a.hist/'suite.log',a.hist/'source/base-commit.txt',
                 historical_prep/'preprocess_stride.sh',historical_prep/'preprocess-stride5.log',
                 historical_prep/'raw-md5.txt'):
        shutil.copy2(path,dest/path.name)
    print('Verified original and S5B data, split order, parameters and source snapshots.',flush=True)


def configure_pairs(power, threshold, margin):
    qualified=power>threshold
    near=qualified[:,:,None] & qualified[:,None,:] & (power[:,:,None]-power[:,None,:]>margin)
    return qualified,near


def geometry_statistics(a):
    from utils.loss_helpers import count_wrong_triplets
    n=len(a.csi)
    def power(arr):
        return 20*np.log10(np.linalg.norm(arr.reshape(len(arr),4,8*13),ord=2,axis=-1))
    a.power=power(a.csi)
    old_power=power(a.csi[a.train].astype(np.complex64))
    np.testing.assert_array_equal(a.power[a.train],old_power)
    a.qual,a.pairs=configure_pairs(a.power,15,3)
    old_qual=np.zeros((len(a.train),4),dtype=bool)
    old_pairs=np.zeros((len(a.train),4,4),dtype=bool)
    for u,row in enumerate(old_power):
        valid=np.flatnonzero(row>15)
        old_qual[u,valid]=True
        first,second=np.where(row[valid,None]-row[valid][None,:]>3)
        old_pairs[u,valid[first],valid[second]]=True
    np.testing.assert_array_equal(a.qual[a.train],old_qual)
    np.testing.assert_array_equal(a.pairs[a.train],old_pairs)
    a.use_box=a.qual.any(axis=1)
    a.strongest=np.argmax(a.power,axis=1)
    a.sel_boxes=a.box[a.strongest]
    dist=np.linalg.norm(a.xy[:,None,:]-a.ap[None],axis=-1)
    a.delta=dist[:,:,None]-dist[:,None,:]
    wrong,num=count_wrong_triplets(old_power,a.xy[a.train],a.ap,3,15)
    np.testing.assert_array_equal(num,old_pairs.sum(axis=(1,2)))
    np.testing.assert_array_equal(wrong,(old_pairs & (a.delta[a.train]>0)).sum(axis=(1,2)))
    norm_power=20*np.log10(np.linalg.norm(a.x_all.numpy().reshape(n,4,8*13),axis=-1))
    assert not (norm_power>15).any()
    masks=[('all',np.arange(n)),('historical_and_s5b_formal_train',a.train),
           ('s5b_validation_before_refit',a.s5b_split['validation']),('historical_and_s5b_test',a.test)]
    file=a.s5b_split['file_number']
    masks.extend((f'cf{k:02}',np.flatnonzero(file==k)) for k in (2,3,4))
    rows=[]
    powers=[]
    direction=[]
    in_box=(a.xy[:,None,:]>=a.box[None,:,0,:]).all(axis=-1)&(a.xy[:,None,:]<=a.box[None,:,1,:]).all(axis=-1)
    a.true_in_sel=in_box[np.arange(n),a.strongest]
    for tag,i in masks:
        q,num_sel=a.qual[i].sum(1),a.pairs[i].sum((1,2))
        numerators=int((a.pairs[i] & (a.delta[i]>0)).sum())
        qhist=np.bincount(q,minlength=5)
        have_box=a.use_box[i]
        qual_box_ids=a.strongest[i][have_box]
        rows.append(dict(scope=tag,records=len(i),power_db_threshold=15,margin_db=3,qualified_ap_mean=float(q.mean()),
                         **{f'los_ap_{k}_count':int(qhist[k]) for k in range(5)},
                         **{f'los_ap_{k}_fraction':float(qhist[k]/len(i)) for k in range(5)},
                         valid_pairs=int(num_sel.sum()),mean_pairs=float(num_sel.mean()),has_pair_fraction=float((num_sel>0).mean()),
                         wrong_pairs=numerators,wrong_pair_fraction=float(numerators/num_sel.sum()),
                         below_0p5m_margin_fraction=float((a.pairs[i] & (a.delta[i]>-.5)).sum()/num_sel.sum()),
                         has_box_count=int(have_box.sum()),has_box_fraction=float(have_box.mean()),
                         strongest_box_AC=int(np.isin(qual_box_ids,[0,2]).sum()),
                         strongest_box_BD=int(np.isin(qual_box_ids,[1,3]).sum()),
                         gt_inside_selected_box_fraction=float(a.true_in_sel[i][have_box].mean()),
                         gt_in_both_distinct_boxes_fraction=float((in_box[i,0]&in_box[i,1]).mean())))
        for k in range(4):
            p=a.power[i,k]
            powers.append(dict(scope=tag,ap='ABCD'[k],records=len(p),min_db=float(p.min()),mean_db=float(p.mean()),
                               sd_db=float(p.std()),**{f'p{pct}_db':float(np.percentile(p,pct)) for pct in (1,5,25,50,75,95,99)},
                               max_db=float(p.max()),fraction_above_15db=float((p>15).mean())))
        for near in range(4):
            for far in range(4):
                if near!=far:
                    valid=a.pairs[i,near,far];count=int(valid.sum())
                    direction.append(dict(scope=tag,near='ABCD'[near],far='ABCD'[far],count=count,
                                          wrong=int((valid & (a.delta[i,near,far]>0)).sum()),
                                          wrong_fraction=float((a.delta[i,near,far][valid]>0).mean()) if count else None))
    write_csv(a.out/'constraint_coverage.csv',rows)
    write_csv(a.out/'ap_power_distribution.csv',powers)
    write_csv(a.out/'directed_ap_pairs.csv',direction)
    train_check=[]
    for threshold,margin in [(14,3),(15,0),(15,3),(15,6),(16,3)]:
        q,p=configure_pairs(a.power[a.train],threshold,margin)
        train_check.append(dict(split='original_train_descriptive_only',threshold_db=threshold,margin_db=margin,
                                n=len(q),accepted_AP_fraction=float(q.mean()),has_box_fraction=float(q.any(axis=1).mean()),
                                mean_pairs=float(p.sum()/len(q)),wrong_pair_fraction=float((p&(a.delta[a.train]>0)).sum()/p.sum())))
    write_csv(a.out/'train_geometry_sensitivity.csv',train_check)
    write_json(a.out/'constraint_parity.json',dict(train_rows=len(a.train),legacy_power_vs_s5b_max_abs_db=exact_difference(old_power,a.power[a.train]),
                                                   eligible_ap_bit_mismatches=int((old_qual!=a.qual[a.train]).sum()),
                                                   directed_pair_bit_mismatches=int((old_pairs!=a.pairs[a.train]).sum()),
                                                   original_source_pair_diagnostic_identical=True,
                                                   strongest_box_eligibility_mismatches=int((old_qual.any(1)!=a.use_box[a.train]).sum()),
                                                   strongest_box_id_mismatches=int((np.argmax(old_power,axis=1)!=a.strongest[a.train]).sum()),
                                                   max_power_if_network_normalized_db=float(norm_power.max()),
                                                   normalized_AP_observations_over_15_db=int((norm_power>15).sum())))
    np.savez_compressed(a.out/'geometry_observations.npz',power_db=a.power,valid_ap=a.qual,valid_pairs=a.pairs,
                        selected_box_ap=a.strongest,uses_box=a.use_box,ap_xy=a.ap,box_xy=a.box,
                        file_number=file,raw_index=a.s5b_split['raw_index'],time_s=a.time,train_index=a.train,test_index=a.test)
    print('Checked power, directed AP pairs and strongest-AP boxes row by row.',flush=True)


def fit_transforms(x,y):
    """Fit on training XY only. Reflections are explicit and used for diagnosis."""
    x,y=x.astype(np.float64),y.astype(np.float64)
    x_mu,y_mu=x.mean(0),y.mean(0)
    cx,cy=x-x_mu,y-y_mu
    cov=cx.T@cy
    u,sv,vt=np.linalg.svd(cov)
    free=u@vt
    proper=u@np.diag([1.,np.linalg.det(free)])@vt
    out={'raw':(np.eye(2),np.zeros(2))}
    for name,mat in [('rigid_SO2',proper),('rigid_O2',free)]:
        out[name]=(mat,y_mu-x_mu@mat)
    for name,mat in [('similarity_SO2',proper),('similarity_O2',free)]:
        scale=max(0.,float(np.sum((cx@mat)*cy)/np.sum(cx**2)))
        out[name]=(scale*mat,y_mu-x_mu@(scale*mat))
    affine=np.linalg.lstsq(np.column_stack((x,np.ones(len(x)))),y,rcond=None)[0]
    out['affine']=(affine[:2],affine[2])
    ratio=sv[-1]/sv[0] if sv[0] else 0.
    sign=int(np.sign(np.linalg.det(cov))) if ratio>1e-8 else 0
    return out,dict(det_cross_cov=float(np.linalg.det(cov)),sv_ratio=float(ratio),handedness=sign,
                    rigid_det=float(np.linalg.det(free)),affine_det=float(np.linalg.det(affine[:2])),
                    proper_angle_deg=float(np.degrees(np.arctan2(proper[0,1],proper[0,0]))) if sign==1 else None)


def distances_summary(pred, truth):
    errors=np.linalg.norm(pred-truth,axis=-1)
    return dict(MDE=float(errors.mean()),P95=float(np.percentile(errors,95)),RMSE=float(np.sqrt((errors**2).mean())),
                median_m=float(np.median(errors)))


def neighbors(x):
    ids=cKDTree(x).query(x,k=11)[1]
    return np.stack([v[v!=i][:10] for i,v in enumerate(ids)])


def geometry_values(a,ix,xy):
    valid=a.pairs[ix]
    ap_dist=np.linalg.norm(xy[:,None,:]-a.ap[None,:,:],axis=-1)
    gap=ap_dist[:,:,None]-ap_dist[:,None,:]
    box=a.sel_boxes[ix];use=a.use_box[ix]
    out=np.maximum(box[:,0,:]-xy,xy-box[:,1,:]).clip(min=0)
    return dict(pair_mismatched_fraction=float((gap[valid]>0).mean()),L_bilat=float(np.maximum(gap[valid]+.5,0).mean()),
                box_outside_fraction=float((out[use]>0).any(axis=1).mean()),L_box=float(np.square(out[use]).sum(1).mean()))


def load_network(a,checkpoint,initial_seed=None):
    from utils.nn_models import FCNet
    if initial_seed is not None:
        torch.manual_seed(initial_seed)
    m=FCNet(416,(416,208,104,52,26),2).to(a.device)
    if checkpoint is not None:
        m.load_state_dict(torch.load(checkpoint,map_location=a.device,weights_only=True))
    return m.eval()


def infer_and_diagnose(a):
    from utils.cc_helpers import evaluate_cc
    from utils.nn_models import predict
    test_knn=neighbors(a.xy[a.test])
    alignment,structure,geometry,replays,predictions=[],[],[],[],[]
    per_seed={}
    with (a.s5b/'run01/per_seed_scores.csv').open(encoding='utf-8',newline='') as stream:
        for row in csv.DictReader(stream):
            if row['method']=='P2':
                per_seed[int(row['seed'])]=row
    with (a.s5b/'run01/orientation_diagnostic.csv').open(encoding='utf-8',newline='') as stream:
        old_hand={int(r['seed']):r['orientation'] for r in csv.DictReader(stream) if r['method']=='P2'}
    for cohort,seed,w in a.labels():
        net=load_network(a,w)
        model=SimpleNamespace(device=a.device,network=net,par=a.train_par)
        xy_train=predict(model,a.x_all[a.train]).numpy()
        replay=predict(model,a.x_all[a.test]).numpy()
        if cohort=='historical':
            xy_test=a.hist_xy['coordinates']
        else:
            saved=read_npz(a.formal/f'seed{seed}'/'prediction.npz')
            result=read_npz(a.formal/f'seed{seed}'/'test_base.npz')
            np.testing.assert_array_equal(a.test,saved['index'])
            np.testing.assert_array_equal(a.test,result['stride5_index'])
            np.testing.assert_array_equal(a.xy[a.test],result['true_xy'])
            np.testing.assert_array_equal(saved['xy'],result['predicted_xy'])
            xy_test=saved['xy']
        np.testing.assert_allclose(replay,xy_test,atol=1e-4,rtol=1e-5)
        replay_stats=dict(cohort=cohort,seed=seed,rows=len(xy_test),sha256=fingerprint(w)['sha256'],
                          exact_replay=bool(np.array_equal(replay,xy_test)),max_abs_m=exact_difference(replay,xy_test))
        replays.append(replay_stats)
        fits,metrics=fit_transforms(xy_train,a.xy[a.train])
        _,test_mirror=fit_transforms(xy_test,a.xy[a.test])
        assert metrics['handedness']==test_mirror['handedness']!=0
        if cohort=='S5B':
            assert ('reflected' if metrics['handedness']<0 else 'same')==old_hand[seed]
        for key,(mat,shift) in fits.items():
            for split,ix,xy in [('train',a.train,xy_train),('test',a.test,xy_test)]:
                y=xy if key=='raw' else xy@mat+shift
                alignment.append(dict(cohort=cohort,seed=seed,fit_source='none' if key=='raw' else 'original_train',
                                      frame=key,split=split,records=len(ix),**distances_summary(y,a.xy[ix])))
                if key in ('raw','rigid_O2','similarity_O2'):
                    geometry.append(dict(cohort=cohort,seed=seed,frame=key,split=split,**geometry_values(a,ix,y)))
        tw,ct=evaluate_cc(a.xy[a.test],xy_test,'TW-CT')
        ks,rd=evaluate_cc(a.xy[a.test],xy_test,'KS-RD')
        knn=float((test_knn[:,:,None]==neighbors(xy_test)[:,None,:]).any(axis=-1).mean())
        direct=distances_summary(xy_test,a.xy[a.test])
        if cohort=='S5B':
            for name,v in [('TW',tw),('CT',ct),('KS',ks),('RD',rd),('KNN10',knn),('MDE',direct['MDE']),('P95',direct['P95'])]:
                np.testing.assert_allclose(float(per_seed[seed][name]),v,atol=2e-6)
        else:
            for name,v in [('TW',tw),('CT',ct),('KS',ks),('RD',rd),('mean_m',direct['MDE']),('p95_m',direct['P95'])]:
                np.testing.assert_allclose(a.hist_metrics['metrics'][name],v,atol=2e-6)
        structure.append(dict(cohort=cohort,seed=seed,TW=float(tw),CT=float(ct),KS=float(ks),RD=float(rd),KNN10=knn,**direct,
                              raw_train_MDE=distances_summary(xy_train,a.xy[a.train])['MDE'],
                              raw_train_P95=distances_summary(xy_train,a.xy[a.train])['P95'],
                              train_test_mde_gap_m=direct['MDE']-distances_summary(xy_train,a.xy[a.train])['MDE'],
                              **metrics,test_det_cross_cov=test_mirror['det_cross_cov'],test_sv_ratio=test_mirror['sv_ratio'],
                              test_handedness=test_mirror['handedness']))
        predictions.append((xy_train,xy_test,np.stack([x[0] for x in fits.values()]),np.stack([x[1] for x in fits.values()])))
        print(f'{cohort} seed {seed}: raw test MDE {direct["MDE"]:.3f}, handedness {metrics["handedness"]:+d}',flush=True)
    write_csv(a.out/'checkpoint_replay.csv',replays)
    write_csv(a.out/'seed_structure_and_mirror.csv',structure)
    write_csv(a.out/'seed_alignment_errors.csv',alignment)
    write_csv(a.out/'geometry_at_predictions.csv',geometry)
    mirrored={r['seed'] for r in structure if r['cohort']=='S5B' and r['handedness']<0}
    groups=[('historical_seed10',lambda r:r['cohort']=='historical'),
            ('s5b_seed10',lambda r:r['cohort']=='S5B' and r['seed']==10),
            ('s5b_all',lambda r:r['cohort']=='S5B'),
            ('s5b_mirrored',lambda r:r['cohort']=='S5B' and r['seed'] in mirrored)]
    summary=[]
    for tag,mask in groups:
        for split in ('train','test'):
            for frame in fits:
                group=[r for r in alignment if mask(r) and r['split']==split and r['frame']==frame]
                summary.append(dict(cohort=tag,split=split,frame=frame,seeds=len(group),
                                    **{f'{k}_{stat}':func([r[k] for r in group]) for k in ('MDE','P95','RMSE','median_m')
                                       for stat,func in [('mean',lambda x:float(np.mean(x))),
                                                         ('sd',lambda x:float(np.std(x,ddof=1)) if len(x)>1 else None)]}))
    write_csv(a.out/'alignment_summary.csv',summary)
    np.savez_compressed(a.out/'checkpoint_xy.npz',cohort=[p[0] for p in a.labels()],seed=[p[1] for p in a.labels()],
                        train_prediction=np.stack([r[0] for r in predictions]),test_prediction=np.stack([r[1] for r in predictions]),
                        train_index=a.train,test_index=a.test,true_xy=a.xy,frame=list(fits),
                        fitted_on_train_matrix=np.stack([r[2] for r in predictions]),fitted_on_train_shift=np.stack([r[3] for r in predictions]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path('config.json'))
    args=p.parse_args()
    a=SavedInputs(read_json(args.config))
    source_and_data_check(a)
    geometry_statistics(a)
    infer_and_diagnose(a)


if __name__=='__main__':
    main()
