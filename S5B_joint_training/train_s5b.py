"""Train the original FCNet with the original triplet sampler and optional direction residuals."""

import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.functional import triplet_margin_loss

sys.path.insert(0, str(Path(__file__).resolve().parent / 'legacy'))
from utils.cc_helpers import FeatureExtractor
from utils.loss_helpers import bb_loss, get_pos_neg_edges, get_triplet_batch
from utils.nn_models import TripletModel, predict
from utils.parameter import Parameter

from direction import DirectionLoss, quality_weights


@dataclass(frozen=True)
class Treatment:
    base: str = 'B1'
    direction: str = 'none'
    quality: str = 'Q0'
    lambda_h: float = 0.
    lambda_v: float = 0.

    def key(self):
        return f'{self.base}-{self.direction}-{self.quality}-h{self.lambda_h:g}-v{self.lambda_v:g}'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(path.suffix + '.partial')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def model_params(cfg, ap, treatment, epochs):
    p = Parameter(ap)
    p2 = cfg['p2']
    is_p2 = treatment.base == 'P2'
    p.set_training_params(
        learning_type='Triplet', W=13, in_features=416, hidden_features=(416, 208, 104, 52, 26),
        out_features=2, Tc=cfg['tc_s'], Tf=np.inf, M_t=cfg['triplet_margin'], num_triplets_per_anchor=1,
        P_thresh=p2['power_min_db'], M_p=p2['margin_db'], M_b=p2['bilateration_margin'],
        lambda_b=p2['lambda_b'] if is_p2 else 0, lambda_box=p2['lambda_box'] if is_p2 else 0,
        bb_src='ap', box_mode=1, lr=cfg['lr'], use_scheduler=1, scheduler_param=cfg['step_lr_period'],
        num_epochs=epochs, batch_size=cfg['batch_size'], epoch_L1_on=0,
    )
    return p


class Data:
    def __init__(self, cfg, root):
        self.cfg, self.root = cfg, root
        self.device = torch.device('cuda:0')
        if not torch.cuda.is_available():
            raise RuntimeError('S5-B requires the server GPU used by the original runs.')

        dataset = Path(cfg['data_dir'])
        s5a = Path(cfg['s5a_dir'])
        self.obs = obs = read_npz(s5a/'run01/observations.npz')
        reference = read_npz(s5a/'run01/truth_eval.npz')
        h = np.load(dataset/'H.npy')
        self.ap = np.load(dataset/'AP_pos.npy')[:, :2].astype(np.float32)
        self.timestamp = np.load(dataset/'timestamps.npy')
        self.box = torch.from_numpy(np.load(dataset/'bounding_boxes_APs.npy').astype(np.float32)).to(self.device)
        self.gt = np.load(dataset/'UE_pos.npy')[:, :2].astype(np.float32)
        count = len(h)
        np.testing.assert_equal(h.shape, (16681, 32, 13))
        np.testing.assert_equal(h.dtype, np.dtype('complex64'))
        np.testing.assert_array_equal(obs['stride5_index'], np.arange(count))
        np.testing.assert_array_equal(obs['stride5_index'], reference['stride5_index'])
        np.testing.assert_array_equal(self.timestamp, obs['timestamp_s'])
        split = obs['stride5_s3_split']
        rng = np.random.RandomState(cfg['split_seed'])
        self.test = rng.choice(count, round(count * .2), False)
        self.fit_full = np.flatnonzero(split != 2)
        self.fit_scan = np.flatnonzero(split == 0)
        self.val = np.flatnonzero(split == 1)
        np.testing.assert_array_equal(np.sort(self.test), np.flatnonzero(split == 2))
        np.testing.assert_equal([len(self.fit_scan), len(self.val), len(self.test)], [10676, 2669, 3336])
        legacy = Path(cfg['legacy_dir'])
        p2_run = legacy/'results/p1p2-stride5-20261209-172746-GVwjcV/p2'
        p2_meta = read_json(p2_run/'verified_metrics.json')
        self.p2_reference = next((p2_run/'evaluation').glob('*/test_chart.npz'))
        with np.load(self.p2_reference, allow_pickle=False) as chart:
            np.testing.assert_array_equal(self.test, chart['sample_indices'])
        assert p2_meta['lambda_b']==p2_meta['lambda_box']==1 and p2_meta['epoch_Lt_on']==0
        assert p2_meta['epochs']==cfg['epochs'] and p2_meta['batch_size']==cfg['batch_size']
        assert p2_meta['learning_rate']==cfg['lr']

        transform = np.asarray(read_json(s5a/'run01/alignment.json')['legacy_rotation'])
        geo = read_json(s5a/'geometry_s1_snapshot.json')
        self.bounds = np.asarray(read_json(s5a/'run01/grid_definition.json')['grid_bounds_m'])
        self.rotation = transform
        centers = np.asarray([a['center_m'] for a in geo['aps']])
        centers[:, :2] = centers[:, :2] @ transform
        axes = np.asarray([[a['right'],a['up']] for a in geo['aps']])
        axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
        axes[..., :2] = axes[..., :2] @ transform
        np.testing.assert_allclose(centers[:, :2], self.ap, atol=1e-6)
        np.testing.assert_allclose(reference['ue_xyz_m'][:, :2] @ transform, self.gt, atol=1e-6)
        signed = np.r_[np.arange(-64, 0), np.arange(1, 65)]
        np.testing.assert_array_equal(obs['signed_bins'], signed)
        wave = 2 * np.pi * geo['carrier_hz'] / 299792458.
        spacing = wave * np.asarray([a['spacing_m'] for a in geo['aps']])
        self.geometry = DirectionLoss(centers, axes, spacing, cfg['height_m']).to(self.device)
        self.targets = {kind: torch.as_tensor(np.stack([obs[field] for field in fields], axis=-1),
                                              dtype=torch.float32, device=self.device)
                        for kind, fields in [('cos', ('q_h', 'q_v')), ('phase', ('phase_h', 'phase_v'))]}
        for t in self.targets.values():
            assert torch.isfinite(t).all()
        self.weights_np = quality_weights(obs, cfg['q5'])
        self.weights = {q: torch.from_numpy(w).to(self.device) for q, w in self.weights_np.items()}
        power = 20 * np.log10(np.linalg.norm(h.reshape(count, 4, -1), ord=2, axis=-1))
        self.power = power
        self.x_cpu = FeatureExtractor('abs').feature_extract(torch.from_numpy(h), 4)
        assert self.x_cpu.shape == (count, 416) and torch.isfinite(self.x_cpu).all()
        self.x = self.x_cpu.to(self.device)
        self.sets = {'scan': self.prepare(self.fit_scan), 'formal': self.prepare(self.fit_full)}
        v_edges = get_pos_neg_edges(self.timestamp[self.val].astype(np.float32), cfg['tc_s'], np.inf, [0])
        np.random.seed(3810)
        self.val_triplets = get_triplet_batch(*v_edges, 1)
        self.val_phase_weights = self.weights['Q1'][self.val].clone()
        self.val_phase_weights[(self.val_phase_weights[:, :, 0] > 0).sum(dim=1) < 2] = 0
        self.root.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(root/'split_indices.npz', train=self.fit_scan, validation=self.val,
                            original_train=self.fit_full, test=self.test, stride5_index=obs['stride5_index'],
                            raw_index=obs['raw_index'], file_number=obs['file_number'], timestamp_s=obs['timestamp_s'],
                            validation_triplets=self.val[self.val_triplets])
        provenance = {
            'counts': [len(self.fit_scan), len(self.val), len(self.test)],
            'fit_steps': {key: int(np.ceil(len(s.edges[0])/cfg['batch_size'])) for key,s in self.sets.items()},
            'crosscheck': 'exact sample keys against S5-A, exact original P2 test order, CSI feature shape and fixed deployment rotation',
            'legacy_source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in sorted((Path(__file__).parent/'legacy/utils').glob('*.py'))},
            'pytorch': str(torch.__version__), 'gpu': torch.cuda.get_device_name(),
            'dataset': str(dataset), 'test_index_sha256': hashlib.sha256(self.test.tobytes()).hexdigest(),
        }
        write_json(root/'alignment_s5b.json', provenance)
        print(json.dumps(provenance), flush=True)
        rows = []
        for label, ix in [('train',self.fit_scan), ('validation',self.val), ('test',self.test), ('original_train',self.fit_full)]:
            for q, w in self.weights_np.items():
                for a, axis in enumerate(('H','V')):
                    values = w[ix, :, a]
                    rows.append(dict(split=label, quality=q, axis=axis, records=len(ix),
                                     sum_weights=float(values.sum(dtype=np.float64)), mean_weight=float(values.mean()),
                                     effective_observations=float(values.sum(dtype=np.float64)**2 / np.square(values).sum(dtype=np.float64)),
                                     ap_coverage=float((values>0).mean()), record_coverage=float((values>0).any(axis=1).mean()),
                                     weight_ge_half_ap_coverage=float((values>=.5).mean())))
        write_csv(root/'quality_coverage.csv', rows)

    def prepare(self, indices):
        p2 = self.cfg['p2']
        p = self.power[indices]
        allowed = p > p2['power_min_db']
        nearby = allowed[:, :, None] & allowed[:, None, :] & (p[:, :, None]-p[:, None, :] > p2['margin_db'])
        pairs = np.argsort(~nearby.reshape(-1, 16), axis=1, kind='stable')
        return SimpleNamespace(index=indices, x=self.x[indices],
                               edges=get_pos_neg_edges(self.timestamp[indices].astype(np.float32), self.cfg['tc_s'], np.inf, [0]),
                               pair_count=nearby.sum(axis=(1,2)), pairs=pairs, box_index=np.argmax(p,axis=1),
                               use_box=allowed.any(axis=1), q={k:v[indices] for k,v in self.targets.items()},
                               w={k:v[indices] for k,v in self.weights.items()})

    def validation(self, prediction, *, coordinates=True):
        if not np.isfinite(prediction).all():
            return dict(val_triplet=None, val_phase_h_2ap=None, val_mde_m=None, val_p95_m=None)
        with torch.no_grad():
            values = torch.from_numpy(prediction).to(self.device)
            a, p, n = self.val_triplets.T
            temporal = triplet_margin_loss(values[a], values[p], values[n], margin=self.cfg['triplet_margin'])
            phase, _ = self.geometry(values, self.targets['phase'][self.val], self.val_phase_weights, phase=True)
        metrics = dict(val_triplet=float(temporal), val_phase_h_2ap=float(phase), val_mde_m=None, val_p95_m=None)
        if coordinates:
            dist = np.linalg.norm(prediction-self.gt[self.val], axis=1)
            metrics.update(val_mde_m=float(dist.mean()), val_p95_m=float(np.percentile(dist, 95)))
        return metrics


LOG_TERMS = ('total','triplet','bilateration','box','h','v')


def train(data, treatment, seed, stage, path, *, epochs=None):
    cfg = data.cfg
    epochs = cfg['epochs'] if epochs is None else epochs
    path.mkdir(parents=True, exist_ok=True)
    status = path/'train_status.json'
    if status.exists():
        return read_json(status)
    torch.manual_seed(seed)
    np.random.seed(cfg['split_seed'])
    np.testing.assert_array_equal(np.random.choice(len(data.gt), len(data.test), False), data.test)
    model = TripletModel(data.device, model_params(cfg, data.ap, treatment, epochs))
    fit = data.sets[stage]
    anchors, pos_edges, neg_edges = fit.edges
    loader = torch.utils.data.DataLoader(torch.arange(len(anchors)), batch_size=cfg['batch_size'], shuffle=True)
    ap_t = torch.as_tensor(data.ap, device=data.device)
    losses, gradients = [], []
    start = time.monotonic()
    model.network.train()
    sample_hash = hashlib.sha256()
    for epoch in range(epochs):
        running = torch.zeros(6, device=data.device)
        for step, anchor_ids in enumerate(loader):
            t = get_triplet_batch(anchors[anchor_ids], pos_edges[anchor_ids], neg_edges[anchor_ids], 1)
            if epoch==0:
                sample_hash.update(t.tobytes())
            subset, rev = np.unique(t, return_inverse=True)
            model.network.zero_grad()
            xy = model.network(fit.x[subset])
            a, p, n = torch.as_tensor(rev.reshape(-1,3).T, device=data.device)
            triplet = triplet_margin_loss(xy[a], xy[p], xy[n], margin=cfg['triplet_margin'])
            zero = xy.new_zeros(())
            bilateral, box, horizontal, vertical = zero, zero, zero, zero
            if treatment.base == 'P2':
                pairs = fit.pairs[subset]
                sy, pid = np.nonzero(np.arange(16)[None,:] < fit.pair_count[subset,None])
                if len(sy):
                    choices = pairs[sy, pid]
                    bilateral = triplet_margin_loss(xy[sy], ap_t[choices//4], ap_t[choices%4], margin=cfg['p2']['bilateration_margin'])
                ib = fit.use_box[subset]
                if ib.any():
                    box = bb_loss(xy[ib], data.box[fit.box_index[subset[ib]]])
            if treatment.direction != 'none':
                weights = fit.w[treatment.quality][subset]
                if treatment.lambda_v == 0:
                    weights[:, :, 1] = 0
                horizontal, vertical = data.geometry(xy, fit.q[treatment.direction][subset], weights,
                                                      phase=treatment.direction=='phase')
            total = triplet + model.par.lambda_b * bilateral + model.par.lambda_box * box + treatment.lambda_h * horizontal + treatment.lambda_v * vertical
            if (epoch == 0 and step < 3) or (step == 0 and epoch in (24,49,74,99)):
                terms = [total, triplet, bilateral, box, horizontal, vertical]
                vals = [float(t.detach()) for t in terms]
                params = tuple(model.network.parameters())
                magnitudes = []
                for t_i in terms:
                    if t_i.requires_grad:
                        g = torch.autograd.grad(t_i, params, retain_graph=True)
                        magnitudes.append(float(torch.stack([v.detach().square().sum() for v in g]).sum().sqrt()))
                    else:
                        magnitudes.append(0.)
                gradients.append(dict(epoch=epoch+1, batch=step+1, **dict(zip(LOG_TERMS, vals)),
                                      **dict(zip((f'grad_{name}' for name in LOG_TERMS), magnitudes))))
            total.backward()
            model.optimizer.step()
            running += torch.stack([total,triplet,bilateral,box,horizontal,vertical]).detach()
        row = dict(epoch=epoch+1, steps=len(loader), lr=model.optimizer.param_groups[0]['lr'],
                   **dict(zip(LOG_TERMS, (running/len(loader)).tolist())))
        losses.append(row)
        model.scheduler.step()
        if not np.isfinite(row['total']):
            break
    write_csv(path/'loss.csv', losses)
    write_csv(path/'gradients.csv', gradients)
    weights_path=path/'model.pth'
    tmp=weights_path.with_suffix('.partial')
    torch.save(model.network.state_dict(),tmp)
    tmp.replace(weights_path)
    refs = fit.index[np.random.choice(len(fit.index), cfg['ref_count_b2'], replace=False)]
    info = dict(**asdict(treatment), seed=seed, stage=stage, epochs_completed=len(losses), steps=len(loader),
                nonfinite=not bool(np.isfinite(losses[-1]['total'])), seconds=round(time.monotonic()-start,3),
                b2_reference_indices=refs.tolist(), epoch1_triplets_sha256=sample_hash.hexdigest())
    write_json(status, info)
    print(f'{stage} {treatment.key()} seed{seed} {info["epochs_completed"]} epochs in {info["seconds"]:.1f}s', flush=True)
    return info


def load_model(data, path):
    status = read_json(path/'train_status.json')
    model = TripletModel(data.device, model_params(data.cfg, data.ap, Treatment(base=status['base']), data.cfg['epochs']))
    model.network.load_state_dict(torch.load(path/'model.pth', map_location=data.device, weights_only=True))
    return model


def inference(data, model, indices):
    # Match the original evaluation batch size and float precision.
    return predict(model, data.x_cpu[indices]).numpy()


def affine_b2(raw, reference_pred, reference_true):
    def pad(x):
        return np.hstack([x, np.ones((len(x), 1))])
    transform = np.linalg.lstsq(pad(reference_pred), pad(reference_true), rcond=None)[0]
    return (pad(raw) @ transform)[:, :2], transform
