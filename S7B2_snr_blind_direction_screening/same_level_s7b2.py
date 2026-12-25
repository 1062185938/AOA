"""Apply the globally locked CSI policies to each homogeneous Local condition."""

import argparse
from pathlib import Path

import numpy as np

from prepare_s7b2 import BASE, HERE, KEYS, S6C, S7A, S7B1, csv_write, read_json, read_npz, write_json
from train_s7b2 import Data, Experiment, Treatment, csv_rows


def apply_frozen(sub, pair, specs):
    product = sub*pair
    context = np.median(sub, axis=-1)
    result = {}
    for name, p in specs.items():
        if p['family'] in ('D2-U2','Uniform'):
            result[name] = (sub>=p['R_sub']) & (pair>=p['R_pair'])
        elif p['family']=='Top50':
            result[name] = product >= p['global_score_cutoff']
        else:
            assert p['family'] in ('Adaptive','Adaptive-Floor')
            b = np.digitize(context,p['context_boundaries'])
            lower = np.array(p['conditional_score_cutoffs'],dtype=product.dtype)[b,None]
            result[name] = (product>=lower) & (product>=p.get('global_score_floor',0))
    return result


class Matched(Experiment):
    def __init__(self):
        self.cfg = cfg = read_json(HERE/'config.json')
        self.states = cfg['levels']
        cfg['conditions'] = self.states
        parent = HERE/cfg['output']
        self.root = root = parent/'homogeneous'
        root.mkdir(exist_ok=True)
        self.params = read_json(parent/'candidate_parameters.json')
        decision = read_json(parent/'selection.json')
        assert not decision['test_used']
        self.choices = decision['selected']
        self.names = list(self.choices.values())
        self.original = read_json(S7B1/'formal_protocol.json')
        self.feature_paths = read_json(S6C/'preparation.json')['feature_paths']
        base = read_json(BASE/'config.json')
        for k in ('legacy_dir','s5a_dir','data_dir'):
            base[k] = str((BASE/base[k]).resolve())
        self.data = Data(base,root)
        self.template = Treatment(**read_json(BASE/'run01/selected_plan.json')['methods']['D2'])
        src = read_npz(S6C/'inputs/direction_observations.npz')
        self.split = read_npz(root/'split_indices.npz')
        prior = read_npz(S7B1/'observation_masks.npz')
        for k in KEYS:
            np.testing.assert_array_equal(self.split[k],src[k])
            np.testing.assert_array_equal(self.split[k],prior[k])
        ii = [list(src['conditions']).index(s) for s in self.states]
        self.obs = dict(q_h=src['q_h'][ii],**{k:src[k] for k in KEYS})
        blind = {k:self.params[k] for k in self.names if k!='S7A-SNR-Ref'}
        mixed = read_npz(parent/'inputs/direction_observations.npz')
        check = apply_frozen(mixed['mean_r_sub'],mixed['r_pair'],blind)
        old = read_npz(parent/'masks.npz')
        for name, fresh in check.items():
            np.testing.assert_array_equal(fresh,old['masks'][:,list(old['candidates']).index(name)])
        sub,pair = src['mean_r_sub'][ii],src['r_pair'][ii]
        selected = apply_frozen(sub,pair,blind)
        oracle = self.params['S7A-SNR-Ref']['mapping']
        selected['S7A-SNR-Ref'] = np.stack([(sub[i]>=oracle[s][0])&(pair[i]>=oracle[s][1]) for i,s in enumerate(self.states)])
        self.masks = {s:{k:v[i] for k,v in selected.items()} for i,s in enumerate(self.states)}
        self.archive = {}
        history = {}
        for stage,table in [('scan','pilot_validation'),('formal','per_seed_metrics')]:
            for row in csv_rows(S7B1/f'{table}.csv'):
                history[stage,row['state'],row['method'],int(row['seed'])] = Path(row['prediction']).parent
        provenance = []
        for i,s in enumerate(self.states):
            k = list(prior['states']).index(s)
            for method,name in self.choices.items():
                mask = self.masks[s][name]
                same = [m for m,a in zip(prior['methods'],prior['mask'][k]) if np.array_equal(mask,a)]
                if method=='D2-U2':
                    assert 'D2-U2' in same
                if method=='S7A-SNR-Ref':
                    assert 'D2-S7A-Fixed' in same
                if same:
                    for stage,group in [('scan','pilot_seeds'),('formal','formal_seeds')]:
                        self.archive[stage,s,method] = {z:history[stage,s,same[0],z] for z in cfg[group]}
                provenance.append(dict(state=s,method=method,candidate=name,exact_archive_match=same[0] if same else ''))
        csv_write(root/'mask_equivalence.csv',provenance)
        series = np.stack([selected[n] for n in self.names],axis=1)
        np.savez_compressed(root/'masks.npz',states=self.states,candidates=self.names,masks=series)
        inputs = root/'inputs'
        inputs.mkdir(exist_ok=True)
        np.savez_compressed(inputs/'direction_observations.npz',**self.obs)
        assignments = np.broadcast_to(np.arange(len(self.states))[:,None,None],src['q_h'][ii].shape)
        np.savez_compressed(inputs/'reference_noise_assignments.npz',level_index=assignments)

    def pilot(self):
        rows = self.run('scan',self.choices)
        stats = []
        by = {(r['state'],r['method'],r['seed']):r for r in rows}
        keep = {}
        for label,name in self.choices.items():
            delta = np.array([[[by[s,label,z][m]-by[s,'D2-U2',z][m] for m in ('MDE','P95')]
                               for z in self.cfg['pilot_seeds']] for s in self.states])
            pooled = delta.mean(axis=0)
            ok = bool(pooled[:,0].mean()<0 and (pooled[:,0]<0).sum()>=2 and pooled[:,1].mean()<=self.cfg['p95_tolerance_m'])
            if not label.startswith('Adaptive') or ok:
                keep[label] = name
            for i,s in enumerate(self.states):
                group = [by[s,label,z] for z in self.cfg['pilot_seeds']]
                stats.append(dict(state=s,method=label,candidate=name,
                                  validation_MDE=float(np.mean([r['MDE'] for r in group])),
                                  validation_P95=float(np.mean([r['P95'] for r in group])),
                                  paired_delta_MDE=float(delta[i,:,0].mean()),extended=label in keep))
        csv_write(self.root/'pilot_summary.csv',stats)
        write_json(self.root/'selection.json',dict(selected=self.choices,formal=keep,
                    calibration='same pooled blind parameters as the two mixed scenarios',test_used=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['pilot','formal'])
    stage=parser.parse_args().stage
    exp = Matched()
    exp.pilot() if stage=='pilot' else exp.formal()
