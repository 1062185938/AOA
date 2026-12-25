"""Train unchanged D2 with a replacement binary AP mask."""

import argparse
from dataclasses import replace
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

from prepare_s7b2 import BASE, HERE, KEYS, S7B1, csv_write, read_npz, read_json, write_json

sys.path[:0] = [str(BASE), str(HERE.parent/'S6C_snr_robustness')]
from train_s5b import Data, FeatureExtractor, Treatment, inference, load_model
from packed_training import PackedFit
from train_s6c import csv_rows, save_predictions


FIXED_CONTROLS = ('D2-U2', 'Uniform', 'S7A-SNR-Ref', 'Top50')
FAMILIES = (*FIXED_CONTROLS, 'Adaptive', 'Adaptive-Floor')


class Experiment:
    def __init__(self):
        self.cfg = cfg = read_json(HERE/'config.json')
        self.root = root = HERE/cfg['output']
        self.params = read_json(root/'candidate_parameters.json')
        self.obs = read_npz(root/'inputs/direction_observations.npz')
        m = read_npz(root/'masks.npz')
        self.states = m['states'].tolist()
        assert self.states == cfg['conditions'] == self.obs['states'].tolist()
        self.names = m['candidates'].tolist()
        self.masks = {s:dict(zip(self.names,v)) for s,v in zip(self.states,m['masks'])}
        base = read_json(BASE/'config.json')
        for k in ('legacy_dir','s5a_dir','data_dir'):
            base[k] = str((BASE/base[k]).resolve())
        self.data = Data(base,root)
        self.split = read_npz(root/'split_indices.npz')
        for k in KEYS:
            np.testing.assert_array_equal(self.split[k],self.obs[k])
        self.template = Treatment(**read_json(BASE/'run01/selected_plan.json')['methods']['D2'])
        t = self.template
        assert (t.base,t.direction,t.lambda_h,t.lambda_v)==('B1','cos',5,0)
        self.original = read_json(S7B1/'formal_protocol.json')

    def configure(self, state, stage):
        i = self.states.index(state)
        d = self.data
        h = np.load(self.feature_paths[state] if hasattr(self, 'feature_paths') else self.root/'inputs'/f'{state}_H.npy')
        assert h.shape == (16681,32,13) and h.dtype == np.complex64
        d.x_cpu = FeatureExtractor('abs').feature_extract(torch.from_numpy(h),4)
        d.x = d.x_cpu.to(d.device)
        d.power = 20*np.log10(np.linalg.norm(h.reshape(len(h),4,-1),axis=-1))
        d.targets['cos'][:,:,0] = torch.from_numpy(self.obs['q_h'][i]).to(d.device)
        for name, mask in self.masks[state].items():
            w = np.zeros((*mask.shape,2),dtype=np.float32)
            w[:,:,0] = mask
            d.weights[name] = torch.from_numpy(w).to(d.device)
        d.sets[stage] = d.prepare(d.fit_scan if stage=='scan' else d.fit_full)

    def run(self, stage, choices):
        ids = self.split['validation' if stage=='scan' else 'test']
        seeds = self.cfg['pilot_seeds' if stage=='scan' else 'formal_seeds']
        self.configure(self.states[0],stage)
        runner = PackedFit(self.data,stage,seeds)
        if stage=='formal':
            assert {str(s):runner.cache[s].hash for s in seeds} == self.original['baseline_triplet_digests']
        rows = []
        for state in self.states:
            self.configure(state,stage)
            runner.fit = self.data.sets[stage]
            prior = {}
            for label, name in choices.items():
                fit_mask = self.masks[state][name][runner.fit.index]
                digest = hashlib.sha256(fit_mask.tobytes()).hexdigest()
                archived = getattr(self,'archive',{}).get((stage,state,label))
                if archived:
                    paths = {s:archived[s] for s in seeds}
                    assert all((p/'prediction.npz').is_file() for p in paths.values())
                    source = 'audited_S7B1'
                    prior[digest] = paths,label
                elif digest in prior:
                    paths, previous = prior[digest]
                    source = f'identical_training_mask_to_{previous}'
                else:
                    paths = {s:self.root/stage/state/label/f'seed{s}' for s in seeds}
                    runner.train(replace(self.template,quality=name), paths)
                    prior[digest] = paths, label
                    source = 'S7B2'
                for seed, p in paths.items():
                    status = read_json(p/'train_status.json')
                    assert status['epochs_completed']==100 and not status['nonfinite']
                    assert status['epoch1_triplets_sha256']==runner.cache[seed].hash
                    assert status['steps']==(107 if stage=='scan' else 134)
                    pred = p/'prediction.npz'
                    if not pred.exists():
                        assert p.is_relative_to(self.root)
                        save_predictions(pred,ids,inference(self.data,load_model(self.data,p),ids))
                    d = read_npz(pred)
                    np.testing.assert_array_equal(ids,d['index'])
                    loss = [float(r['h']) for r in csv_rows(p/'loss.csv')]
                    assert len(loss)==100 and np.isfinite(loss).all()
                    assert (max(loss)==0) == (not fit_mask.any())
                    records = dict(state=state, method=label, candidate=name, seed=seed, source=source,
                                   prediction=str(pred), loss=str(p/'loss.csv'), mask_sha256=digest,
                                   mean_direction_loss=float(np.mean(loss)), epochs_zero_h=int(np.sum(np.array(loss)==0)))
                    if stage=='scan':
                        error = np.linalg.norm(d['xy']-self.data.gt[ids],axis=1)
                        observation = self.masks[state][name][ids]
                        records.update(MDE=float(error.mean()),P95=float(np.percentile(error,95)),
                                       AP_coverage=float(observation.mean()),
                                       record_ge2=float(np.mean(observation.sum(axis=1)>=2)))
                    rows.append(records)
                if stage=='scan':
                    csv_write(self.root/'pilot_validation.csv',rows)
                    print(f'Validation {state}/{name}: {np.mean([r["MDE"] for r in rows[-len(seeds):]]):.3f} m MDE',flush=True)
                else:
                    write_json(self.root/'progress.json',dict(rows=rows,complete=False))
                    print(f'Final {state}/{label}: {len(seeds)} predictions ready',flush=True)
        return rows

    def pilot(self):
        rows = self.run('scan',{name:name for name in self.names})
        seeds = self.cfg['pilot_seeds']
        at = {(r['state'],r['method'],r['seed']):r for r in rows}
        pooled = {}
        candidates = []
        for name in self.names:
            a = np.array([[[at[s,name,z][m] for m in ('MDE','P95')] for z in seeds] for s in self.states])
            b = np.array([[[at[s,'D2-U2',z][m] for m in ('MDE','P95')] for z in seeds] for s in self.states])
            delta = (a-b).mean(axis=0)
            advantage = delta.mean(axis=0)
            eligible = bool(advantage[0]<0 and (delta[:,0]<0).sum()>=2 and advantage[1]<=self.cfg['p95_tolerance_m'])
            pooled[name] = dict(candidate=name,family=self.params[name]['family'],macro_MDE=float(a[...,0].mean()),
                                macro_P95=float(a[...,1].mean()),delta_MDE=float(advantage[0]),delta_P95=float(advantage[1]),
                                seed_wins=int((delta[:,0]<0).sum()),eligible=eligible)
            for i,state in enumerate(self.states):
                candidates.append(dict(**pooled[name],state=state,state_MDE=float(a[i,:,0].mean()),
                                       state_P95=float(a[i,:,1].mean()),
                                       val_AP_coverage=at[state,name,seeds[0]]['AP_coverage'],
                                       val_record_ge2=at[state,name,seeds[0]]['record_ge2']))
        chosen = {}
        for family in self.families if hasattr(self, 'families') else FAMILIES:
            pool = [v for v in pooled.values() if v['family']==family]
            best = min(pool,key=lambda r:(r['macro_MDE'],r['macro_P95']))
            chosen[family] = best['candidate']
        official = {family:name for family,name in chosen.items() if family in FIXED_CONTROLS or pooled[name]['eligible']}
        csv_write(self.root/'pilot_summary.csv',candidates)
        write_json(self.root/'selection.json',
                   dict(selected=chosen,formal=official,selection_metric='pooled validation MDE, then P95, equal scenario and seed weight',
                        extension='controls plus adaptive candidates with lower macro MDE, wins in >=2 paired seeds and macro P95 <= U2+0.03 m',
                        test_used=False))
        print(f'Validation locked {official}',flush=True)

    def formal(self):
        choice = read_json(self.root/'selection.json')
        assert not choice['test_used']
        rows = self.run('formal',choice['formal'])
        assert len(rows)==len(self.states)*len(choice['formal'])*len(self.cfg['formal_seeds'])
        write_json(self.root/'progress.json',dict(rows=rows,complete=True))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['pilot','formal'])
    exp = Experiment()
    exp.pilot() if parser.parse_args().stage=='pilot' else exp.formal()
