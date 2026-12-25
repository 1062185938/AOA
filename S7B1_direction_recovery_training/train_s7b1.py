"""Validate and train D2 with frozen CSI-only observation masks."""

import argparse
from dataclasses import replace
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'S5B_joint_training'
S6C = HERE.parent / 'S6C_snr_robustness' / 'run01'
S7A = HERE.parent / 'S7A_low_snr_direction_recovery' / 'run01'
sys.path[:0] = [str(BASE), str(S6C.parent), str(HERE.parent / 'S6B2_soft_quality')]
from train_s5b import (Data, FeatureExtractor, Treatment, inference, load_model,
                       read_json, read_npz, write_csv, write_json)
from packed_training import PackedFit
from train_s6c import csv_rows, save_predictions
from train_s6b2 import batch_health


BASELINE = 'D2-U2'
FIXED = 'D2-S7A-Fixed'
KEYS = ('stride5_index', 'file_number', 'raw_index', 'timestamp_s',
        'train', 'validation', 'original_train', 'test')


class Experiment:
    def __init__(self):
        self.cfg = cfg = read_json(HERE / 'config.json')
        self.root = root = HERE / cfg['output']
        root.mkdir(exist_ok=True)
        self.conditions = cfg['conditions']
        self.methods = [BASELINE, FIXED, *(f'D2-Top{p:.0%}' for p in cfg['top_fractions'])]
        self.data_cfg = baseline = read_json(BASE / 'config.json')
        for key in ('legacy_dir', 's5a_dir', 'data_dir'):
            baseline[key] = str((BASE / baseline[key]).resolve())
        self.data = Data(baseline, root)
        self.obs = read_npz(S6C / 'inputs/direction_observations.npz')
        self.quality = read_npz(S7A / 'direction_observations.npz')
        self.split = read_npz(root / 'split_indices.npz')
        self.s6c_prep = read_json(S6C / 'preparation.json')
        s6c_split = read_npz(S6C / 'split_indices.npz')
        for k in KEYS:
            np.testing.assert_array_equal(self.split[k], s6c_split[k])
            np.testing.assert_array_equal(self.split[k], self.obs[k])
            np.testing.assert_array_equal(self.split[k], self.quality[k])
        np.testing.assert_array_equal(self.quality['signed_bins'], np.r_[np.arange(-64, 0), np.arange(1, 65)])
        template = Treatment(**read_json(BASE / 'run01/selected_plan.json')['methods']['D2'])
        assert (template.base, template.direction, template.lambda_h, template.lambda_v) == ('B1', 'cos', 5, 0)
        self.treatments = {m: replace(template, quality=m) for m in self.methods}
        self.masks, self.targets, self.features = {}, {}, {}
        self.prepare_masks()
        prior = read_json(S6C / 'progress.json')
        assert prior['complete']
        self.archive = {(r['train'], r['seed']): r for r in prior['rows']
                        if r['protocol'] == 'matched' and r['method'] == BASELINE}

    def prepare_masks(self):
        root = self.root
        fit = self.split['train']
        locked = read_json(S7A / 'locked_plan.json')
        old_cutoffs = read_json(S7A / 'train_cutoffs.json')
        assert not old_cutoffs['uses_ue']
        outcomes, coverage = {}, []
        for state in self.conditions:
            i = list(self.quality['conditions']).index(state)
            j = list(self.obs['conditions']).index(state)
            sub, pair, q, u2 = (self.quality[k][i] for k in ('mean_r_sub', 'r_pair', 'q_h', 'u2'))
            for k in ('mean_r_sub', 'r_pair', 'q_h', 'u2'):
                np.testing.assert_array_equal(self.quality[k][i], self.obs[k][j])
            np.testing.assert_array_equal(u2, (sub >= .90) & (pair >= .80))
            picked = locked[state]
            assert picked['family'] == 'fixed_lower'
            limits = old_cutoffs['lower_levels'][picked['policy']]
            assert limits == [picked['cutoff_a'], picked['cutoff_b']]
            score = sub * pair
            masks = {BASELINE: u2, FIXED: (sub >= limits[0]) & (pair >= limits[1])}
            rank = {}
            for p, method in zip(self.cfg['top_fractions'], self.methods[2:]):
                cutoff = float(np.quantile(score[fit], 1-p, method='higher'))
                if p != .50:
                    assert cutoff == old_cutoffs['score_thresholds'][state]['product'][f'{p*100:.0f}']
                masks[method] = score >= cutoff
                rank[method] = cutoff
            self.masks[state] = masks
            self.targets[state] = q
            outcomes[state] = dict(s7a_policy=picked['policy'], fixed_r_sub=limits[0],
                                   fixed_r_pair=limits[1], product_cutoffs=rank)
            for split in ('train', 'validation', 'original_train', 'test'):
                for m, w in masks.items():
                    count = w[self.split[split]].sum(axis=1)
                    coverage.append(dict(state=state, method=m, split=split, records=len(count),
                                         ap_observations=int(count.sum()), ap_coverage=float(count.mean()/4),
                                         record_ge1=float(np.mean(count >= 1)), record_ge2=float(np.mean(count >= 2)),
                                         record_ge3=float(np.mean(count >= 3)), record_ge4=float(np.mean(count >= 4))))
        write_json(root / 'frozen_thresholds.json',
                   dict(cutoffs=outcomes, quantile_train_records=len(fit), cutoff_input='CSI only',
                        inclusive_cutoffs=True, test_targets_used=False))
        np.savez_compressed(root / 'observation_masks.npz', states=self.conditions, methods=self.methods,
                            mask=np.array([[self.masks[s][m] for m in self.methods] for s in self.conditions]),
                            **{k:self.split[k] for k in KEYS})
        write_csv(root / 'coverage.csv', coverage)
        print('Frozen masks match S6-C and S7-A on every row', flush=True)

    def configure(self, condition, stage):
        d = self.data
        if condition not in self.features:
            h = np.load(self.s6c_prep['feature_paths'][condition])
            assert h.shape == (16681, 32, 13) and h.dtype == np.complex64
            x = FeatureExtractor('abs').feature_extract(torch.from_numpy(h), 4)
            assert torch.isfinite(x).all()
            self.features[condition] = x, 20*np.log10(np.linalg.norm(h.reshape(len(h), 4, -1), axis=-1))
        d.x_cpu, d.power = self.features[condition]
        d.x = d.x_cpu.to(d.device)
        d.targets['cos'][:, :, 0] = torch.from_numpy(self.targets[condition]).to(d.device)
        for m, mask in self.masks[condition].items():
            w = np.zeros((*mask.shape, 2), dtype=np.float32)
            w[:, :, 0] = mask
            d.weights[m] = torch.from_numpy(w).to(d.device)
        d.sets[stage] = d.prepare(d.fit_scan if stage == 'scan' else d.fit_full)

    def baseline_paths(self, state, seeds):
        paths = {}
        for seed in seeds:
            prior = self.archive[state, seed]
            pred = Path(prior['prediction'])
            p = pred.parent
            checkpoint = read_json(p / 'train_status.json')
            assert checkpoint['base'] == 'B1' and checkpoint['lambda_v'] == 0
            if not self.masks[state][BASELINE][self.data.fit_full].any():
                assert prior['source'] == 'equivalent_to_B1' and checkpoint['direction'] == 'none'
            else:
                assert (checkpoint['direction'], checkpoint['quality'], checkpoint['lambda_h']) == ('cos', 'U2', 5)
            old = read_npz(pred)
            np.testing.assert_array_equal(old['index'], self.data.test)
            np.testing.assert_array_equal(old['xy'], inference(self.data, load_model(self.data, p), self.data.test))
            paths[seed] = p
        return paths

    def fit(self, stage, runner, state, method, seeds):
        archived = stage == 'formal' and method == BASELINE
        split = 'test' if stage == 'formal' else 'validation'
        ids = self.split[split]
        if archived:
            paths = self.baseline_paths(state, seeds)
        else:
            directory = 'pilot' if stage == 'scan' else stage
            paths = {s: self.root / directory / state / method / f'seed{s}' for s in seeds}
            runner.train(self.treatments[method], paths)
        for s, p in paths.items():
            status = read_json(p / 'train_status.json')
            assert status['epochs_completed'] == 100 and not status['nonfinite']
            assert status['steps'] == runner.cache[s].steps == (107 if stage == 'scan' else 134)
            assert status['epoch1_triplets_sha256'] == runner.cache[s].hash
            loss = csv_rows(p / 'loss.csv')
            horizontal = np.array([float(v['h']) for v in loss])
            assert len(loss) == 100 and np.isfinite(horizontal).all()
            zero_mask = not self.masks[state][method][runner.fit.index].any()
            assert bool(np.all(horizontal == 0)) == zero_mask
            pred = p / 'prediction.npz'
            if not pred.exists():
                assert not archived
                save_predictions(pred, ids, inference(self.data, load_model(self.data, p), ids))
            observed = read_npz(pred)
            np.testing.assert_array_equal(observed['index'], ids)
            yield dict(state=state, method=method, seed=s,
                       source=self.archive[state, s]['source'] if archived else 'new_training',
                       prediction=str(pred), loss=str(p / 'loss.csv'),
                       epochs_zero_h=int((horizontal == 0).sum()), initial_h=float(horizontal[0]),
                       final_h=float(horizontal[-1])), observed['xy']

    def pilot(self):
        seeds = self.cfg['pilot_seeds']
        self.configure(self.conditions[0], 'scan')
        runner = PackedFit(self.data, 'scan', seeds)
        results = []
        for state in [*self.cfg['focus_conditions'], *(s for s in self.conditions if s not in self.cfg['focus_conditions'])]:
            self.configure(state, 'scan')
            runner.fit = self.data.sets['scan']
            for method in self.methods:
                for row, xy in self.fit('scan', runner, state, method, seeds):
                    errors = np.linalg.norm(xy - self.data.gt[self.data.val], axis=1)
                    results.append(dict(**row, MDE=float(errors.mean()), P95=float(np.percentile(errors, 95))))
                write_csv(self.root / 'pilot_validation.csv', results)
                recent = results[-len(seeds):]
                print(f"Validation {state}/{method}: MDE {np.mean([r['MDE'] for r in recent]):.4f}, "
                      f"P95 {np.mean([r['P95'] for r in recent]):.4f}", flush=True)
        lookup = {(r['state'], r['method'], r['seed']): r for r in results}
        assert len(lookup) == len(self.conditions)*len(self.methods)*len(seeds)
        summaries, pairs, selected = [], [], {}
        for state in self.conditions:
            options = []
            for method in self.methods:
                rows = [lookup[state, method, seed] for seed in seeds]
                base = [lookup[state, BASELINE, seed] for seed in seeds]
                d_mde = np.array([r['MDE']-b['MDE'] for r, b in zip(rows, base)])
                d_p95 = np.array([r['P95']-b['P95'] for r, b in zip(rows, base)])
                wins = int(np.sum((d_mde < 0) & (d_p95 < 0)))
                eligible = wins >= self.cfg['min_pilot_paired_wins'] and d_mde.mean() < 0 and d_p95.mean() < 0
                summary = dict(state=state, method=method, MDE_mean=float(np.mean([r['MDE'] for r in rows])),
                               P95_mean=float(np.mean([r['P95'] for r in rows])), delta_MDE=float(d_mde.mean()),
                               delta_P95=float(d_p95.mean()), wins_both=wins, meets_expansion_rule=bool(eligible))
                for seed, a, b in zip(seeds, d_mde, d_p95):
                    pairs.append(dict(state=state, method=method, seed=seed, delta_MDE=float(a), delta_P95=float(b)))
                summaries.append(summary)
                options.append(summary)
            selected[state] = min(options, key=lambda r: (r['MDE_mean'], r['P95_mean']))['method']
        passed = {s: any(r['state'] == s and r['meets_expansion_rule'] for r in summaries)
                  for s in self.cfg['focus_conditions']}
        decision = dict(expand=all(passed.values()), focus_passed=passed, selected_on_validation=selected,
                        rule='Both low-SNR conditions have a method improving mean MDE and mean P95, with both improved in at least two of three paired seeds.',
                        test_used=False, pilot_training_records=len(self.data.fit_scan))
        write_csv(self.root / 'pilot_summary.csv', summaries)
        write_csv(self.root / 'pilot_paired_deltas.csv', pairs)
        write_json(self.root / 'pilot_decision.json', decision)
        print(decision, flush=True)
        return decision

    def formal(self):
        decision = read_json(self.root / 'pilot_decision.json')
        assert decision['expand'] and not decision['test_used']
        pilot = csv_rows(self.root / 'pilot_validation.csv')
        for state in self.conditions:
            self.configure(state, 'scan')
            for row in (r for r in pilot if r['state'] == state):
                path = Path(row['prediction'])
                prior = read_npz(path)
                np.testing.assert_array_equal(prior['index'], self.data.val)
                xy = inference(self.data, load_model(self.data, path.parent), self.data.val)
                np.testing.assert_array_equal(xy, prior['xy'])
                err = np.linalg.norm(xy - self.data.gt[self.data.val], axis=1)
                assert np.isclose(err.mean(), float(row['MDE']))
                assert np.isclose(np.percentile(err, 95), float(row['P95']))
        print(f'All {len(pilot)} validation predictions match their saved checkpoints and scores', flush=True)
        seeds = self.cfg['formal_seeds']
        self.configure(self.conditions[0], 'formal')
        runner = PackedFit(self.data, 'formal', seeds)
        rows, health = [], []
        baseline_hashes = {str(s): runner.cache[s].hash for s in seeds}
        write_json(self.root / 'formal_protocol.json', dict(
            training_records=len(self.data.fit_full), validation_already_completed=True,
            method_grid=self.methods, seeds=seeds, epochs=self.data_cfg['epochs'],
            batch_size=self.data_cfg['batch_size'], lambda_h=5, baseline_triplet_digests=baseline_hashes,
            test_parameter_selection=False, metrics_coordinates='direct unaligned', trainer_sha256=hashlib.sha256(
                (BASE / 'packed_training.py').read_bytes()).hexdigest()))
        for state in [*self.cfg['focus_conditions'], *(s for s in self.conditions if s not in self.cfg['focus_conditions'])]:
            self.configure(state, 'formal')
            runner.fit = self.data.sets['formal']
            for method in self.methods:
                for r, _ in self.fit('formal', runner, state, method, seeds):
                    rows.append(r)
                    w = self.masks[state][method][runner.fit.index]
                    h = batch_health(runner.cache[r['seed']], w, .1, state, method, r['seed'])
                    health.extend(h)
                write_json(self.root / 'progress.json', dict(rows=rows, complete=False))
                write_csv(self.root / 'batch_health.csv', health)
                print(f'Final {state}/{method}: {len(seeds)} predictions, {rows[-1]["source"]}', flush=True)
        assert len(rows) == len(self.conditions)*len(self.methods)*len(seeds)
        write_json(self.root / 'progress.json', dict(rows=rows, complete=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['pilot', 'formal'])
    stage = parser.parse_args().stage
    experiment = Experiment()
    experiment.pilot() if stage == 'pilot' else experiment.formal()
