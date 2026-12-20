"""Run the two validation selections, freeze the plan and repeat it on the original split."""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from train_s5b import (Data, Treatment, affine_b2, inference, load_model, read_json, train, write_csv, write_json)
from packed_training import PackedFit


class Suite:
    def __init__(self, cfg, root):
        self.cfg, self.root = cfg, root
        self.data = Data(cfg, root)
        self.candidates = {}
        self.baselines = {}
        self.rows = []
        self.backend = cfg['backend']
        self.scan_fit = None

    def scan(self, name, setting):
        key = setting.key()
        if key not in self.candidates:
            seed = self.cfg['scan_seed']
            path = self.root/f'validation_runs_{self.backend}'/key
            if self.backend=='packed':
                if self.scan_fit is None:
                    self.scan_fit = PackedFit(self.data,'scan',[seed])
                self.scan_fit.train(setting,{seed:path})
            else:
                train(self.data, setting, seed, 'scan', path)
            metrics_file = path/'validation.json'
            if not metrics_file.exists():
                prediction = inference(self.data, load_model(self.data, path), self.data.val)
                np.savez_compressed(path/'validation_prediction.npz', index=self.data.val, xy=prediction)
                write_json(metrics_file, self.data.validation(prediction))
            self.candidates[key] = read_json(metrics_file)
        row = dict(method=name, key=key, **asdict(setting), **self.candidates[key])
        baseline = self.baselines.get(setting.base)
        rank_a, rank_b = row['val_triplet'], row['val_phase_h_2ap']
        if baseline is None:
            row['csi_score'] = 2.
        elif rank_a is None or rank_b is None:
            row['csi_score'] = None
        else:
            row['csi_score'] = rank_a/max(baseline['val_triplet'], 1e-8) + rank_b/max(baseline['val_phase_h_2ap'], 1e-8)
        self.rows.append(row)
        write_csv(self.root/'validation_scan.csv', self.rows)
        return row

    @staticmethod
    def select(rows, criterion):
        valid = [r for r in rows if r[criterion] is not None]
        if not valid:
            raise RuntimeError(f'No finite validation candidate for {criterion}')
        return min(valid, key=lambda r:(r[criterion], r['lambda_h'], r['lambda_v'], r['key']))

    @staticmethod
    def treatment(row):
        return Treatment(**{k:row[k] for k in asdict(Treatment())})

    def select_all(self):
        root = self.root
        plan_path = root/'selected_plan.json'
        if plan_path.exists():
            return read_json(plan_path)
        self.baselines = {base:self.scan(base,Treatment(base)) for base in ('B1','P2')}
        directions = [('D1','B1','cos','Q0'),('D2','B1','cos','Q1'),('D4','B1','phase','Q1'),
                      ('D6','P2','phase','Q0'),('D6','P2','phase','Q1')]
        scanned = {}
        for name, base, direction, quality in directions:
            scanned.setdefault(name, []).extend(
                self.scan(name,Treatment(base,direction,quality,weight)) for weight in self.cfg['lambda_grid'])
        choices = {}
        for protocol, criterion in [('val_xy','val_mde_m'),('val_csi','csi_score')]:
            picked = {name:self.select(rows,criterion) for name,rows in scanned.items()}
            for joint, parent in [('D3','D2'),('D5','D4')]:
                base = self.treatment(picked[parent])
                results = [self.scan(joint,Treatment(base.base,base.direction,base.quality,base.lambda_h,base.lambda_h*beta))
                           for beta in self.cfg['beta_grid']]
                picked[joint] = self.select(results,criterion)
            choices[protocol] = picked
        lambda_q = choices['val_xy']['D2']['lambda_h']
        quality = [self.scan(f'Q{i}',Treatment('B1','cos',f'Q{i}',lambda_q)) for i in range(6)]
        best = self.select(list(choices['val_xy'].values()), 'val_mde_m')['method']
        mapping = {'B1':asdict(Treatment()),'B2':asdict(Treatment()),'P2':asdict(Treatment('P2'))}
        for protocol, selection in choices.items():
            for name, row in selection.items():
                mapping[name if protocol=='val_xy' else name+'_CSI']=asdict(self.treatment(row))
        for q in quality:
            mapping[q['method']] = asdict(self.treatment(q))
        plan = dict(methods=mapping, choices=choices, best_direction_val_xy=best, quality_base='D2',
                    quality_validation=quality, formal_seeds=self.cfg['formal_seeds'], scan_seed=self.cfg['scan_seed'],
                    training_backend=self.backend,
                    data_access='test indices checked during preparation; no test predictions or scores before plan lock')
        write_json(plan_path, plan)
        print(f'Locked {len(mapping)} method labels from validation. Best validation MDE: {best}', flush=True)
        return plan

    def formal(self, plan):
        assert plan['training_backend']==self.backend
        settings = {Treatment(**s).key():Treatment(**s) for s in plan['methods'].values()}
        packed = PackedFit(self.data,'formal',plan['formal_seeds']) if self.backend=='packed' else None
        for key, setting in settings.items():
            paths = {seed:self.root/'formal'/key/f'seed{seed}' for seed in plan['formal_seeds']}
            if packed is None:
                statuses = {seed:train(self.data,setting,seed,'formal',path) for seed,path in paths.items()}
            else:
                statuses = packed.train(setting,paths)
            for seed,path in paths.items():
                info = statuses[seed]
                if not (path/'prediction.npz').exists():
                    net = load_model(self.data,path)
                    xy = inference(self.data,net,self.data.test)
                    arrays = dict(xy=xy, index=self.data.test)
                    if setting == Treatment():
                        ref = np.asarray(info['b2_reference_indices'])
                        ref_xy = inference(self.data,net,ref)
                        y_b2, affine = affine_b2(xy,ref_xy,self.data.gt[ref])
                        arrays.update(b2_xy=y_b2, b2_affine=affine, b2_reference_indices=ref)
                    np.savez_compressed(path/'prediction.partial.npz', **arrays)
                    (path/'prediction.partial.npz').replace(path/'prediction.npz')
        write_json(self.root/'formal_complete.json', {'unique_models':len(settings)*len(plan['formal_seeds']),
                                                       'methods':list(plan['methods']), 'seeds':plan['formal_seeds']})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=Path('config.json'))
    p.add_argument('--phase', choices=('smoke','scan','formal','all'), default='all')
    args=p.parse_args()
    cfg=read_json(args.config)
    root=Path(cfg['output_dir'])
    if args.phase=='smoke':
        data=Data(cfg,root)
        for setting in (Treatment(),Treatment('P2','phase','Q1',1,.5)):
            info=train(data,setting,cfg['scan_seed'],'scan',root/'smoke'/setting.key(),epochs=1)
            assert not info['nonfinite'] and info['steps']==107 and info['epochs_completed']==1
        return
    suite=Suite(cfg,root)
    plan=suite.select_all() if args.phase!='formal' else read_json(root/'selected_plan.json')
    if args.phase in ('formal','all'):
        suite.formal(plan)


if __name__=='__main__':
    main()
