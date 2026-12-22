"""Train locked S5-B P2/D2/D6 on both paired stride5 inputs."""

from pathlib import Path
import sys

import numpy as np
import torch

BASE = Path('../S5B_joint_training').resolve()
sys.path.insert(0, str(BASE))
from train_s5b import Data, FeatureExtractor, Treatment, inference, load_model, read_json, read_npz, write_json
from packed_training import PackedFit


def archive_path(plan, method, seed):
    return BASE / 'run01/formal' / Treatment(**plan['methods'][method]).key() / f'seed{seed}'


def set_inputs(data, path, original_obs):
    h = np.load(path / 'H.npy')
    np.testing.assert_equal(h.shape, (16681, 32, 13))
    np.testing.assert_equal(h.dtype, np.complex64)
    assert np.isfinite(h).all()
    fields = read_npz(path / 'horizontal.npz')
    data.obs = original_obs | fields
    np.testing.assert_array_equal(fields['h_pass'], original_obs['h_pass'])
    data.targets['cos'][:, :, 0] = torch.as_tensor(fields['q_h'], device=data.device)
    data.targets['phase'][:, :, 0] = torch.as_tensor(fields['phase_h'], device=data.device)
    # Only Q0 and Q1 are used. Q1's horizontal eligibility was checked exactly.
    data.power = 20 * np.log10(np.linalg.norm(h.reshape(len(h), 4, -1), axis=-1))
    assert np.isfinite(data.power).all()
    data.x_cpu = FeatureExtractor('abs').feature_extract(torch.from_numpy(h), 4)
    assert torch.isfinite(data.x_cpu).all()
    data.x = data.x_cpu.to(data.device)
    data.sets['formal'] = data.prepare(data.fit_full)
    return data.x_cpu


def predict(data, model_path, output):
    if output.exists():
        return
    xy = inference(data, load_model(data, model_path), data.test)
    assert xy.shape == (3336, 2)
    temporary = output.with_suffix('.partial.npz')
    np.savez_compressed(temporary, xy=xy, index=data.test)
    temporary.replace(output)


def main():
    config = read_json(Path('config.json'))
    root = Path(config['output'])
    prep = read_json(root / 'preparation.json')
    assert prep['identical_h_pass']
    cfg = read_json(BASE / 'config.json')
    for key in ('legacy_dir', 's5a_dir', 'data_dir'):
        cfg[key] = str((BASE / cfg[key]).resolve())
    plan = read_json(BASE / 'run01/selected_plan.json')
    methods, seeds = config['methods'], config['seeds']
    assert seeds == cfg['formal_seeds'] == plan['formal_seeds'] == list(range(10, 20))
    data = Data(cfg, root)
    old_split = read_npz(BASE / 'run01/split_indices.npz')
    new_split = read_npz(root / 'split_indices.npz')
    assert set(old_split) == set(new_split)
    for key in old_split:
        np.testing.assert_array_equal(old_split[key], new_split[key])
    original_obs = data.obs
    original_x = data.x_cpu.numpy().copy()
    original_power = data.power.copy()
    trainer = PackedFit(data, 'formal', seeds)
    for method in methods:
        for seed in seeds:
            old = read_json(archive_path(plan, method, seed) / 'train_status.json')
            run = trainer.cache[seed]
            assert run.hash == old['epoch1_triplets_sha256'] and run.steps == old['steps'] == 134
            np.testing.assert_array_equal(run.refs, old['b2_reference_indices'])
    write_json(root / 'locked_design.json', dict(config=cfg, treatments={m: plan['methods'][m] for m in methods},
                                                triplets_match_archive=True, same_split=True, seeds=seeds,
                                                formal_models=2 * len(methods) * len(seeds)))
    print('Preflight: splits and all ten triplet hashes match previous runs', flush=True)
    powers = {'aligned': original_power}
    features = {'aligned': original_x}
    for state in ('local', 'async'):
        features[state] = set_inputs(data, root / state, original_obs).numpy().copy()
        powers[state] = data.power.copy()
        trainer.fit = data.sets['formal']
        for method in methods:
            treatment = Treatment(**plan['methods'][method])
            paths = {seed: root / state / 'formal' / method / f'seed{seed}' for seed in seeds}
            trainer.train(treatment, paths)
            for seed, path in paths.items():
                predict(data, path, path / 'prediction.npz')
                frozen = root / 'frozen' / f'aligned_to_{state}' / method / f'seed{seed}'
                frozen.mkdir(parents=True, exist_ok=True)
                predict(data, archive_path(plan, method, seed), frozen / 'prediction.npz')
                if state == 'async':
                    frozen = root / 'frozen' / 'local_to_async' / method / f'seed{seed}'
                    frozen.mkdir(parents=True, exist_ok=True)
                    predict(data, root / 'local/formal' / method / f'seed{seed}', frozen / 'prediction.npz')
            print(f'{state}/{method}: {len(paths)} checkpoints and paired predictions saved', flush=True)
    write_json(root / 'input_change.json', {
        f'{a}_to_{b}': dict(mean_l1_feature_delta=float(np.abs(features[a]-features[b]).mean()),
                             mean_abs_power_delta_db=float(np.abs(powers[a]-powers[b]).mean()),
                             power_15db_eligibility_change=float(((powers[a]>15)!=(powers[b]>15)).mean()),
                             strongest_ap_change=float((powers[a].argmax(axis=1)!=powers[b].argmax(axis=1)).mean()))
        for a,b in (('local', 'async'), ('aligned', 'local'), ('aligned', 'async'))
    })
    np.savez_compressed(root / 'ap_power_db.npz', **powers)
    write_json(root / 'training_complete.json', dict(models=60, seeds=seeds, methods=methods))


if __name__ == '__main__':
    main()
