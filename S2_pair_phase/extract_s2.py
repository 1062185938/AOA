"""Extract six horizontal adjacent-element phase differences for E0–E2."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf


GROUPS = ('E0', 'E1', 'E2')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


@tf.function(input_signature=[tf.TensorSpec([None, 32, 1024], tf.complex64)])
def global_sto_increment(csi):
    products = csi[:, :, 1:] * tf.math.conj(csi[:, :, :-1])
    return tf.math.angle(tf.reduce_sum(products, axis=(1, 2)))


def pair_product(csi):
    pair = csi[:, :, :, 1:, :] * csi[:, :, :, :-1, :].conj()
    return pair.reshape(csi.shape[0], 4, 6, csi.shape[-1])


def circular_summary(product, valid):
    magnitude = np.abs(product)
    unit = np.divide(product, magnitude, out=np.zeros_like(product), where=valid)
    support = valid.sum(axis=-1)
    mean = unit.sum(axis=-1, dtype=np.complex128) / np.maximum(support, 1)
    resultant = np.clip(np.abs(mean), 0, 1)
    phase = np.where((support > 0) & (resultant > 1e-12), np.angle(mean), np.nan)
    r = np.where(support > 0, resultant, np.nan)
    return phase, r


def compare_groups(shifted_csi, inverse, frequency_bins, correction):
    # Match the old STO calculation in the original RF channel order.
    native_channels = shifted_csi.reshape(-1, 32, 1024)[:, inverse, :]
    slope = global_sto_increment(native_channels).numpy()
    phase_rotation = np.exp((-1j * slope[:, None] * frequency_bins.astype(np.float32)).astype(np.complex64))
    core = shifted_csi[..., frequency_bins]
    source = (core, core * phase_rotation[:, None, None, None, :], core * correction)
    products = [pair_product(values) for values in source]
    finite = np.isfinite(core)
    finite &= np.abs(core) > 0
    valid = (finite[:, :, :, 1:, :] & finite[:, :, :, :-1, :]).reshape(-1, 4, 6, len(frequency_bins))
    for product in products:
        amplitude = np.abs(product)
        valid &= np.isfinite(amplitude) & (amplitude > 0)
    support = valid.sum(axis=-1).astype(np.uint8)
    summaries = [circular_summary(product, valid) for product in products]
    phase = np.stack([item[0] for item in summaries], axis=1)
    coherence = np.stack([item[1] for item in summaries], axis=1)
    missing = ~np.isfinite(phase).all(axis=1)
    phase = np.where(missing[:, None], np.nan, phase)
    coherence = np.where(missing[:, None], np.nan, coherence)
    return phase, coherence, support


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    cfg = read_json(args.config)
    root, s1 = Path(cfg['raw_dir']), Path(cfg['s1_dir']).resolve()
    sys.path.insert(0, str(s1))
    from read_s1 import iter_batches

    geometry_file = s1/'run01/geometry.json'
    geometry = read_json(geometry_file)
    mapping = np.array([ap['channels'] for ap in geometry['aps']], dtype=np.int64)
    inverse = np.argsort(mapping.ravel())
    assert mapping.shape == (4, 2, 4) and np.array_equal(np.sort(mapping.ravel()), np.arange(32))
    signed_bins = np.concatenate([np.arange(low, high+1) for low, high in cfg['signed_frequency_ranges_inclusive']])
    bins = signed_bins + 512
    assert len(bins)==128 and len(np.unique(bins))==128 and np.all((bins>=0)&(bins<1024))
    meta_file = s1/'run01/all_records_metadata.npz'
    with np.load(meta_file, allow_pickle=False) as data:
        old = {key:data[key] for key in ('file_number','raw_index','timestamp_s','ue_xyz_m','stride5_index')}
    tracked = [args.config, geometry_file, meta_file, s1/'read_s1.py']
    for file_id in cfg['file_ids']:
        tracked.extend([root/f'dichasus-{file_id}.tfrecords', root/f'reftx-offsets-dichasus-{file_id}.json'])
    before = {str(p): [p.stat().st_size, p.stat().st_mtime_ns] for p in tracked}
    args.out.mkdir(parents=True, exist_ok=False)
    N = len(old['raw_index'])
    phase_out = np.full((N,3,4,6),np.nan,np.float32)
    r_out = np.full_like(phase_out,np.nan)
    support_out = np.zeros((N,4,6),np.uint8)
    file_checks = []
    for file_id in cfg['file_ids']:
        offset_path = root/f'reftx-offsets-dichasus-{file_id}.json'
        offsets = read_json(offset_path)
        cpo, sto = np.asarray(offsets['cpo']), np.asarray(offsets['sto'])
        assert cpo.shape==sto.shape==(32,) and np.isfinite([cpo,sto]).all()
        multiplier = np.exp(1j * (cpo[:,None] + 2*np.pi*sto[:,None]*bins/1024)).astype(np.complex64)[mapping]
        selection = np.flatnonzero(old['file_number']==int(file_id[2:]))
        assert np.array_equal(old['raw_index'][selection], np.arange(len(selection)))
        seen = 0
        for batch in iter_batches(root,file_id,mapping,cfg['batch_size'],shifted=True):
            dest = selection[batch['raw_index']]
            np.testing.assert_array_equal(batch['timestamp_s'],old['timestamp_s'][dest])
            np.testing.assert_array_equal(batch['ue_xyz_m'],old['ue_xyz_m'][dest])
            phase_out[dest],r_out[dest],support_out[dest] = compare_groups(batch['csi'],inverse,bins,multiplier)
            seen += len(dest)
        assert seen==len(selection)
        file_checks.append({'file_id':file_id,'records':seen,'calibration_sha256':hashlib.sha256(offset_path.read_bytes()).hexdigest()})
        print(f'{file_id}: {seen:,} records, phase and R extracted',flush=True)
    assert sum(row['records'] for row in file_checks)==N
    assert before == {str(p):[p.stat().st_size,p.stat().st_mtime_ns] for p in tracked}
    valid_phase = np.isfinite(phase_out).all(axis=1)
    equivalent = np.abs(np.angle(np.exp(1j*(phase_out[:,1]-phase_out[:,0]))))
    max_phase = float(np.nanmax(np.rad2deg(equivalent)))
    max_phase_at_r_ge_001 = float(np.nanmax(np.rad2deg(equivalent[r_out[:,0]>=0.01])))
    max_r = float(np.nanmax(np.abs(r_out[:,1]-r_out[:,0])))
    assert max_phase_at_r_ge_001 < 0.01 and max_r < 1e-5
    np.savez_compressed(args.out/'phase_observations.npz',**old,phase_rad=phase_out,coherence_r=r_out,
                        valid_bins_count=support_out,signed_frequency_bins=signed_bins)
    report = {'files':file_checks,'groups':list(GROUPS),'shape':list(phase_out.shape),
              'missing_sample_ap_pairs':int((~valid_phase).sum()),
              'excluded_subcarrier_products':int((128-support_out.astype(np.int16)).sum()),
              'incomplete_sample_ap_pairs':int((support_out<128).sum()),
              'min_valid_bins':int(support_out.min()),'e1_vs_e0_max_circular_deg':max_phase,
              'e1_vs_e0_max_circular_deg_r_ge_001':max_phase_at_r_ge_001,
              'e1_vs_e0_max_r_difference':max_r,'signed_bins':signed_bins.tolist(),
              'inputs_size_mtime':before,'versions':{'tensorflow':tf.__version__,'numpy':np.__version__}}
    (args.out/'extraction.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('inputs_size_mtime','signed_bins')}),flush=True)


if __name__=='__main__':
    main()
