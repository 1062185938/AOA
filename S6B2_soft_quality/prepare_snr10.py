"""Recreate the exact S6-A noisy 13-tap features for matched D2 training."""

from pathlib import Path
import sys

import numpy as np
from numpy.fft import fftshift
import tensorflow as tf

sys.path.insert(0,str(Path('../S6A_quality_diagnosis').resolve()))
from prepare_s6a import C, array_inputs, common_sto, horizontal, load_npz, read_json, samples
from prepare_e1 import cir_metrics


def main():
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    cfg = read_json('config.json')
    source = Path(cfg['source'])
    s6a = read_json(source/'config.json')
    s5a = read_json(Path(s6a['s5a_dir'])/'config.json')
    data = load_npz(source/'run01/quality_observations.npz')
    split = load_npz(Path(s6a['s5d_dir'])/'run01/split_indices.npz')
    for key in ('file_number','raw_index','timestamp_s','stride5_index','train','validation','test'):
        np.testing.assert_array_equal(data[key],split[key])
    condition = list(data['conditions']).index(cfg['training_noise'])
    folder = Path(s6a['s1_dir'])
    geo = read_json(folder/'geometry.json')
    mapping, spacing, _, _ = array_inputs(geo,folder/'adjacent_pairs.csv')
    bins = data['signed_bins']+512
    frequency = data['frequency_hz']
    freq_mhz = (frequency-frequency.mean())/1e6
    kd = (2*np.pi/C*spacing[:,0,None,None]*frequency).astype(np.float32)
    kc = (2*np.pi/C*spacing[:,0,None]*geo['carrier_hz']).astype(np.float32)
    k = np.arange(1024,dtype=np.float32)
    angular = (2*np.pi/1024*np.arange(1024)).astype(np.float32)
    rng = np.random.default_rng(s6a['noise_seed'])
    batch_size = read_json(Path(s6a['s5d_dir'])/'config.json')['batch_size']
    raw = Path(s5a['raw_dir'])
    with np.load(s5a['s3_path'],allow_pickle=False) as d:
        file_counts = np.bincount(d['file_number'])
    n = len(data['stride5_index'])
    h = np.empty((n,32,13),np.complex64)
    for file_id in (2,3,4):
        dest = np.flatnonzero(data['file_number']==file_id)
        offsets = read_json(raw/f'reftx-offsets-dichasus-cf{file_id:02d}.json')
        cpo,sto = (np.asarray(offsets[key])[mapping] for key in ('cpo','sto'))
        cpo -= cpo[:,:1,:1].copy()
        sto -= sto[:,:1,:1].copy()
        correction = np.exp(1j*(cpo[...,None]+sto[...,None]*angular)).astype(np.complex64)
        table, batches = samples(raw,file_id,data['raw_index'][dest],file_counts[file_id],batch_size)
        seen = 0
        for record,stamp,csi,snr in batches:
            ix = dest[table[record]]
            assert (table[record]>=0).all()
            np.testing.assert_array_equal(stamp,data['timestamp_s'][ix])
            raw_cfr = fftshift(csi[:,mapping],axes=-1)
            random = rng.standard_normal((*raw_cfr.shape,2),dtype=np.float32)
            unit_noise = (random[...,0]+1j*random[...,1])*np.float32(2**-.5)
            np.testing.assert_array_equal(np.mean(np.abs(unit_noise[...,bins])**2,axis=(2,3,4)),
                                          data['ap_realized_unit_noise_power'][0,ix])
            variance = data['ap_injected_variance'][condition,ix]
            sample = raw_cfr+unit_noise*np.sqrt(variance)[...,None,None,None]
            cfr,_ = common_sto(sample*correction,k)
            pair,ap = horizontal(cfr[...,bins],snr[:,mapping],snr[:,mapping],kd,kc,freq_mhz)
            np.testing.assert_array_equal(pair['phase_h'],data['pair_phase_h'][condition,ix])
            np.testing.assert_array_equal(ap['q_h'],data['ap_q_h'][condition,ix])
            taps,metrics = cir_metrics(cfr,507,520,512)
            np.testing.assert_allclose(metrics['ap_power_db'],data['ap_power_db'][condition,ix],atol=1e-5,rtol=1e-6)
            h[ix] = taps.reshape(len(ix),32,13)
            seen+=len(ix)
        assert seen==len(dest)
        print(f'cf{file_id:02d}: {seen:,} matched noisy directions and power',flush=True)
    assert np.isfinite(h).all()
    root = Path(cfg['output'])
    root.mkdir(exist_ok=True)
    np.save(root/'snr10_local_H.npy',h)
    (root/'snr10_replay_complete.txt').write_text('Exact S6-A phase and direction; matched windowed CIR power.\n')


if __name__=='__main__':
    main()
