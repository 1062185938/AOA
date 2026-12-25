"""Replay the exact S6-A CSI and produce candidate directions without reference coordinates."""

import json
from pathlib import Path
import sys

import numpy as np
from numpy.fft import fftshift
import tensorflow as tf

sys.path.insert(0, str(Path('../S6A_quality_diagnosis').resolve()))
from prepare_s6a import C, array_inputs, common_sto, load_npz, phase_fit, read_json, samples
from estimate_s4 import coherence, estimate_cosine, phasor


def candidates(cfg):
    return [('equal', 0.)] + [('inverse_residual', value) for value in cfg['residual_floor_deg']] + [
        ('r_sub', value) for value in cfg['r_sub_exponent']]


def weights(residual, r_sub, specs):
    raw = []
    for family, param in specs:
        if family=='inverse_residual':
            raw.append(1/(residual**2+param**2))
        else:
            assert family=='r_sub'
            raw.append(r_sub**param)
    raw = np.stack(raw, axis=2)
    return raw/raw.sum(axis=-1,keepdims=True)


def replay_batch(cfr, bins, freq_mhz, kd, kc, specs, previous, ci, ix):
    field = cfr[...,bins]
    cross = field[:,:,:,1:]*field[:,:,:,:-1].conj()
    h = phasor(cross.reshape(len(field),4,6,len(bins)))
    r_sub, r_pair = coherence(h)
    residual = phase_fit(h,freq_mhz)['fit_residual_deg'].astype(np.float32)
    np.testing.assert_array_equal(r_sub,previous['pair_r_sub'][ci,ix])
    np.testing.assert_array_equal(residual,previous['pair_fit_residual_deg'][ci,ix])
    np.testing.assert_array_equal(r_pair,previous['ap_r_pair'][ci,ix])
    np.testing.assert_array_equal(np.angle(h.mean(axis=-1)),previous['pair_phase_h'][ci,ix])
    equal,_ = estimate_cosine(h.mean(axis=2,keepdims=True),kd,kc)
    np.testing.assert_array_equal(equal[...,0],previous['ap_q_h'][ci,ix])
    w = weights(residual,r_sub,specs[1:])
    combined = np.einsum('bawp,bapf->bawf',w,h)
    q,_ = estimate_cosine(combined,kd,kc)
    eff = np.concatenate((np.full_like(equal,6),1/np.sum(w*w,axis=-1)),axis=2)
    return np.concatenate((equal,q),axis=2),eff


def main():
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    cfg = read_json('config.json')
    s6a = Path(cfg['s6a_dir'])
    source = read_json(s6a/'config.json')
    d = load_npz(s6a/'run01/quality_observations.npz')
    setup = read_json(Path(source['s5a_dir'])/'config.json')
    geo_dir = Path(source['s1_dir'])
    geometry = read_json(geo_dir/'geometry.json')
    mapping, spacing, _, _ = array_inputs(geometry,geo_dir/'adjacent_pairs.csv')
    s5d = Path(source['s5d_dir'])
    split = load_npz(s5d/'run01/split_indices.npz')
    keys = ('file_number','raw_index','timestamp_s','stride5_index','train','validation','test','original_train')
    for key in keys:
        np.testing.assert_array_equal(d[key],split[key])
    n = len(d['stride5_index'])
    np.testing.assert_array_equal(d['stride5_index'],np.arange(16681))
    np.testing.assert_array_equal(d['signed_bins'],np.r_[np.arange(-64,0),np.arange(1,65)])
    bins = d['signed_bins']+512
    frequency = d['frequency_hz']
    freq_mhz = (frequency-frequency.mean())/1e6
    kd = (2*np.pi/C*spacing[:,0,None,None]*frequency).astype(np.float32)
    kc = (2*np.pi/C*spacing[:,0,None]*geometry['carrier_hz']).astype(np.float32)
    k = np.arange(1024,dtype=np.float32)
    angular = (2*np.pi/1024*np.arange(1024)).astype(np.float32)
    raw = Path(setup['raw_dir'])
    with np.load(setup['s3_path'],allow_pickle=False) as full:
        file_counts = np.bincount(full['file_number'])
    gates = source['q1_thresholds']
    np.testing.assert_array_equal(d['ap_q1'],(d['ap_mean_r_sub']>=gates[0])&
                                  (d['ap_r_pair']>=gates[1])&(d['ap_snr_db']>=gates[2]))
    states = d['conditions'].tolist()
    assert states==list(source['noise_conditions'])
    specs = candidates(cfg)
    estimates = np.empty((len(states),n,4,len(specs)),np.float32)
    effective = np.empty_like(estimates)
    rng = np.random.default_rng(source['noise_seed'])
    batch_size = read_json(s5d/'config.json')['batch_size']
    counts = {}
    for file_id in (2,3,4):
        dest = np.flatnonzero(d['file_number']==file_id)
        offsets = read_json(raw/f'reftx-offsets-dichasus-cf{file_id:02d}.json')
        cpo,sto = (np.asarray(offsets[key])[mapping] for key in ('cpo','sto'))
        cpo -= cpo[:,:1,:1].copy()
        sto -= sto[:,:1,:1].copy()
        correction = np.exp(1j*(cpo[...,None]+sto[...,None]*angular)).astype(np.complex64)
        table,batches = samples(raw,file_id,d['raw_index'][dest],file_counts[file_id],batch_size)
        seen = 0
        for record,stamp,csi,_ in batches:
            ix = dest[table[record]]
            assert (table[record]>=0).all()
            np.testing.assert_array_equal(stamp,d['timestamp_s'][ix])
            raw_cfr = fftshift(csi[:,mapping],axes=-1)
            random = rng.standard_normal((*raw_cfr.shape,2),dtype=np.float32)
            unit_noise = (random[...,0]+1j*random[...,1])*np.float32(2**-.5)
            np.testing.assert_array_equal(np.mean(np.abs(unit_noise[...,bins])**2,axis=(2,3,4)),
                                          d['ap_realized_unit_noise_power'][0,ix])
            for ci in range(len(states)):
                if ci==0:
                    field = raw_cfr
                else:
                    variance = d['ap_injected_variance'][ci,ix]
                    field = raw_cfr+unit_noise*np.sqrt(variance)[...,None,None,None]
                cfr,_ = common_sto(field*correction,k)
                estimates[ci,ix],effective[ci,ix] = replay_batch(cfr,bins,freq_mhz,kd,kc,specs,d,ci,ix)
            seen+=len(ix)
        assert seen==len(dest)
        counts[f'cf{file_id:02d}'] = seen
        print(f'cf{file_id:02d}: {seen:,} exact paired records across all conditions',flush=True)
    np.testing.assert_array_equal(estimates[...,0],d['ap_q_h'])
    assert np.isfinite(estimates).all() and np.isfinite(effective).all()
    root = Path(cfg['output'])
    root.mkdir(exist_ok=True)
    np.savez_compressed(root/'candidate_directions.npz', q_h=estimates, effective_pairs=effective,
                        conditions=states,families=[f for f,_ in specs],parameters=[p for _,p in specs],
                        q1=d['ap_q1'],signed_bins=d['signed_bins'],**{k:d[k] for k in keys})
    note = dict(records=n, file_counts=counts, candidates=len(specs), noise_seed=source['noise_seed'],
                exact_s6a_noise_power_and_pair_observations=True, exact_s6a_equal_directions_and_q1=True,
                truth_used=False)
    (root/'preparation.json').write_text(json.dumps(note,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
