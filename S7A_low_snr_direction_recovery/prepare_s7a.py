"""Replay Local AWGN, reuse S6-C conditions, and extend low-SNR realizations."""

import json
from pathlib import Path
import sys

import numpy as np
from numpy.fft import fftshift
import tensorflow as tf

sys.path.insert(0, str(Path('../S6C_snr_robustness').resolve()))
from prepare_s6c import C, array_inputs, common_sto, load_npz, noise, observe, read_json, samples


def main():
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    cfg = read_json('config.json')
    s6c = Path(cfg['s6c_dir'])
    design = read_json(s6c/'config.json')
    history = read_json(s6c/'run01/preparation.json')
    s6a = Path(design['source'])
    source = read_json(s6a/'config.json')
    s5a = read_json(Path(source['s5a_dir'])/'config.json')
    s5d = Path(source['s5d_dir'])
    base = load_npz(s6c/'run01/inputs/direction_observations.npz')
    split = load_npz(s6c/'run01/split_indices.npz')
    fields = ('stride5_index','file_number','raw_index','timestamp_s','train','validation','test','original_train')
    for key in fields:
        np.testing.assert_array_equal(split[key], base[key])
    raw = Path(s5a['raw_dir'])
    folder = Path(source['s1_dir'])
    geo = read_json(folder/'geometry.json')
    mapping, spacing, _, _ = array_inputs(geo, folder/'adjacent_pairs.csv')
    with np.load(s6a/'run01/quality_observations.npz',allow_pickle=False) as shared:
        signed = shared['signed_bins']
        f = shared['frequency_hz']
        previous_power = shared['ap_realized_unit_noise_power'][0]
    np.testing.assert_array_equal(signed, np.r_[np.arange(-64,0),np.arange(1,65)])
    bins = signed+512
    kd = (2*np.pi/C*spacing[:,0,None,None]*f).astype(np.float32)
    kc = (2*np.pi/C*spacing[:,0,None]*geo['carrier_hz']).astype(np.float32)
    k = np.arange(1024,dtype=np.float32)
    angular = (2*np.pi/1024*np.arange(1024)).astype(np.float32)
    n = len(split['stride5_index'])
    np.testing.assert_array_equal(split['stride5_index'],np.arange(16681))
    main_seed = int(history['primary_seed'])
    assert main_seed == source['noise_seed']
    second = int(history['independent_seed'])
    assert second in cfg['independent_seeds']
    by_state = {name:(db,None if db is None else main_seed,'main') for name,db in cfg['main_conditions'].items()}
    for seed in cfg['independent_seeds']:
        for db in cfg['independent_db']:
            by_state[f'snr{db}_r{seed}'] = (db,seed,'independent')
    available = base['conditions'].tolist()
    reused = {name:name for name in cfg['main_conditions'] if name in available}
    reused[f'snr5_r{second}'] = 'rep5'
    new = {name:spec[:2] for name,spec in by_state.items() if name not in reused}
    check = {'snr5':(5,main_seed), f'snr5_r{second}':(5,second)}
    requested = dict(new,**check)
    metrics = ('q_h','mean_r_sub','r_pair','snr_db')
    collected = {name:{key:np.empty((n,4),np.float32) for key in metrics} for name in new}
    draws = {seed:np.random.default_rng(seed) for seed in (main_seed,*cfg['independent_seeds'])}
    gates = source['q1_thresholds']
    assert gates==[.90,.80,10]
    with np.load(s5a['s3_path'],allow_pickle=False) as d:
        totals = np.bincount(d['file_number'])
    batch_size = read_json(s5d/'config.json')['batch_size']
    counts = {}
    for file_id in (2,3,4):
        dest = np.flatnonzero(split['file_number']==file_id)
        calibration = read_json(raw/f'reftx-offsets-dichasus-cf{file_id:02d}.json')
        cpo,sto = (np.asarray(calibration[key])[mapping] for key in ('cpo','sto'))
        cpo -= cpo[:,:1,:1].copy()
        sto -= sto[:,:1,:1].copy()
        correction = np.exp(1j*(cpo[...,None]+sto[...,None]*angular)).astype(np.complex64)
        join,batches = samples(raw,file_id,split['raw_index'][dest],totals[file_id],batch_size)
        seen = 0
        for record,stamp,csi,snr in batches:
            ix = dest[join[record]]
            assert (join[record]>=0).all()
            np.testing.assert_array_equal(stamp,split['timestamp_s'][ix])
            cfr = fftshift(csi[:,mapping],axes=-1)
            channel_power = np.mean(np.abs(cfr[...,bins])**2,axis=-1)
            ap_power = channel_power.mean(axis=(2,3))
            measured_noise = channel_power/(1+np.power(10.,snr[:,mapping]/10.))
            signal = channel_power-measured_noise
            for seed,rng in draws.items():
                unit = noise(rng,cfr.shape)
                if seed==main_seed:
                    np.testing.assert_array_equal(np.mean(np.abs(unit[...,bins])**2,axis=(2,3,4)),previous_power[ix])
                for name,(db,target_seed) in requested.items():
                    if seed!=target_seed:
                        continue
                    variance = ap_power*np.float32(10**(-db/10))
                    sample = cfr+unit*np.sqrt(variance)[...,None,None,None]
                    local,_ = common_sto(sample*correction,k)
                    effective_snr = 10*np.log10(signal/(measured_noise+variance[...,None,None]))
                    value = observe(local,effective_snr,bins,kd,kc,gates)
                    if name in check:
                        i = available.index(reused[name])
                        for key in (*metrics,'u2'):
                            np.testing.assert_array_equal(value[key],base[key][i,ix])
                    else:
                        for key in metrics:
                            collected[name][key][ix] = value[key]
            seen += len(ix)
        assert seen==len(dest)
        counts[f'cf{file_id:02d}'] = seen
        print(f'cf{file_id:02d}: {seen:,} records; primary and existing independent replay matched',flush=True)
    collected.update({name:{key:base[key][available.index(previous)] for key in metrics}
                      for name,previous in reused.items()})
    arrays = {key:np.stack([collected[name][key] for name in by_state]) for key in metrics}
    assert all(np.isfinite(a).all() for a in arrays.values())
    u2=(arrays['mean_r_sub']>=gates[0])&(arrays['r_pair']>=gates[1])
    for name,previous in reused.items():
        np.testing.assert_array_equal(u2[list(by_state).index(name)],base['u2'][available.index(previous)])
    root = Path(cfg['output'])
    root.mkdir(exist_ok=True)
    np.savez_compressed(root/'direction_observations.npz', conditions=list(by_state),u2=u2,
                        signed_bins=signed,frequency_hz=f, **arrays,**{key:split[key] for key in fields})
    result = dict(records=n,file_counts=counts,
                  states={name:dict(db=spec[0],noise_seed=spec[1],family=spec[2]) for name,spec in by_state.items()},
                  reused_s6c=reused,exact_replay_checks=list(check),exact_s6c_split=True,
                  q1_phase_thresholds=gates[:2],truth_used=False)
    (root/'preparation.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('Saved paired direction observations in all 14 conditions',flush=True)


if __name__=='__main__':
    main()
