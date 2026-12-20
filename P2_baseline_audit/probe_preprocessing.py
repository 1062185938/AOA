"""Read nine indexed raw CSI records and regenerate the stored complex CIR taps."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

def main():
    cfg=json.loads(Path('config.json').read_text(encoding='utf-8-sig'))
    root=Path(cfg['output_dir'])
    root.mkdir(exist_ok=True)
    raw=Path(cfg['raw_data_dir'])
    saved=Path(cfg['s5b_dir'])
    inputs=json.loads((saved/'config.json').read_text(encoding='utf-8-sig'))
    data=np.load(Path(inputs['data_dir'])/'H.npy',mmap_mode='r')
    with np.load(saved/'run01/split_indices.npz',allow_pickle=False) as stored:
        keys={k:stored[k] for k in ('raw_index','file_number','timestamp_s')}
    spec=json.loads((raw/'spec.json').read_text())
    mapping=np.array([a['assignments'] for a in spec['antennas']])
    bins=np.arange(1024,dtype=np.float64)
    metadata={
        'csi':tf.io.FixedLenFeature([],tf.string),
        'time':tf.io.FixedLenFeature([],tf.float32),
    }
    rows=[]
    offset_hashes={}
    historical_md5={r.split()[-1]:r.split()[0] for r in (root/'historical_seed10/raw-md5.txt').read_text().splitlines()}
    calibration_md5_matches={}
    for name in ('spec.json',*(f'reftx-offsets-dichasus-cf{k:02}.json' for k in (2,3,4))):
        calibration_md5_matches[name]=hashlib.md5((raw/name).read_bytes()).hexdigest()==historical_md5[name]
    assert all(calibration_md5_matches.values())
    for capture in (2,3,4):
        tag=f'cf{capture:02}'
        file=raw/f'dichasus-{tag}.tfrecords'
        cal=raw/f'reftx-offsets-dichasus-{tag}.json'
        offset=json.loads(cal.read_text())
        offset_hashes[cal.name]=hashlib.sha256(cal.read_bytes()).hexdigest()
        correction=np.exp(1j*(np.array(offset['cpo'])[:,None]+
                               (2*np.pi/1024)*np.array(offset['sto'])[:,None]*bins[None,:]))
        good=np.flatnonzero(keys['file_number']==capture)[:cfg['probes_per_capture']]
        by_raw={int(keys['raw_index'][i]):int(i) for i in good}
        count=0
        for raw_idx,record in enumerate(tf.data.TFRecordDataset(str(file)).take(max(by_raw)+1)):
            if raw_idx not in by_raw:
                continue
            idx=by_raw[raw_idx]
            row=tf.io.parse_single_example(record,metadata)
            time=float(row['time'].numpy())
            assert time==float(keys['timestamp_s'][idx])
            iq=tf.io.parse_tensor(row['csi'],out_type=tf.float32).numpy().astype(np.float64)
            x=np.fft.fftshift(iq[...,0]+1j*iq[...,1],axes=-1)
            assert x.shape==(32,1024)
            inc=float(np.angle(np.sum(x[:,1:]*x[:,:-1].conj())))
            def taps(h):
                y=np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(h,axes=-1),axis=-1),axes=-1)
                return y[mapping.ravel(),507:520]
            restored=taps(x*np.exp(-1j*inc*bins)[None,:]*correction)
            without_global=taps(x*correction)
            error=float(np.linalg.norm(data[idx]-restored)/np.linalg.norm(data[idx]))
            assert error<.003
            rows.append(dict(file=tag,stride5_index=idx,raw_index=raw_idx,timestamp_s=time,
                             global_phase_increment_rad=inc,relative_complex_error=error,
                             relative_error_omitting_global_sto=float(np.linalg.norm(data[idx]-without_global)/np.linalg.norm(data[idx]))))
            count+=1
        assert count==len(good)
    with (root/'raw_csi_probe.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    meta=dict(tf_version=tf.__version__,record_count=len(rows),
              spec_sha256=hashlib.sha256((raw/'spec.json').read_bytes()).hexdigest(),
              offset_sha256=offset_hashes,calibration_metadata_md5_matches_history=calibration_md5_matches,
              raw_positions_read=False)
    (root/'raw_csi_probe_metadata.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    print(f'{len(rows)} exact raw-key/timestamp matches; max relative complex error '
          f'{max(r["relative_complex_error"] for r in rows):.2g}',flush=True)


if __name__=='__main__':
    main()
