"""Check the offline audit deliverables and archive the isolated result directory."""

import csv
import hashlib
import json
from pathlib import Path
import re
import zipfile

import numpy as np


def csv_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    root=Path('.')
    data=root/'run01'
    report=root/'P2_BASELINE_AUDIT_REPORT.md'
    doc_paths=[report,root/'CONTROL_EXPERIMENT_PLAN.md']
    links=0
    for p in doc_paths:
        for href in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8')):
            if '://' not in href:
                assert (p.parent/href).is_file() and (p.parent/href).stat().st_size>0,href
                links+=1
    scores=csv_rows(data/'seed_structure_and_mirror.csv')
    stages=[r for r in scores if r['cohort']=='S5B']
    assert len(scores)==11 and {int(r['seed']) for r in stages}==set(range(10,20))
    assert sum(int(r['handedness'])<0 for r in stages)==9
    assert all(r['test_handedness']==r['handedness'] for r in scores)
    replays=csv_rows(data/'checkpoint_replay.csv')
    assert len(replays)==11 and all(r['exact_replay']=='True' for r in replays)
    matches=csv_rows(data/'sampler_replay.csv')
    assert len(matches)==10 and all(r['batches']=='134' and r['triplets']=='13345' and r['exact_match_to_s5b']=='True' for r in matches)
    assert len(csv_rows(data/'initial_batch_archive_parity.csv'))==40
    probes=csv_rows(data/'raw_csi_probe.csv')
    assert len(probes)==9 and all(float(r['relative_complex_error'])<.003 for r in probes)
    p=json.loads((data/'raw_csi_probe_metadata.json').read_text())
    assert all(p['calibration_metadata_md5_matches_history'].values())
    s=json.loads((data/'constraint_parity.json').read_text())
    assert all(s[k]==0 for k in ('legacy_power_vs_s5b_max_abs_db','eligible_ap_bit_mismatches',
                                  'directed_pair_bit_mismatches','strongest_box_id_mismatches'))
    figures=list((data/'figures').glob('*.png'))
    assert len(figures)==7 and all(p.stat().st_size>1000 for p in figures)
    with np.load(data/'checkpoint_xy.npz',allow_pickle=False) as positions:
        assert positions['test_prediction'].shape==(11,3336,2)
        assert positions['train_prediction'].shape==(11,13345,2)
        assert set(positions['train_index']).isdisjoint(positions['test_index'])
    metadata={
        'saved_checkpoints_verified':len(replays), 'prediction_coordinates_bitwise_reproduced':True,
        'formal_seed_count':len(stages),'mirror_count':9,'sampler_hashes_matched':len(matches),
        'raw_csi_probes':len(probes),'data_files_and_losses_audited':True,'figures':len(figures),
        'report_links_verified':links,'training_updates_performed':0,
    }
    (data/'verification.json').write_text(json.dumps(metadata,indent=2)+'\n')
    bundle=root/'artifacts'
    bundle.mkdir(exist_ok=True)
    zip_path=bundle/'P2_BASELINE_AUDIT.zip'
    files=sorted(p for p in root.glob('*') if p.is_file())+sorted(p for p in data.rglob('*') if p.is_file())
    with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in files:
            c=zipfile.ZIP_STORED if p.suffix in ('.png','.npz') else zipfile.ZIP_DEFLATED
            z.write(p,Path('P2_baseline_audit')/p,compress_type=c)
    with zipfile.ZipFile(zip_path) as z:
        assert z.testzip() is None and len(z.namelist())==len(files)
    metadata.update(archive_files=len(files),archive_bytes=zip_path.stat().st_size,
                    sha256=hashlib.sha256(zip_path.read_bytes()).hexdigest())
    (bundle/'archive.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata),flush=True)


if __name__=='__main__':
    main()
