"""Package verified S5-B outputs for local review and full server handoff."""

import hashlib
from pathlib import Path
import tarfile
import zipfile

from train_s5b import read_json,write_json


def main():
    cfg=read_json('config.json')
    root=Path(cfg['output_dir'])
    read_json(root/'verification.json')
    report=Path('S5B_REPORT.md')
    files=sorted(p for p in Path('.').glob('*') if p.is_file() and p.suffix in ('.py','.sh','.json','.md'))
    assert report in files
    files.extend(p for p in sorted(Path('legacy').rglob('*.py')))
    common=sorted(p for p in root.glob('*') if p.is_file() and p.suffix in ('.csv','.json','.npz','.log'))
    common.extend(sorted((root/'figures').glob('*.png')))
    common.append(root/'packed_smoke/passed.json')
    summary=files+common
    complete=summary+sorted(p for d in (root/'formal',root/f'validation_runs_{cfg["backend"]}')
                            for p in d.rglob('*') if p.is_file() and not p.name.endswith('.partial'))
    out=Path('artifacts')
    out.mkdir(exist_ok=True)
    zip_path=out/'DICHASUS_AoA_S5B_summary.zip'
    prefix=Path('S5B_joint_training')
    with zipfile.ZipFile(zip_path,mode='w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as archive:
        for p in summary:
            archive.write(p,prefix/p,compress_type=zipfile.ZIP_STORED if p.suffix in ('.png','.npz') else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(zip_path) as archive:
        assert archive.testzip() is None and len(archive.namelist())==len(summary)
    tar=out/'DICHASUS_AoA_S5B_full.tar.gz'
    with tarfile.open(tar,mode='w:gz',compresslevel=3) as archive:
        for p in complete:
            archive.add(p,arcname=str(prefix/p),recursive=False)
    with tarfile.open(tar,mode='r:gz') as archive:
        assert {m.name for m in archive}=={str(prefix/p) for p in complete}
    metadata={}
    for path,entries in [(zip_path,summary),(tar,complete)]:
        digest=hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda:handle.read(1024*1024),b''):
                digest.update(chunk)
        metadata[path.name]=dict(bytes=path.stat().st_size,entries=len(entries),sha256=digest.hexdigest())
    write_json(out/'archives.json',metadata)
    print(metadata,flush=True)


if __name__=='__main__':
    main()
