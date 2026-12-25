"""Check official published array information and reference offsets when reachable."""
from setup import *
import requests, re
from urllib.parse import urljoin
url='https://dichasus.github.io/datasets/data/dichasus-cf0x/'
def get(addr):
    r=requests.get(addr,timeout=9)
    r.raise_for_status()
    return r.content
results=[]
try:
    site=get(url).decode()
    print('home',len(site),flush=True)
    urls=set(urljoin(url,s) for s in re.findall(r'href="([^"]+)"',site) if '.json' in s)
    print(sorted(urls)[:10],flush=True)
    for fn in [offset(5),offset(6),raw/'spec.json']:
        link=next((s for s in urls if s.endswith(fn.name)),url+fn.name)
        try:
            remote=get(link)
            z=json.loads(remote);original=read(fn)
            match=z==original
            record=dict(file=fn.name,source=link,local_sha256=sha(fn),official_sha256=hashlib.sha256(remote).hexdigest(),json_equal=match)
            if fn!=raw/'spec.json':
                record.update(diff_cpo=float(np.max(abs(np.asarray(z['cpo'])-original['cpo']))),diff_sto=float(np.max(abs(np.array(z['sto'])-original['sto']))))
            results.append(record)
        except Exception as e:
            print(str(e)[:134],flush=True)
except Exception as e:
    print(type(e).__name__,str(e)[:185])
write('official',dict(url=url,comparison=results))
print(results,flush=True)
