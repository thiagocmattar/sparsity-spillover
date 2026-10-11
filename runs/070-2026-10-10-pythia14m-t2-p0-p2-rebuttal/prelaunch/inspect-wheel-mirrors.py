"""Resolve pinned Linux wheels and compare primary vendor mirror identities."""
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
import json
from pathlib import Path
import urllib.parse
import urllib.request

RUN=Path(__file__).resolve().parents[1]
class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):
        if tag=='a':self.links.extend(v for k,v in attrs if k=='href')
def fetch(url):
    with urllib.request.urlopen(url,timeout=30) as response:return response.read()
def resolve(line):
    name,version=line.split('==')
    data=json.loads(fetch(f'https://pypi.org/pypi/{name}/{version}/json'))
    rows=[r for r in data['urls'] if r['packagetype']=='bdist_wheel' and
          ('manylinux' in r['filename'] and 'x86_64' in r['filename'] or r['filename'].endswith('-none-any.whl')) and
          ('-cp312-' in r['filename'] or '-py3-' in r['filename'] or '-py2.py3-' in r['filename'] or '-cp38-abi3-' in r['filename'] or '-cp39-abi3-' in r['filename'])]
    if len(rows)!=1:raise ValueError(f'Expected one compatible wheel for {name}: {[r["filename"] for r in rows]}')
    row=rows[0];result=dict(name=name,version=version,filename=row['filename'],bytes=row['size'],sha256=row['digests']['sha256'],pypi_url=row['url'])
    if name.startswith('nvidia-') or name=='triton':
        url=f'https://download.pytorch.org/whl/cu128/{name}/';parser=Links();parser.feed(fetch(url).decode())
        matches=[urllib.parse.urljoin(url,link) for link in parser.links if urllib.parse.unquote(urllib.parse.urlparse(link).path).split('/')[-1]==row['filename']]
        if len(matches)==1:
            mirror=matches[0];fragment=urllib.parse.parse_qs(urllib.parse.urlparse(mirror).fragment)
            result['mirror_sha256']=fragment.get('sha256',[None])[0]
            result['mirror_matches_pypi']=result['mirror_sha256']==result['sha256']
            if result['mirror_matches_pypi']:result['mirror_url']=mirror
    return result
lines=(RUN/'inference/provenance/pip-freeze.txt').read_text().splitlines()
# Inspect only the large GPU dependencies responsible for this startup delay.
lines=[line for line in lines if line.startswith('nvidia-') or line.startswith('triton==')]
with ThreadPoolExecutor(max_workers=8) as pool:rows=list(pool.map(resolve,lines))
target=RUN/'prelaunch/wheel-mirror-inventory-001.json';target.write_text(json.dumps(dict(wheels=rows),indent=2)+'\n',encoding='utf-8')
print(json.dumps([dict(name=r['name'],MiB=round(r['bytes']/1024**2,1),mirror_matches_pypi=r.get('mirror_matches_pypi'),mirror=r.get('mirror_url')) for r in rows if r['bytes']>20*1024**2]))
