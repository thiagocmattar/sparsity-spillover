"""Hash-check immutable kernel sources on local disk; retain persistent originals."""
import os
from pathlib import Path
import shutil
from io_utils import RUN, read, sha, write

if __name__=='__main__':
    if os.name=='nt':raise RuntimeError('Remote Linux placement only')
    source=RUN/'archive/root';target=Path('/tmp/run076-frozen-sources')
    rows=read(RUN/'provenance/archive.json')['files']
    for row in rows:
        item=row['snapshot'];relative=Path(item['path']).relative_to('archive/root')
        original=source/relative;copy=target/relative
        if sha(original)!=item['sha256']:raise ValueError('Persistent source differs')
        copy.parent.mkdir(parents=True,exist_ok=True)
        if not copy.exists():shutil.copy2(original,copy)
        if sha(copy)!=item['sha256']:raise ValueError('Local source differs')
    write(RUN/'runtime/local-source-placement.json',dict(source=str(source),copy=str(target),verified_files=len(rows)))
