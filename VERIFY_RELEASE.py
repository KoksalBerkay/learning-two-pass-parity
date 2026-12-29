"""Check release files and both complete embedded SHA-256 manifests."""
from hashlib import sha256
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

root = Path(__file__).resolve().parent

def check(lines, read):
    names = set()
    for line in lines.splitlines():
        digest, name = line.split('  ',1)
        if name in names or '..' in PurePosixPath(name).parts or name.startswith('/'):
            raise ValueError(name)
        if sha256(read(name)).hexdigest()!=digest:
            raise ValueError('Checksum failed for '+name)
        names.add(name)
    return names

names = check((root/'SHA256SUMS').read_text(),lambda name:(root/name).read_bytes())
print(len(names),'release digests verified')
for kind in ('cpu-evidence','supplement'):
    archive = root/f'two-pass-parity-{kind}-v1.zip'
    if archive.name not in names:
        raise ValueError(archive)
    with ZipFile(archive) as z:
        prefix = archive.stem+'/'
        manifest = prefix+'SHA256SUMS'
        members = check(z.read(manifest).decode(),lambda n:z.read(prefix+n))
        if (len(z.namelist())!=len(members)+1 or
            set(z.namelist())!={manifest}|{prefix+n for n in members}):
            raise ValueError('Unexpected ZIP contents')
        print(archive.name,len(members),'embedded digests verified')
