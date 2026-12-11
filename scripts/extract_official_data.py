from pathlib import Path, PurePosixPath
import json
import shutil
import zipfile

root = Path(__file__).resolve().parents[1] / 'official-source/wsdm2027-cup.github.io-main/starter-kit'
archive = root / 'downloads/data-resources.zip'
with zipfile.ZipFile(archive) as bundle:
    members = bundle.infolist()
    for member in members:
        path = PurePosixPath(member.filename)
        if path.is_absolute() or '..' in path.parts or '\\' in member.filename:
            raise ValueError('Unsafe archive member')
        if len(path.parts) < 2 or path.parts[0] != 'agentic-search':
            if member.is_dir() and path.parts == ('agentic-search',):
                continue
            raise ValueError('Unexpected archive layout')
        if path.parts[1] not in {'data', 'resources', 'licenses', 'data-resources-manifest.json'}:
            raise ValueError('Unexpected archive directory')
    files = [member for member in members if not member.is_dir()]
    print(f'Extracting {len(files)} files into {root}', flush=True)
    for i, member in enumerate(files, 1):
        relative = Path(*PurePosixPath(member.filename).parts[1:])
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        with bundle.open(member) as source, destination.open('wb') as output:
            shutil.copyfileobj(source, output, 8 * 1024 * 1024)
        if i % 1000 == 0:
            print(f'Extracted {i}/{len(files)} files', flush=True)

for domain in ('alfworld', 'webshop', 'hotpotqa'):
    for filename, expected in (('trajectories.jsonl', 1000), ('tasks.jsonl', 50)):
        path = root / 'data' / domain / filename
        with path.open(encoding='utf-8') as stream:
            count = sum(1 for line in stream if line.strip() and json.loads(line) is not None)
        print(f'{domain}/{filename}: {count} rows', flush=True)
        if count != expected:
            raise ValueError(f'Expected {expected} rows')
print('EXTRACTION_COMPLETE_ROW_COUNTS_VERIFIED', flush=True)
