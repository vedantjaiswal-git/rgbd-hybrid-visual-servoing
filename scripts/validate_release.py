"""Static local candidate checks; --publication additionally enforces rights decisions."""
from __future__ import annotations
import argparse
import ast
import collections
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit

ROOT=Path(__file__).resolve().parents[1]
TEXT_SUFFIXES={'.py','.json','.csv','.md','.txt','.cff','.yaml','.yml','.toml'}
IGNORED_DIRS={'.git', 'build', '__pycache__', '.venv', 'venv', 'dist',
              '.pytest_cache', '.mypy_cache', '.ruff_cache', 'htmlcov'}

def files():
    result=[]
    for folder, dirs, names in os.walk(ROOT, followlinks=False):
        dirs[:] = [d for d in dirs if d not in IGNORED_DIRS and not d.endswith('.egg-info')]
        result.extend(Path(folder)/name for name in names)
    return sorted(result)


def markdown_anchors(text):
    seen=collections.Counter(); result=set()
    for heading in re.findall(r'^#{1,6}\s+(.+?)\s*#*$', text, flags=re.M):
        base=re.sub(r'[^\w\- ]', '', heading.lower()).replace(' ', '-')
        index=seen[base];seen[base]+=1
        result.add(base if index==0 else base+'-'+str(index))
    return result

def check():
    errors=[];warnings=[];syntax_count=0;links=0;total=0
    all_files=files(); hashes={};duplicates=collections.defaultdict(list)
    home_pattern=re.compile('/'+'home'+r'/[A-Za-z0-9_.-]+/')
    windows_home=re.compile(r'[A-Za-z]:[\\/]+Users[\\/]+[A-Za-z0-9_.-]+',re.I)
    private_ip=re.compile(r'\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b')
    token=re.compile(r'(?:ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|AKIA[0-9A-Z]{16}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)')
    device_id=re.compile(r'/dev/serial/' + r'by-id/[A-Za-z0-9_.:-]{12,}')
    for p in all_files:
        rel=p.relative_to(ROOT).as_posix();data=p.read_bytes();total+=len(data)
        if p.is_symlink():errors.append({'path':rel,'kind':'symlink_requires_distribution_review'})
        digest=hashlib.sha256(data).hexdigest();hashes[rel]=digest
        if data and p.name!='__init__.py':duplicates[digest].append(rel)
        if len(data)>20*1024*1024:warnings.append({'path':rel,'kind':'large_file_over_20_MiB','bytes':len(data)})
        if p.suffix.lower() in {'.urdf','.xacro','.stl','.dae','.usd','.usda','.usdc','.bundle','.bag','.pem','.key','.pfx'}:
            errors.append({'path':rel,'kind':'restricted_or_private_asset_requires_review'})
        if p.suffix not in TEXT_SUFFIXES and p.name not in {'LICENSE','.gitignore','.gitattributes'}:continue
        try:text=data.decode('utf-8-sig')
        except UnicodeDecodeError:errors.append({'path':rel,'kind':'non_UTF8_text'});continue
        if any(ord(c)<32 and c not in '\r\n\t' or c=='\ufffd' for c in text):
            errors.append({'path':rel,'kind':'corrupt_or_control_text'})
        if p.suffix=='.py':
            try:ast.parse(text,filename=rel);syntax_count+=1
            except SyntaxError as e:errors.append({'path':rel,'kind':'syntax','line':e.lineno,'message':e.msg})
        if p.suffix=='.json':
            try:json.loads(text)
            except ValueError as e:errors.append({'path':rel,'kind':'JSON','message':str(e)})
        for line_number,line in enumerate(text.splitlines(),1):
            for name,pattern in [('private_home',home_pattern),('Windows_user_path',windows_home),('private_IP',private_ip),('secret_marker',token),('stable_lab_device_identifier',device_id)]:
                if pattern.search(line):errors.append({'path':rel,'line':line_number,'kind':name})
        if p.suffix=='.md':
            targets=re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',text)+re.findall(r'<img\b[^>]*\bsrc=["\']([^"\']+)',text)
            for target in targets:
                target=target.strip().split(' "',1)[0].strip('<>')
                parsed=urlsplit(target)
                if parsed.scheme or parsed.netloc:continue
                local=(p.parent/unquote(parsed.path)).resolve() if parsed.path else p.resolve()
                links+=1
                if not local.is_relative_to(ROOT) or not local.exists():errors.append({'path':rel,'target':target,'kind':'broken_or_external_local_reference'})
                elif parsed.fragment and local.suffix=='.md':
                    if unquote(parsed.fragment) not in markdown_anchors(local.read_text(encoding='utf-8-sig')):
                        errors.append({'path':rel,'target':target,'kind':'broken_heading_reference'})
    with (ROOT/'provenance/source_inventory.csv').open(encoding='utf-8-sig',newline='') as stream:
        imported=list(csv.DictReader(stream))
    seen=set()
    for record in imported:
        rel=record['candidate_path']
        if rel in seen:errors.append({'path':rel,'kind':'duplicate_provenance_record'})
        seen.add(rel)
        if hashes.get(rel)!=record['candidate_sha256']:errors.append({'path':rel,'kind':'candidate_provenance_hash_mismatch'})
    frozen=json.loads((ROOT/'src/rgbd_servoing/robot/config/frozen_A6_A7_A8_source_manifest.json').read_text(encoding='utf-8'))
    for key,record in frozen['sources'].items():
        if hashes.get(record['path'])!=record['sha256']:errors.append({'source_key':key,'kind':'portable_frozen_source_hash_mismatch'})
    with (ROOT/'provenance/publication_approvals.csv').open(encoding='utf-8-sig',newline='') as stream:
        approvals=list(csv.DictReader(stream))
        known={'APPROVED','NOT_APPLICABLE','REVIEW_REQUIRED','PENDING'}
        for row in approvals:
            if row['status'] not in known:errors.append({'id':row['id'],'kind':'unknown_publication_decision'})
        pending=[row['id'] for row in approvals if row['status'] not in ['APPROVED','NOT_APPLICABLE']]
    if not (ROOT/'LICENSE').read_text(encoding='utf-8').startswith('MIT License'):
        errors.append({'kind':'software_licence_mismatch'})
    if 'CC BY 4.0' not in (ROOT/'LICENSE-CONTENT.md').read_text(encoding='utf-8'):
        errors.append({'kind':'content_licence_missing'})
    return {'static_status':'PASS' if not errors else 'FAIL','files_checked':len(all_files),
            'python_syntax_files':syntax_count,'local_references_checked':links,'bytes_checked':total,
            'errors':errors,'warnings':warnings,
            'duplicate_content_groups':[paths for paths in duplicates.values() if len(paths)>1],
            'imported_provenance_records':len(imported),'frozen_source_entries_checked':len(frozen['sources']),
            'pending_publication_decisions':pending,'publication_ready':not errors and not pending,
            'scope':'Static checks and scoped text patterns; no legal ownership certification, complete secret guarantee, hardware import or simulator execution.'}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--publication',action='store_true')
    args=parser.parse_args();result=check()
    output=ROOT/'build';output.mkdir(exist_ok=True)
    (output/'validation_report.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))
    return 1 if result['errors'] else (2 if args.publication and not result['publication_ready'] else 0)

if __name__=='__main__':sys.exit(main())
