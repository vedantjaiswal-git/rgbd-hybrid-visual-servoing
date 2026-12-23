"""Verify the cleanup's file dispositions, evidence and mechanical source relocation.

With --baseline, independently read original blobs from the preserved main
commit and compare their mechanically relocated ASTs. No historical script is
imported. Without it, the reviewed AST fingerprints remain portable in CI.
"""
from __future__ import annotations
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def relocated_source(old, new, text, plan):
    mapping, prefixes, names = (plan[k] for k in ('mapping', 'prefixes', 'names'))
    modules = {a[:-3].replace('/', '.'): b[4:-3].replace('/', '.')
               for a, b in mapping.items() if b and a.endswith('.py')}
    literals = {**prefixes, **{a: b for a, b in mapping.items()
                             if b and a not in plan['merged_files']}}
    literals.update({a + '.py': b + '.py' for a, b in names.items()})
    modules.update({a.replace('/', '.'): b[4:].replace('/', '.')
                    for a, b in prefixes.items()})
    pairs = dict(sorted({**modules, **literals}.items(), key=lambda item: -len(item[0])))
    text = re.sub('|'.join(re.escape(k) for k in pairs), lambda m: pairs[m[0]], text)
    for a, b in names.items():
        text = re.sub(r'(?<![\w])' + re.escape(a) + r'(?![\w])', b, text)
    text = text.replace('src/rgbd_servoing/robot.', 'rgbd_servoing.robot.')
    text = re.sub(r'(?m)^(from|import) src/rgbd_servoing/robot(\s)',
                  r'\1 rgbd_servoing.robot\2', text)
    text = text.replace('from utils.', 'from rgbd_servoing.simulation.cube.utils.')
    if old == 'ibvs/benchmark_phase1/run_phase1_paired_a3_a4_a5.py':
        # The archived A4 filename spans adjacent literals. Record the reviewed
        # path correction explicitly; ordinary text relocation missed it.
        text = re.sub(r'"run_geometric_selected_then_analytical_corner_ibvs_"\s*'
                      r'"geometry_adaptive_goal_v1.py"',
                      '"adaptive_corner_goal.py"', text)
    depth = len(Path(new).parts) - 1
    # One original ROOT denotes the robot package, rather than the repository.
    root_depth = 2 if old == 'phase3_real_robot/adapters/transforms/real_camera_transform.py' else depth
    text = re.sub(r'(\b(?:ROOT|REPO|REPO_ROOT|THESIS_WS)\s*=\s*Path\(__file__\)\.resolve\(\)\.parents\[)\d+(\])',
                  lambda m: m[1] + str(root_depth) + m[2], text)
    return re.sub(r'(THESIS_WS\s*=\s*THIS_DIR\.parents\[)\d+(\])',
                  lambda m: m[1] + str(depth - 1) + m[2], text)


def ast_digest(text):
    def canonical(node):
        if isinstance(node, ast.AST):
            # Python 3.12 adds an empty type_params field to definitions. Exclude
            # that empty field so the same 3.10-compatible source fingerprints
            # identically on both configured CI interpreters.
            return [type(node).__name__, [[key, canonical(value)]
                    for key, value in ast.iter_fields(node)
                    if not (key == 'type_params' and value == [])]]
        if isinstance(node, list):
            return [canonical(value) for value in node]
        return node
    return digest(json.dumps(canonical(ast.parse(text)), ensure_ascii=True,
                             separators=(',', ':'), default=repr).encode())


def check(baseline=False):
    plan = json.loads((ROOT/'provenance/cleanup_relocations.json').read_text())
    with (ROOT/'provenance/cleanup_disposition.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    errors = []
    if len(rows) != 254 or len({r['original_path'] for r in rows}) != 254:
        errors.append('Disposition must contain exactly 254 unique baseline files')
    evidence = sources = configurations = 0
    for row in rows:
        old, new = row['original_path'], row['current_path']
        if not new:
            if (ROOT/old).exists(): errors.append('Removed file still exists: ' + old)
            continue
        path = ROOT/new
        if not path.is_file():
            errors.append('Missing retained file: ' + new)
            continue
        if row['evidence'] == 'yes' or old in ('LICENSE', 'LICENSES/Robotiq-BSD-3-Clause.txt'):
            if digest(path.read_bytes()) != row['baseline_sha256']:
                errors.append('Changed evidence/notice: ' + new)
            evidence += row['evidence'] == 'yes'
        if row['reviewed_ast_sha256']:
            sources += 1
            if ast_digest(path.read_text(encoding='utf-8-sig')) != row['reviewed_ast_sha256']:
                errors.append('Changed reviewed source AST: ' + new)
            if baseline:
                original = subprocess.check_output(['git', 'show', plan['baseline']+':'+old], cwd=ROOT).decode('utf-8-sig')
                if ast_digest(relocated_source(old, new, original, plan)) != row['reviewed_ast_sha256']:
                    errors.append('Non-mechanical source change: ' + new)
        if baseline and new.endswith('.json') and old.startswith('phase3_real_robot/config/'):
            # Recorded scientific parameters remain byte values after removing
            # only text/path relocation; no gains, trajectories or limits change.
            if 'source_manifest' in old: continue
            original = subprocess.check_output(['git', 'show', plan['baseline']+':'+old], cwd=ROOT).decode('utf-8-sig')
            def numbers(obj):
                if isinstance(obj, dict): return [(k, numbers(v)) for k,v in obj.items()]
                if isinstance(obj, list): return [numbers(v) for v in obj]
                return obj if isinstance(obj, (int,float,bool)) or obj is None else '<text>'
            if numbers(json.loads(original)) != numbers(json.loads(path.read_text())):
                errors.append('Changed scientific configuration: ' + new)
            configurations += 1
    with (ROOT/'provenance/publication_approvals.csv').open(encoding='utf-8-sig', newline='') as stream:
        if any(len(row) != 4 for row in csv.reader(stream)):
            errors.append('Publication approval CSV must have four columns per row')
    for row in plan.get('additional_recovered_sources', []):
        path = ROOT/row['path']
        if (not path.is_file() or digest(path.read_bytes()) != row['candidate_sha256']
                or ast_digest(path.read_text()) != row['reviewed_ast_sha256']):
            errors.append('Changed recovered dependency: ' + row['path'])
    return dict(status='PASS' if not errors else 'FAIL', baseline=plan['baseline'],
                dispositions=len(rows), evidence_files=evidence, reviewed_source_asts=sources,
                recovered_dependencies=len(plan.get('additional_recovered_sources', [])),
                baseline_blob_comparison=baseline, scientific_configurations=configurations, errors=errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', action='store_true')
    result = check(parser.parse_args().baseline)
    print(json.dumps(result, indent=2))
    raise SystemExit(bool(result['errors']))
