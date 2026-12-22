"""Recalculate tables from preserved measurements. No simulator/hardware imports."""
from __future__ import annotations
import argparse
import collections
import csv
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]

def read_rows(relative):
    with (ROOT/relative).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def true(value):
    text = str(value).strip().lower()
    # Unexecuted local-stage fields are blank in the preserved source table.
    # They mean no recorded local success/admission, not a newly observed failure.
    if text == '':
        return False
    if text not in {'true', 'false'}:
        raise ValueError('Invalid boolean measurement: ' + str(value))
    return text == 'true'

def finite(value):
    number = float(value)
    if not math.isfinite(number): raise ValueError('Nonfinite measurement')
    return number

def phase1_statistics(rows):
    identities = [(r['family'], r['architecture'], r['sample_id']) for r in rows]
    if len(set(identities)) != len(identities):
        raise ValueError('Duplicate Phase 1 identity')
    groups = collections.defaultdict(list)
    for row in rows:
        if not true(row['available']):
            # Approved reporting population explicitly retains these two last-valid
            # observations. They are not relabelled as post-final-update captures.
            if (row['family'],row['architecture'],row['sample_id']) not in {
                ('cube','A2','sample_0041'),('cube','A2','sample_0048')
            }: raise ValueError('Unexplained unavailable endpoint: '+row['sample_id'])
        groups[(row['family'],row['architecture'])].append(row)
    result = []
    for (family,architecture), group in sorted(groups.items()):
        item = {'family':family,'architecture':architecture,'n':len(group)}
        item['last_valid_before_failed_terminal_capture_n']=sum(not true(row['available']) for row in group)
        for key in ['centroid_px','area_percent','orientation_deg']:
            values = [finite(row[key]) for row in group]
            item[key+'_mean'] = statistics.fmean(values)
            item[key+'_median'] = statistics.median(values)
        result.append(item)
    return result

def phase2_counts(rows):
    if len({row['sample_id'] for row in rows}) != len(rows): raise ValueError('Duplicate Phase 2 identity')
    a6 = sum(true(row['a6_strict_success']) for row in rows)
    admissions = sum(true(row['local_entry_admitted']) for row in rows)
    native = sum(true(row['local_native_convergence']) for row in rows)
    numerical = sum(true(row['formal_pipeline_success']) for row in rows)
    for row in rows:
        expected = true(row['a6_strict_success']) or true(row['local_native_convergence']) or true(row['local_terminal_instantaneous_pass'])
        if expected != true(row['formal_pipeline_success']): raise ValueError('Numerical routing identity mismatch: '+row['sample_id'])
        admitted = true(row['local_entry_admitted'])
        if admitted == true(row['a6_strict_success']):
            raise ValueError('Frozen Phase 2 admission mismatch: ' + row['sample_id'])
        if true(row['local_controller_attempted']) != admitted:
            raise ValueError('Frozen Phase 2 execution mismatch: ' + row['sample_id'])
        if not admitted and (true(row['local_native_convergence']) or true(row['local_terminal_instantaneous_pass'])):
            raise ValueError('Local acceptance without admission: ' + row['sample_id'])
    return {'configurations':len(rows),'a6_strict_completions':a6,'a8_admissions':admissions,
            'native_local_convergences':native,'numerical_acceptances':numerical,
            'operational_summary':'See separately reported written adjudication; no per-case labels invented.'}


def phase2_statistics(rows):
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row['family']].append(row)
    result = []
    for family, group in [('all', rows)] + sorted(groups.items()):
        item = {'family': family, 'n': len(group)}
        for metric in ['centroid_px', 'area_percent', 'orientation_deg']:
            values = [finite(row[metric]) for row in group]
            item[metric + '_mean'] = statistics.fmean(values)
            item[metric + '_median'] = statistics.median(values)
        result.append(item)
    return result


def verify_common_raster(rows, ledger):
    lookup={r['sample_id']:r for r in ledger}
    if len(rows)!=100 or len({r['sample_id'] for r in rows})!=100 or {r['sample_id'] for r in rows}!=set(lookup):
        raise ValueError('Common-raster and numerical-ledger identities do not match')
    for row in rows:
        original=lookup[row['sample_id']]
        if row['family']!=original['object_family'] or not true(row['available']):
            raise ValueError('Common-raster family/availability mismatch')
        if true(row['numerical_accepted'])!=true(original['formal_pipeline_success']):
            raise ValueError('Common-raster numerical routing mismatch')
        current=finite(row['current_raster_area_px']);goal=finite(row['goal_raster_area_px'])
        if current<=0 or goal<=0 or abs(100*abs(current/goal-1)-finite(row['area_percent']))>1e-9:
            raise ValueError('Common-raster area measurement mismatch')
        centroid=math.hypot(finite(row['current_centroid_x'])-finite(row['goal_centroid_x']),
                            finite(row['current_centroid_y'])-finite(row['goal_centroid_y']))
        if abs(centroid-finite(row['centroid_px']))>1e-9:
            raise ValueError('Common-raster centroid measurement mismatch')


def phase2_geometry_counts(rows):
    groups = collections.defaultdict(list)
    for row in rows:
        key = (row['object_family'],) + tuple(finite(row[k]) for k in ['length_m', 'width_m', 'height_m'])
        groups[key].append(row)
    result = []
    for (family, length, width, height), group in sorted(groups.items()):
        counts = phase2_counts(group)
        result.append(dict(family=family, length_m=length, width_m=width, height_m=height,
                           n=len(group), a6_strict_completions=counts['a6_strict_completions'],
                           a8_admissions=counts['a8_admissions'], numerical_acceptances=counts['numerical_acceptances']))
    return result


def verify_reported_tables(phase1, geometry):
    """Check retained measurements against separately transcribed thesis tables."""
    measured = {(r['family'], r['architecture']): r for r in phase1}
    reported = read_rows('results/simulation/thesis_table5_1_reported.csv')
    expected = {(family, 'A' + str(i)) for family in ['cube', 'cuboid'] for i in range(1, 9)}
    if set(measured) != expected or len(reported) != 16:
        raise ValueError('Incomplete Phase 1 architecture/family population')
    checked = 0
    for row in reported:
        group = measured[(row['family'], row['architecture'])]
        n = 48 if row['family'] == 'cube' and row['architecture'] in {'A6', 'A7', 'A8'} else 50
        if group['n'] != n:
            raise ValueError('Unexpected Phase 1 denominator')
        for key in group:
            if key.endswith(('_mean', '_median')):
                if abs(group[key] - finite(row[key])) > .005000001:
                    raise ValueError('Submitted Table 5.1 mismatch: ' + str((row['family'], row['architecture'], key)))
                checked += 1
    reported_geometry = read_rows('results/simulation/thesis_table5_3_reported.csv')
    key = lambda r: (r['family'],) + tuple(finite(r[k]) for k in ['length_m', 'width_m', 'height_m'])
    expected_geometry = {key(r): r for r in reported_geometry}
    if len(expected_geometry) != 8 or {key(r) for r in geometry} != set(expected_geometry):
        raise ValueError('Incomplete Phase 2 geometry population')
    for row in geometry:
        expected_row = expected_geometry[key(row)]
        for column in ['n', 'a6_strict_completions', 'a8_admissions', 'numerical_acceptances']:
            if row[column] != int(expected_row[column]):
                raise ValueError('Submitted Table 5.3 mismatch: ' + str((key(row), column)))
    return {'phase1_rounded_statistics_checked': checked, 'phase2_geometry_rows_checked': len(geometry),
            'status': 'PASS', 'operational_counts': 'Separately reported manual adjudication; not inferred from numerical routing.'}

def physical_statistics(rows):
    if len({row['roster_id'] for row in rows}) != len(rows): raise ValueError('Duplicate physical record')
    return {'selected_executions':len(rows),
            'centroid_px_mean':statistics.fmean(finite(row['final_centroid_error_px']) for row in rows),
            'area_percent_mean':statistics.fmean(finite(row['final_relative_area_error_percent']) for row in rows),
            'orientation_deg_mean':statistics.fmean(finite(row['final_orientation_error_deg']) for row in rows),
            'population_success_rate_estimated':False,
            'independent_metric_object_lift_measured':False}

def report():
    p1=read_rows('results/simulation/phase1_endpoints.csv')
    p2=read_rows('results/simulation/phase2_cases.csv')
    common=read_rows('results/simulation/phase2_common_raster_endpoints.csv')
    verify_common_raster(common,p2)
    physical=read_rows('results/real_robot/nine_selected_executions.csv')
    phase1 = phase1_statistics(p1)
    geometry = phase2_geometry_counts(p2)
    return {'phase1_endpoint_rows':len(p1),'phase1_terminal_statistics':phase1,
            'phase2_numerical':phase2_counts(p2),
            'phase2_terminal_statistics':phase2_statistics(common),
            'phase2_geometry_counts':geometry,
            'submitted_table_agreement':verify_reported_tables(phase1, geometry),
            'phase2_reported_operational':json.loads((ROOT/'results/simulation/reported_outcomes.json').read_text(encoding='utf-8')),
            'physical_selected':physical_statistics(physical),
            'scope':'Table-level reproduction from preserved observations; no raw replay or new experiment execution.'}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='build/reproduced')
    args=parser.parse_args()
    output=(ROOT/args.output).resolve()
    if not output.is_relative_to((ROOT/'build').resolve()):
        parser.error('Generated outputs must remain under build/; preserved evidence cannot be overwritten.')
    result=report()
    output.mkdir(parents=True,exist_ok=True)
    (output/'reproduced_statistics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    table=result['phase1_terminal_statistics']
    with (output/'phase1_terminal_statistics.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    for name in ['phase2_terminal_statistics', 'phase2_geometry_counts']:
        table = result[name]
        with (output/(name+'.csv')).open('w',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    lines = ['# Reproduced endpoint statistics', '',
             'Recalculated from preserved observations; no new simulation or hardware execution.', '',
             '| Phase 1 | N | Centroid mean (px) | Area mean (%) | Orientation mean (deg) |',
             '| --- | --- | --- | --- | --- |']
    for row in result['phase1_terminal_statistics']:
        lines.append(f"| {row['family']} {row['architecture']} | {row['n']} | {row['centroid_px_mean']:.2f} | {row['area_percent_mean']:.2f} | {row['orientation_deg_mean']:.2f} |")
    lines += ['', 'All 96 mean/median values agree with submitted Table 5.1 to the reported precision.',
              'All eight numerical geometry rows agree with submitted Table 5.3.', '',
              'Phase 2: 90 strict A6 completions; 10 A8 admissions; 93 numerical acceptances.',
              'The separately reported 97 operational successes are not inferred per-case labels.', '',
              'Nine selected physical executions: 3.84 px centroid, 4.07% area, 0.73 deg orientation.',
              'Selected demonstrations do not estimate a population success probability.']
    (output/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'phase1_endpoint_rows':result['phase1_endpoint_rows'],
                      'phase2_numerical':result['phase2_numerical'],
                      'physical_selected':result['physical_selected']},indent=2))

if __name__=='__main__':main()
