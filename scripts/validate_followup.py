"""Audit saved follow-up data, including exact optima and fixed-budget replays."""
from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path
import math
from collections import defaultdict

from knapsack_ga.generators import generate_instance
from knapsack_ga.genetic import GAConfig, run_ga
from knapsack_ga.hybrid import run_hybrid
from knapsack_ga.model import solve_dp, greedy_density, relative_gap
from run_followup import compare

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/followup'


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def keys(rows, fields):
    return {tuple(r[k] for k in fields) for r in rows}


def main():
    scale = read(OUT/'scale_runs.csv')
    mutation = read(OUT/'mutation_runs.csv')
    bases = read(OUT/'scale_baselines.csv')
    raw = json.loads((OUT/'instances.json').read_text())
    manifest = json.loads((OUT/'manifest.json').read_text())
    assert len(raw) == 44 and len({r['name'] for r in raw}) == 44
    assert len(scale) == manifest['scale_runs'] == 432
    assert len(mutation) == manifest['mutation_runs'] == 192
    assert len(bases) == manifest['scale_instances'] == 36
    scale_names = {r['instance'] for r in bases}
    mutation_names = {r['instance'] for r in mutation}
    assert len(mutation_names) == 8 and not (scale_names & mutation_names)
    assert keys(scale, ('instance','mode','variant','run_seed')) == set(itertools.product(
        scale_names, ('evaluations','time'), ('greedy_uniform','hybrid'), ('0','1','2')))
    assert keys(mutation, ('instance','budget','variant','run_seed')) == set(itertools.product(
        mutation_names, ('1000','4000'), ('0','5','10','25'), ('0','1','2')))
    assert len(keys(scale, ('instance','mode','variant','run_seed'))) == len(scale)
    assert len(keys(mutation, ('instance','budget','variant','run_seed'))) == len(mutation)
    saved = {r['name']:r for r in raw}
    representative = {r['instance']:r for r in scale+mutation}
    insts = {}
    optimal = {}
    for name,r in representative.items():
        inst = generate_instance(int(r['n']), r['correlation'], max_weight=int(r.get('max_weight',100)),
                                 capacity_ratio=.25, seed=int(r['instance_seed']), name=name)
        assert inst.capacity == int(r['capacity']) == saved[name]['capacity']
        assert [(a.weight,a.value) for a in inst.items] == [(a['weight'],a['value']) for a in saved[name]['items']]
        opt=solve_dp(inst)
        assert opt.total_value == int(r['opt_value'])
        insts[name] = inst
        optimal[name] = opt.total_value
    for r in bases:
        assert int(r['opt_value']) == optimal[r['instance']]
        assert greedy_density(insts[r['instance']]).total_value == int(r['greedy_value'])
    for row in scale+mutation:
        best = int(row['best_value'])
        opt = optimal[row['instance']]
        assert 0 <= best <= opt == int(row['opt_value'])
        assert 0 <= int(row['best_weight']) <= int(row['capacity'])
        assert math.isclose(float(row['gap_pct']), relative_gap(opt,best), abs_tol=1e-10)
        assert float(row['elapsed_ms']) >= 0
        row['gap_pct'] = float(row['gap_pct'])
        if 'mode' in row:
            assert int(row['ga_value']) <= best
            assert int(row['greedy_value']) <= int(row['ga_value'])
            if row['mode']=='evaluations': assert int(row['evaluations'])==2000
        else:
            assert int(row['evaluations']) == int(row['budget'])
            assert 0<=float(row['active_fraction'])<=1
    fixed = {(r['instance'],r['run_seed'],r['variant']):r for r in scale if r['mode']=='evaluations'}
    for (name,seed,variant),r in fixed.items():
        if variant=='hybrid':
            b=fixed[(name,seed,'greedy_uniform')]
            assert r['ga_value'] == b['best_value']
            assert int(r['best_value']) >= int(b['best_value'])
    for name in sorted(scale_names)[::12]:
        for v in ('greedy_uniform','hybrid'):
            cfg=GAConfig(population_size=40,max_evaluations=2000,initialization='greedy_mixed',crossover='uniform',seed=0)
            out=run_ga(insts[name],cfg) if v=='greedy_uniform' else run_hybrid(insts[name],cfg)
            r=fixed[(name,'0',v)]
            assert out.best.total_value==int(r['best_value']) and out.best.total_weight==int(r['best_weight'])
    for w in ('0','5','10','25'):
        name=sorted(mutation_names)[0]
        r=next(r for r in mutation if (r['instance'],r['budget'],r['variant'],r['run_seed'])==(name,'4000',w,'0'))
        cfg=GAConfig(population_size=40,max_evaluations=4000,mutation_mode='adaptive' if w!='0' else 'fixed',stagnation_window=int(w) or 25,seed=0)
        out=run_ga(insts[name],cfg)
        assert out.best.total_value==int(r['best_value']) and out.best.total_weight==int(r['best_weight'])
    kplib=read(ROOT/'results/kplib/runs.csv')
    for r in kplib: r['gap_pct']=float(r['gap_pct'])
    stats={'kplib':compare(kplib,'greedy_uniform','greedy_seeded',key_fields=['instance','run_seed']), 'scale':{},'mutation':{}}
    for mode in ('evaluations','time'):
        stats['scale'][mode]=compare([r for r in scale if r['mode']==mode], 'hybrid','greedy_uniform',key_fields=['instance','run_seed'])
    for budget in ('1000','4000'):
        stats['mutation'][budget]={w:compare([r for r in mutation if r['budget']==budget],w,'0',key_fields=['instance','run_seed']) for w in ('5','10','25')}
    assert stats==json.loads((OUT/'statistics.json').read_text())
    print('624 rows, 44 reconstructed inputs and exact optima, 108 fixed pairs, 10 deterministic replays, bootstrap statistics: OK')


if __name__=='__main__':
    main()
