"""Reproduce the preregistered final experiment; timing is wall-clock, sequential."""
from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path
import platform
import random
import statistics as st
import time
from dataclasses import asdict

from knapsack_ga.generators import generate_instance
from knapsack_ga.genetic import GAConfig, run_ga
from knapsack_ga.hybrid import run_hybrid
from knapsack_ga.model import greedy_density, solve_dp, is_feasible, relative_gap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/followup'


def write_csv(name, rows):
    with (OUT / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); writer.writeheader(); writer.writerows(rows)


def timed(fn, inst):
    times = []
    for _ in range(3):
        start = time.perf_counter(); sol = fn(inst); times.append((time.perf_counter()-start)*1000)
    return sol, st.median(times)


def assert_solution(inst, best, optimum):
    assert best is not None and is_feasible(inst, best) and best.total_value <= optimum.total_value


def cluster_ci(diffs):
    """Mean of within-instance mean paired differences, resampling whole inputs."""
    vals = [st.mean(v) for v in diffs.values()]
    rng = random.Random(20261217)
    sample = sorted(st.mean(rng.choices(vals, k=len(vals))) for _ in range(5000))
    flat = [x for v in diffs.values() for x in v]
    return dict(instances=len(vals), pairs=len(flat), mean_delta=st.mean(vals), ci_low=sample[125], ci_high=sample[4874], wins=sum(x<0 for x in flat), ties=sum(x==0 for x in flat), losses=sum(x>0 for x in flat))


def compare(rows, first, second, *, key_fields, variant_field='variant'):
    lookup = {tuple(r[k] for k in key_fields): r for r in rows if r[variant_field]==second}
    diffs = {}
    for r in rows:
        if r[variant_field]!=first: continue
        ref = lookup[tuple(r[k] for k in key_fields)]
        diffs.setdefault(r['instance'], []).append(r['gap_pct']-ref['gap_pct'])
    return cluster_ci(diffs)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(118)
    scale, bases, mutation = [], [], []
    instances = []
    for n, weight, corr, i in itertools.product((200,500,1000),(20,100),('uncorrelated','strongly'),range(3)):
        seed = 118000+n*100+weight*10+i
        inst = generate_instance(n,corr,max_weight=weight,capacity_ratio=.25,seed=seed,name=f'scale_{n}_{weight}_{corr}_{i}')
        opt, dp_ms = timed(solve_dp,inst); gr, gr_ms = timed(greedy_density,inst)
        base = dict(instance=inst.name,n=n,max_weight=weight,correlation=corr,instance_seed=seed,capacity=inst.capacity,opt_value=opt.total_value,greedy_value=gr.total_value,dp_ms=dp_ms,greedy_ms=gr_ms)
        bases.append(base); instances.append(dict(name=inst.name,capacity=inst.capacity,items=[asdict(x) for x in inst.items]))
        order=list(itertools.product(('evaluations','time'),('greedy_uniform','hybrid'),range(3))); rng.shuffle(order)
        for mode, variant, run_seed in order:
            cfg=GAConfig(population_size=40,max_evaluations=2000 if mode=='evaluations' else 1000000000,initialization='greedy_mixed',crossover='uniform',seed=run_seed)
            if variant=='hybrid':
                result=run_hybrid(inst,cfg,time_limit=.15 if mode=='time' else None); ga=result.ga; best=result.best; elapsed=result.elapsed_seconds; swaps=result.swaps; checks=result.swap_checks
            else:
                ga=run_ga(inst,cfg,deadline=time.perf_counter()+.15 if mode=='time' else None); best=ga.best; elapsed=ga.elapsed_seconds; swaps=checks=0
            assert_solution(inst,best,opt)
            assert best.total_value>=gr.total_value
            scale.append(dict(**base,mode=mode,variant=variant,run_seed=run_seed,evaluations=ga.evaluations,ga_value=ga.best.total_value,best_value=best.total_value,best_weight=best.total_weight,gap_pct=relative_gap(opt.total_value,best.total_value),elapsed_ms=elapsed*1000,swaps=swaps,swap_checks=checks))
        print('scale',inst.name,flush=True)
    write_csv('scale_runs.csv',scale);write_csv('scale_baselines.csv',bases)
    for n,corr,i in itertools.product((100,200),('uncorrelated','strongly'),range(2)):
        seed=119000+n*10+i
        inst=generate_instance(n,corr,capacity_ratio=.25,seed=seed,name=f'mutation_{n}_{corr}_{i}')
        opt=solve_dp(inst); instances.append(dict(name=inst.name,capacity=inst.capacity,items=[asdict(x) for x in inst.items]))
        order=list(itertools.product((1000,4000),(0,5,10,25),range(3)));rng.shuffle(order)
        for budget,window,run_seed in order:
            cfg=GAConfig(population_size=40,max_evaluations=budget,mutation_mode='adaptive' if window else 'fixed',stagnation_window=window or 25,seed=run_seed)
            ga=run_ga(inst,cfg);best=ga.best;assert_solution(inst,best,opt)
            history=ga.history[1:]; activated=sum(x.mutation_rate>1/n+1e-12 for x in history)
            mutation.append(dict(instance=inst.name,n=n,correlation=corr,instance_seed=seed,capacity=inst.capacity,opt_value=opt.total_value,budget=budget,variant=str(window),run_seed=run_seed,best_value=best.total_value,best_weight=best.total_weight,evaluations=ga.evaluations,gap_pct=relative_gap(opt.total_value,best.total_value),elapsed_ms=ga.elapsed_seconds*1000,active_fraction=activated/max(1,len(history))))
        print('mutation',inst.name,flush=True)
    write_csv('mutation_runs.csv',mutation)
    (OUT/'instances.json').write_text(json.dumps(instances,ensure_ascii=False,indent=2))
    with (ROOT/'results/kplib/runs.csv').open() as f:
        kplib=list(csv.DictReader(f));
    for r in kplib:r['gap_pct']=float(r['gap_pct'])
    stats={'kplib':compare(kplib,'greedy_uniform','greedy_seeded',key_fields=['instance','run_seed']), 'scale':{},'mutation':{}}
    for mode in ('evaluations','time'):
        sub=[r for r in scale if r['mode']==mode]
        stats['scale'][mode]=compare(sub,'hybrid','greedy_uniform',key_fields=['instance','run_seed'])
    for budget in (1000,4000):
        sub=[r for r in mutation if r['budget']==budget]
        stats['mutation'][str(budget)]={str(w):compare(sub,str(w),'0',key_fields=['instance','run_seed']) for w in (5,10,25)}
    (OUT/'statistics.json').write_text(json.dumps(stats,indent=2))
    (OUT/'manifest.json').write_text(json.dumps(dict(platform=platform.platform(),python=platform.python_version(),scale_instances=36,scale_runs=len(scale),mutation_instances=8,mutation_runs=len(mutation),time_limit_ms=150,hybrid_time_reserve=.2,bootstrap_reps=5000,bootstrap_seed=20261217,order_seed=118),indent=2))
    print(json.dumps(stats,indent=2),flush=True)

if __name__=='__main__': main()
