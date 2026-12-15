"""Offline, read-only checks of cohort summaries. Use Python 3.10+ and NumPy 1.22+."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
EXT = 'data/followup/'
FS = EXT + 'identity_replay_'

def check(condition, label):
    if not condition:
        raise ValueError(label)

def rows(path):
    with (ROOT / path).open(newline='', encoding='utf8') as f:
        return list(csv.DictReader(f))

def run(script, *args):
    cmd = [sys.executable, '-B', script, *args]
    return subprocess.run(cmd, cwd=ROOT, text=True, check=True, stdout=subprocess.PIPE).stdout.strip()

def manifests():
    entries = (ROOT/'data/SHA256SUMS').read_text(encoding='utf8').splitlines()
    for entry in entries:
        digest, name = entry.split('  ', 1)
        source = (ROOT/name).resolve()
        check(ROOT in source.parents and hashlib.sha256(source.read_bytes()).hexdigest() == digest, name)
    print('Verified file digests:', len(entries))

def allocation():
    cells = rows(FS+'cross_source_allocation.csv')
    seen = set()
    for r in cells:
        ds, sel = r['dataset'], r['selector']
        n, ranked, random = {'Stieger2021': (3360, 843, 129), 'SHU_MI': (1000, 131, 51)}[ds]
        check((ds,sel) not in seen and sel in ('Random2','FS2','RandomMatched2','SimilarityMatched2'), r)
        seen.add((ds,sel))
        k = random if sel=='Random2' else ranked
        check(int(r['query_repeat_cells'])==n and int(r['history_trials_per_record'])==8 and
              int(r['history_trials_total'])==16 and r['shared_by_both_decoders']=='True', r)
        share = 8*k/(16*n)
        check(abs(k/n-float(r['own_record_inclusion']))<1e-12 and
              abs(share-float(r['own_history_trial_fraction']))<1e-12, r)
        print(f'{ds:12} {sel:20} {100*share:5.2f}% personal replay trials')
    check(len(seen)==8, 'Incomplete allocation table')
    levels = {(r['dataset'],r['learner'],r['selector']):float(r['balanced_accuracy_percent'])
              for r in rows(FS+'cross_levels.csv')}
    check(len(levels)==16,'Incomplete accuracy levels')
    for r in rows(FS+'standardized_effects.csv'):
        if r['role']=='component':
            ds, model = r['dataset'], r['learner']
            left, right = r['contrast'].split('_minus_')
            effect = levels[ds,model,left] - levels[ds,model,right]
            check(abs(effect-float(r['estimate']))<1e-10, r['contrast'])

def dependence():
    contrasts = rows('data/registered/contrasts.csv')
    original = {(r['contrast'],r['metric']):r for r in contrasts
                if r['system']=='P-FM' and r['kind']=='confirmatory'}
    revised = rows(EXT+'pfm_native_dependence.csv')
    check(len(original)==len(revised)==6,'Six REVE rows required')
    for r in revised:
        a = original.pop((r['contrast'],r['metric']))
        check(abs(float(a['est'])-float(r['est']))<1e-12,r['contrast'])
        check(abs(float(r['var_jack'])/float(r['var_boot'])-float(r['psi']))<1e-10, r['contrast'])
        for z in (a,r):
            se = float(z['se_boot'])*math.sqrt(max(1.,float(z['psi'])))
            est = float(z['est'])
            check(abs(se-float(z['se_adj']))<1e-12, r['contrast'])
            for name,q in [('ci95',.975),('ci90',.95)]:
                d = NormalDist().inv_cdf(q)*se
                check(abs(est-d-float(z[name+'_lo']))<1e-12 and
                      abs(est+d-float(z[name+'_hi']))<1e-12, (name, r['contrast']))
        if r['metric']=='bacc':
            print(f"{r['contrast']}  {100*est:+.2f} percentage points. Registered: {a['decision']}. "
                  f"Whole archive: {r['exploratory_rule_label']}.")
    for family in (list(filter(lambda r:r['metric']=='bacc',revised)),
                   list(filter(lambda r:r['metric']=='logprob',revised)),
                   [r for r in contrasts if r['system']=='P-FM' and
                    r['kind']=='confirmatory' and r['metric']=='bacc']):
        check(len(family)==3,'Incomplete Holm family')
        adj = 0
        for k, r in enumerate(sorted(family, key=lambda x:float(x['p']))):
            adj = max(adj,min(1.,(3-k)*float(r['p'])))
            check(abs(adj-float(r['p_holm']))<1e-12, r['contrast'])

def bands():
    with tempfile.TemporaryDirectory() as tmp:
        for script, comparison in [('summarize','cross_effects'),('summarize_standardized','standardized_effects')]:
            run('code/followup/identity_replay/'+script+'.py', '--repeats',FS+'repeats.csv',
                '--output',str(Path(tmp)/(script+'.csv')), '--check', FS+comparison+'.csv')
    cross = rows(FS+'standardized_effects.csv')
    def excludes(a,b):
        return int(float(a)>0 or float(b)<0)
    neural = json.loads(run('code/followup/replay_extension/check.py'))
    classical = json.loads(run('code/followup/classical_replay/check.py'))
    check(classical['accepted'], 'Classical checks')
    primary = {(r['dataset'],r['model'],r['comparison']): (r['sim_lo'],r['sim_hi'])
               for r in rows(EXT+'classical_replay/effects.csv')}
    scaled = {(d,m,p):(a,b) for d,m,p,a,b in classical['standardized']}
    check(primary.keys()==scaled.keys() and len(primary)==20, 'Classical interval key mismatch')
    counts = [(len(cross),*(sum(excludes(r[t+'_lo'],r[t+'_hi']) for r in cross)
                              for t in ['original_simultaneous95','standardized_simultaneous95']))]
    for key in ['identity','budget']:
        info = neural[key]
        counts.append((info['balanced_accuracy'],
                       *(info['intervals_excluding_zero'][t] for t in ['common95','standardized95'])))
    for comparisons in [('B-A','D-C'),('U-N','O-N','O-U')]:
        keys = [k for k in primary if k[-1] in comparisons]
        counts.append((len(keys), *(sum(excludes(*v[k]) for k in keys) for v in (primary,scaled))))
    check(counts==[(18,0,1),(30,0,2),(48,18,21),(8,0,1),(12,12,12)], counts)
    print('Family             Contrasts   Primary*    Standardized*')
    for name,(n,a,b) in zip(['Neural ranking','Source count','Step budget','Classic ranking','Classic history'],counts):
        print(f'{name:16} {n:10d} {a:10d} {b:14d}')
    print('* Number of simultaneous 95% intervals excluding zero within each family.')

if __name__ == '__main__':
    manifests()
    print(run('code/linkage/source_matched.py'))
    score = float(run('code/linkage/apply_identity_weights.py','2','1','0','2'))
    check(abs(score - 1.5788473043241154)<1e-12,'Weight example')
    print('Four-field score:',score)
    print(run('code/linkage/verify_identity.py'))
    allocation()
    dependence()
    bands()
    print('All checks passed.')
