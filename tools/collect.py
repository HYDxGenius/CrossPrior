"""Collect VALIDATION results from logs/*.out into results_val.tsv and compare with the reference values in
manifest.tsv. Never opens SEALED_test.json (sealed test numbers are read only once, after the method freeze, by the
authors). Also packs every SEALED_test.json + log into results_bundle.tgz for sending back.
usage: python tools/collect.py"""
import os, re, json, tarfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = [l.rstrip('\n').split('\t') for l in open(os.path.join(REPO, 'manifest.tsv'))][1:]
out = ['run\tgroup\tstatus\tval_last\tval_best\tbest_it\tref_last\tdiff_last']
n_done = 0; big = []
for run, grp, _, rb, rl, site in rows:
    f = os.path.join(REPO, 'logs', run + '.out')
    st, vl, vb, bi, df = 'todo', '', '', '', ''
    if os.path.exists(f):
        s = open(f, errors='ignore').read()
        m = re.search(r'FINAL_METRICS (.*)', s)
        if m:
            d = json.loads(m.group(1)); st = 'done'; n_done += 1
            vl, vb, bi = d['acc_last'], d['acc_best'], d['best_it']
            if rl:
                df = round(vl - float(rl), 2)
                if abs(df) > 3.0:
                    big.append((run, vl, rl, df))
        elif re.search(r'Traceback|CUDA out of memory|Killed', s):
            st = 'error'
        else:
            st = 'running/partial'
    out.append(f'{run}\t{grp}\t{st}\t{vl}\t{vb}\t{bi}\t{rl}\t{df}')
open(os.path.join(REPO, 'results_val.tsv'), 'w').write('\n'.join(out) + '\n')
print(f'{n_done}/{len(rows)} runs done -> results_val.tsv')
if big:
    print('runs that differ from the reference by > 3 points (seed noise on CUB-1shot is ~2-4 points):')
    for r in big:
        print('  ', *r)
with tarfile.open(os.path.join(REPO, 'results_bundle.tgz'), 'w:gz') as T:
    T.add(os.path.join(REPO, 'results_val.tsv'), 'results_val.tsv')
    for run, *_ in rows:
        lf = os.path.join(REPO, 'logs', run + '.out')
        if os.path.exists(lf):
            T.add(lf, f'logs/{run}.out')
        for fn in ('SEALED_test.json', 'log.txt'):
            p = os.path.join(REPO, 'code', 'saved_models', 'cub_ssl_bench', run, fn)
            if os.path.exists(p):
                T.add(p, f'runs/{run}/{fn}')
print('packed results_bundle.tgz (logs + sealed files, unopened)')
