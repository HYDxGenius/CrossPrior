"""Run the manifest on the local GPUs: several runs per GPU, priority order, skip finished runs, resume crashed ones.
A run is finished when logs/<run>.out contains FINAL_METRICS. Restarting this script is always safe (configs use
resume: True, so an interrupted run continues from its latest_model.pth).

usage: python tools/run_queue.py [--groups P1_main_ours,P2_baseline,...] [--gpus 0,1] [--per-gpu N] [--nw 4] [--dry]
Placeholders in configs/: __DATA__ (data_dir), __WEIGHTS__ (weights dir), __NW__ (dataloader workers)."""
import argparse, os, re, subprocess, sys, time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument('--manifest', default=os.path.join(REPO, 'manifest.tsv'))
ap.add_argument('--groups', default='', help='comma list; default = every group, in priority order')
ap.add_argument('--runs', default='', help='comma list of run names (overrides --groups)')
ap.add_argument('--gpus', default='', help='default: all visible GPUs')
ap.add_argument('--per-gpu', type=int, default=0, help='concurrent runs per GPU; default from GPU memory')
ap.add_argument('--nw', type=int, default=4, help='dataloader workers per run (CPU-bound: ~3-4 CPUs per run)')
ap.add_argument('--data', default=os.environ.get('FGSSL_DATA', os.path.join(REPO, 'data', 'fgssl')))
ap.add_argument('--weights', default=os.environ.get('FGSSL_WEIGHTS', os.path.join(REPO, 'weights')))
ap.add_argument('--drop-best', action='store_true', help='also delete model_best.pth after the sealed test is written')
ap.add_argument('--dry', action='store_true')
a = ap.parse_args()

rows = [l.rstrip('\n').split('\t') for l in open(a.manifest)][1:]
if a.runs:
    want = a.runs.split(','); rows = [r for r in rows if r[0] in want]
elif a.groups:
    g = a.groups.split(','); rows = [r for r in rows if r[1] in g]
rows.sort(key=lambda r: int(r[2]))                     # stable: manifest order inside a priority
_noconf = [r[0] for r in rows if not os.path.exists(os.path.join(REPO, 'configs', r[0] + '.yaml'))]
rows = [r for r in rows if r[0] not in _noconf]      # script / ported-code rows: run by their own tools (REPRODUCE.md)
if _noconf:
    print(f'{len(_noconf)} manifest rows have no train.py config (script / port rows) and are skipped here', flush=True)
LOG = os.path.join(REPO, 'logs'); SITE = os.path.join(REPO, 'configs_site'); SAVE = os.path.join(REPO, 'code', 'saved_models', 'cub_ssl_bench')
os.makedirs(LOG, exist_ok=True); os.makedirs(SITE, exist_ok=True)


def done(run):
    f = os.path.join(LOG, run + '.out')
    return os.path.exists(f) and 'FINAL_METRICS' in open(f, errors='ignore').read()


def gpus():
    if a.gpus:
        return [int(x) for x in a.gpus.split(',')]
    out = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.total', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True).stdout.strip().splitlines()
    return [int(l.split(',')[0]) for l in out]


def per_gpu():
    if a.per_gpu:
        return a.per_gpu
    out = subprocess.run(['nvidia-smi', '--query-gpu=memory.total', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True).stdout.split()
    gb = min(int(x) for x in out) / 1024
    return max(1, min(3, int(gb // 40)))   # one run peaks well under 24 GB (fits an A10); stay conservative


def site_cfg(run):
    t = open(os.path.join(REPO, 'configs', run + '.yaml')).read()
    t = t.replace('__DATA__', a.data).replace('__WEIGHTS__', a.weights).replace('__NW__', str(a.nw))
    p = os.path.join(SITE, run + '.yaml'); open(p, 'w').write(t); return p


todo = [r[0] for r in rows if not done(r[0])]
G = gpus(); K = per_gpu()
print(f'{len(rows)} runs selected, {len(todo)} to do; GPUs {G} x {K} slots', flush=True)
if a.dry:
    print('\n'.join(todo)); sys.exit()
env0 = dict(os.environ, FGSSL_WEIGHTS=a.weights, PYTHONUNBUFFERED='1')
_netrc = os.path.expanduser('~/.netrc')
_logged_in = bool(os.environ.get('WANDB_API_KEY')) or (os.path.exists(_netrc) and 'api.wandb.ai' in open(_netrc).read())
if 'WANDB_MODE' not in env0 and not _logged_in:
    env0['WANDB_MODE'] = 'offline'                     # still logged locally; `wandb sync` later
slots = {(g, k): None for g in G for k in range(K)}
tries = {}
while todo or any(slots.values()):
    for s, p in slots.items():                         # reap
        if p is not None and p[1].poll() is not None:
            run, proc = p; slots[s] = None
            d = os.path.join(SAVE, run)
            if done(run):
                if os.path.exists(os.path.join(d, 'SEALED_test.json')):
                    for f in ['latest_model.pth'] + (['model_best.pth'] if a.drop_best else []):
                        if os.path.exists(os.path.join(d, f)):
                            os.remove(os.path.join(d, f))
                m = re.search(r'FINAL_METRICS (.*)', open(os.path.join(LOG, run + '.out')).read())
                print(f'[{time.strftime("%F %T")}] DONE {run} {m.group(1)}', flush=True)
            else:
                tries[run] = tries.get(run, 0) + 1
                print(f'[{time.strftime("%F %T")}] FAILED {run} (exit {proc.returncode}, try {tries[run]}); '
                      f'see logs/{run}.out', flush=True)
                if tries[run] < 2:
                    todo.insert(0, run)                # retry once; resume: True picks up latest_model.pth
    for s in slots:                                    # launch
        if slots[s] is None and todo:
            run = todo.pop(0)
            env = dict(env0, CUDA_VISIBLE_DEVICES=str(s[0]))
            out = open(os.path.join(LOG, run + '.out'), 'a')
            proc = subprocess.Popen([sys.executable, 'train.py', '--c', site_cfg(run)], cwd=os.path.join(REPO, 'code'),
                                    env=env, stdout=out, stderr=subprocess.STDOUT)
            slots[s] = (run, proc)
            print(f'[{time.strftime("%F %T")}] START {run} on GPU {s[0]}', flush=True)
            time.sleep(60)                             # stagger: the zero-shot / prototype init is GPU-heavy
    time.sleep(30)
print('queue empty', flush=True)
