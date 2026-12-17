"""Post hoc checks. Uses the default-fee, original-map, menu B capacity slice.
Recompute global action frequencies and risks within every workload resample.
Python 3.10+, standard library only. Input is the public compressed evidence.
"""
import csv, io, json, sys, math, random, statistics as st, zipfile
from collections import Counter, defaultdict
from itertools import permutations
from hashlib import sha256
from statistics import fmean as mean

def seed(*a):
    return int(sha256(json.dumps(a,separators=(',',':')).encode()).hexdigest()[:8],16)%2147483647
def run(archive):
    pr='runs/study2/'
    def load(x):
        return json.loads(archive.read(pr+x))
    def rows(x):
        with archive.open(pr+x) as f:
            for l in f:
                yield json.loads(l)
    sets=('counterfactual','terminal')
    cases=[r for r in rows('cases.jsonl') if r['price']=='center' and r['regime']=='capacity' and r['menu']=='unseen' and r['split']=='test']
    devices=list(dict.fromkeys(r['gpu'] for r in cases))
    blocks=sorted({r['block'] for r in cases})
    b={key:[r for r in cases if r['block']==key] for key in blocks}
    ops=['keep','ship1','ship2','probe1','probe2','ask']
    risk=[[mean(1-r['expected'][a] for r in bb) for a in ops] for bb in b.values()]
    ar=load("config.json")
    per_block = len(devices) * len(ar["priors"])
    assert devices and all(len(v) == per_block for v in b.values())
    predictions_per_block = per_block * len(ar["seeds"])
    def choose(r,s):
        x=s[r['case_id']]
        return min((r["mapping"][a] for a,y in zip("ABCDEF",x) if y==max(x)),key=lambda a:seed("tie",r["unit"],a))
    data={}
    for arm in sets:
        n=defaultdict(Counter)
        obs=defaultdict(list)
        guarded=defaultdict(list)
        for k in ar['seeds']:
            p=load('fits/1.5B/%s/%s/predictions.json'%(arm,k))
            for r in cases:
                a=choose(r,p)
                key=r["block"]
                n[key][a]+=1
                obs[key].append(1-r["expected"][a])
                guarded[key].append(1-r['expected']['keep' if a.startswith('ship') else a])
        assert all(sum(n[q].values())==predictions_per_block for q in blocks)
        data[arm]=[([n[q][a]/predictions_per_block for a in ops],mean(obs[q]),mean(guarded[q])) for q in blocks]
    def metrics(draw):
        losses=[mean(risk[j][a] for j in draw) for a in range(6)]
        vals={}
        for arm in sets:
            t=data[arm]
            overall=mean(t[j][1] for j in draw)
            guarded=mean(t[j][2] for j in draw)
            shuffled=sum(losses[a]*mean(t[j][0][a] for j in draw) for a in range(6))
            vals[arm]=dict(observed=overall,global_shuffle=shuffled,global_gain=shuffled-overall,deploy_to_keep=guarded)
        return vals,{key:vals[sets[0]][key]-vals[sets[1]][key] for key in vals[sets[0]]}
    ix=range(len(blocks))
    values,diff=metrics(ix)
    rng=random.Random(seed(ar["seed"],"blocks",len(ix)))
    draws=[metrics(rng.choices(ix,k=len(ix)))[1] for _ in range(5000)]
    ranges={k:st.quantiles([d[k] for d in draws],n=40,method='inclusive')[::38] for k in diff}
    assert abs(diff['observed']+0.0561002452683)<1e-10
    cnt=defaultdict(Counter)
    for r in rows('training_pairs.jsonl'):
        if r['regime']=='capacity':
            for arm in (*sets,'win','composition'):
                cnt[arm][r['action_a'] if r[arm]==r['a'] else r['action_b']]+=1
    assert cnt['composition']==cnt['counterfactual']
    # Match the published illustration by workload and displayed measurement.
    example, = [r for r in cases if r["block"]=="w03" and r["p"]==.2
                and r["features"]["preview"][0]==[191.69,808.02]]
    illustration={k:example[k] for k in ("worlds","expected")}
    device_no=devices.index(example["gpu"])+1
    illustration["case_id"]=example["case_id"].replace(example["gpu"], f"device{device_no}")
    illustration["prompt"]=example["prompt"].replace(f"GPU {example['family']}.", f"GPU device{device_no}.")
    return dict(regret=values,EU_minus_terminal=diff,block_95=ranges,capacity_training_winner_counts=cnt,
        illustration=illustration)

if __name__=='__main__':
    if not __debug__:raise SystemExit("Run without -O")
    with zipfile.ZipFile(sys.argv[1]) as z:
        print(json.dumps(run(z),sort_keys=True,indent=2,allow_nan=False))
