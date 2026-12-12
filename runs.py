# runs.py — cached encoder runs (pickle in out/hw2/cache)
import os, pickle
import hybrid
os.makedirs("out/hw2/cache", exist_ok=True)
def get_run(q, domain, drift=False, nf=10):
    p = f"out/hw2/cache/{domain}_q{q}_{'open' if drift else 'closed'}_n{nf}.pkl"
    if os.path.exists(p):
        return pickle.load(open(p, 'rb'))
    fr = hybrid.encode_sequence(nf, q, domain, drift=drift)
    pickle.dump(fr, open(p, 'wb'))
    return fr
