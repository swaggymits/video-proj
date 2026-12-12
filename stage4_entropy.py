# Stage 4: entropy of run-level-last symbols: empirical entropy, Huffman, Exp-Golomb (DCT domain)
import numpy as np, json
import runs, entropy2
out = {}
print(" Q  | symbols | distinct | entropy | Huffman | ExpGolomb | Huff-H | EG-H   [bits/symbol]")
for q in (4, 8, 16, 32):
    fr = runs.get_run(q, 'dct')
    tr = [t for f in fr for t in f['triples']]
    s = entropy2.symbol_stats(tr)
    print(f"{q:3d} | {s['n_symbols']:7d} | {s['n_distinct']:8d} | {s['entropy']:7.3f} | {s['huffman']:7.3f} | {s['expgolomb']:9.3f} | {s['huffman']-s['entropy']:6.3f} | {s['expgolomb']-s['entropy']:6.3f}")
    assert s['entropy'] <= s['huffman'] < s['entropy'] + 1
    top = s['counter'].most_common(5)
    print("      top symbols:", [(k, round(v / s['n_symbols'], 3)) for k, v in top])
    out[q] = {k: v for k, v in s.items() if k not in ('counter', 'lengths')}
json.dump(out, open("out/hw2/stage4_entropy.json", "w"), indent=1)
