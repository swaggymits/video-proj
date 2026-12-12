# Report assets for Assignment 2: extra statistics + tables (markdown) + distribution figure
import numpy as np, json, math, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter
import runs, entropy2, io_yuv
from expgolomb import ue_len, se_len
QS = (4, 8, 16, 32)
T = []
# Table 1: entropy
T.append("### Πίνακας 1 – Σύμβολα run–level–last (DCT, 10 frames)\n\n| Qstep | #σύμβολα | #διακριτά | Εντροπία H | Huffman | Exp-Golomb | Huff−H | EG−H | μηδενικοί συντ. |\n|---|---|---|---|---|---|---|---|---|")
stats = {}
for q in QS:
    fr = runs.get_run(q, 'dct'); s = entropy2.symbol_stats([t for f in fr for t in f['triples']]); stats[q] = s
    z = np.mean([ (f['lev'] == 0).mean() for f in fr])
    T.append(f"| {q} | {s['n_symbols']} | {s['n_distinct']} | {s['entropy']:.3f} | {s['huffman']:.3f} | {s['expgolomb']:.3f} | {s['huffman']-s['entropy']:.3f} | {s['expgolomb']-s['entropy']:.3f} | {z*100:.1f}% |")
# Table 2: RD (both residual-only and total bits = residual + modes/MVDs)
rd = json.load(open("out/hw2/stage5_rd.json"))
T.append("\n### Πίνακας 2 – Ρυθμός–παραμόρφωση (μέσος όρος 10 frames· residual bits & συνολικά bits)\n\n| Qstep | DCT PSNR (dB) | DCT res bits | DCT total bits | Pixel PSNR (dB) | Pixel res bits | Pixel total bits | Μείωση total bits | Κέρδος PSNR |\n|---|---|---|---|---|---|---|---|---|")
for a, b in zip(rd['dct'], rd['pixel']):
    T.append(f"| {a['q']} | {a['psnr']:.2f} | {a['bits_res']:.0f} | {a['bits_total']:.0f} | {b['psnr']:.2f} | {b['bits_res']:.0f} | {b['bits_total']:.0f} | {(1-a['bits_total']/b['bits_total'])*100:.1f}% | {a['psnr']-b['psnr']:+.2f} dB |")
# Huffman vs EG actual bits per frame (triples only) at each Q
T.append("\n### Πίνακας 3 – bits ανά frame (μόνο τριάδες): Huffman vs Exp-Golomb\n\n| Qstep | Huffman | Exp-Golomb | cbf bits | EG μετρημένο (πραγματικό ρεύμα) |\n|---|---|---|---|---|")
for q in QS:
    fr = runs.get_run(q, 'dct'); s = stats[q]
    cbf = np.mean([len(f['triples']) for f in fr])
    real = np.mean([f['bits_res'] for f in fr])
    T.append(f"| {q} | {s['huff_total_bits']/10:.0f} | {s['eg_total_bits']/10:.0f} | {cbf:.0f} | {real:.0f} |")
# Table 4: drift
dr = json.load(open("out/hw2/stage7_drift.json"))
T.append("\n### Πίνακας 4 – Drift: PSNR αποκωδικοποιημένου ανά frame (dB)\n\n| Qstep | έκδοση | " + " | ".join(f"f{t}" for t in range(10)) + " |\n|---|---|" + "---|" * 10)
for q in ('4', '32'):
    for k, n in (('closed', 'κλειστός βρόχος'), ('open', 'ανοιχτός (αρχικά)')):
        T.append(f"| {q} | {n} | " + " | ".join(f"{v:.2f}" for v in dr[q][k]['psnr_decoded']) + " |")
    ps = np.array(dr[q]['open']['psnr_decoded']); p0 = io_yuv.psnr  # MSE growth
    mse = 255**2 / 10 ** (ps / 10); T.append(f"| {q} | MSE_open/MSE_f0 | " + " | ".join(f"{m/mse[0]:.1f}" for m in mse) + " |")
# distributions for Exp-Golomb discussion (Qstep 8)
s = stats[8]; n = s['n_symbols']; cnt = s['counter']
runc, levc = Counter(), Counter(); lastc = Counter()
for (r, l, la), c in cnt.items(): runc[r] += c; levc[abs(l)] += c; lastc[la] += c
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
for a, C, name, lenf in ((ax[0], runc, 'run', lambda k: ue_len(k)), (ax[1], levc, '|level|', lambda k: 2 * int(math.log2(2*k-1+1)) + 1)):
    ks = sorted(C)[:12]; a.bar([k - .2 for k in ks], [C[k] / n for k in ks], .4, label='measured')
    # EG implied probability 2^-len (ue of k for run; for |level| use se length of +k = ue(2k-1))
    imp = [2.0 ** -(ue_len(k) if name == 'run' else se_len(k)) for k in ks]
    a.bar([k + .2 for k in ks], imp, .4, label='Exp-Golomb implied 2^-len'); a.set_yscale('log'); a.set_title(name + " (Qstep 8)"); a.legend(fontsize=7); a.set_xlabel(name)
fl = sorted(s['lengths'].values()); ax[2].hist(fl, bins=range(1, max(fl) + 2)); ax[2].set_title("Huffman code lengths of distinct symbols"); ax[2].set_xlabel("bits")
plt.tight_layout(); plt.savefig("out/hw2/symbol_distributions.png", dpi=150)
T.append(f"\n### Στατιστικά Qstep 8\n- P(run=0) = {runc[0]/n:.3f}, P(|level|=1) = {levc[1]/n:.3f}, P(last=1) = {lastc[1]/n:.3f}\n- Μέσο μήκος κώδικα EG: run {sum(c*ue_len(k) for k,c in runc.items())/n:.2f} + level {sum(c*se_len(l) for (r,l,la),c in cnt.items())/n:.2f} + 1 = {s['expgolomb']:.2f} bits")
open("out/hw2/tables.md", "w").write("\n".join(T)); print("\n".join(T))
