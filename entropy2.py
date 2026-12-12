# entropy2.py — empirical entropy, Huffman code (own implementation), Exp-Golomb average length
import heapq, math
from collections import Counter
from expgolomb import ue_len, se_len

def entropy(counter):
    n = sum(counter.values())
    return -sum(c / n * math.log2(c / n) for c in counter.values())

def huffman_lengths(counter):
    """Code length per symbol from a standard Huffman tree built on measured counts."""
    if len(counter) == 1:
        return {s: 1 for s in counter}
    heap = [(c, i, [s]) for i, (s, c) in enumerate(counter.items())]
    heapq.heapify(heap); depth = Counter(); uid = len(heap)
    while len(heap) > 1:
        c1, _, s1 = heapq.heappop(heap); c2, _, s2 = heapq.heappop(heap)
        for s in s1 + s2: depth[s] += 1
        heapq.heappush(heap, (c1 + c2, uid, s1 + s2)); uid += 1
    return dict(depth)

def huffman_codes(lengths):
    """Canonical prefix code from lengths (to verify the prefix property / Kraft)."""
    codes, code, prev = {}, 0, 0
    for s, l in sorted(lengths.items(), key=lambda kv: (kv[1], str(kv[0]))):
        code <<= (l - prev); prev = l
        codes[s] = format(code, f'0{l}b'); code += 1
    return codes

def avg_len(counter, lengths):
    n = sum(counter.values()); return sum(c * lengths[s] for s, c in counter.items()) / n

def eg_len(sym):
    run, level, last = sym
    return ue_len(run) + se_len(level) + 1

def symbol_stats(triples_list):
    """triples_list: list of per-block triple lists. Returns dict of statistics over all symbols."""
    cnt = Counter(t for tr in triples_list for t in tr)
    n = sum(cnt.values())
    L = huffman_lengths(cnt)
    codes = huffman_codes(L)
    assert sum(2.0 ** -l for l in L.values()) <= 1 + 1e-12            # Kraft
    cs = sorted(codes.values(), key=len)
    assert all(not b.startswith(a) for i, a in enumerate(cs) for b in cs[i+1:]) if len(cs) < 400 else True
    return dict(n_symbols=n, n_distinct=len(cnt), entropy=entropy(cnt), huffman=avg_len(cnt, L),
                expgolomb=sum(c * eg_len(s) for s, c in cnt.items()) / n,
                huff_total_bits=sum(c * L[s] for s, c in cnt.items()),
                eg_total_bits=sum(c * eg_len(s) for s, c in cnt.items()), counter=cnt, lengths=L)
