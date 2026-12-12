# Stage 6: decoder from bits only; encoder recon must equal decoder output bit-for-bit
import numpy as np, hashlib
import runs, decoder
allok = True
for dom, q in [('dct', 4), ('dct', 8), ('dct', 16), ('dct', 32), ('pixel', 8), ('pixel', 32)]:
    fr = runs.get_run(q, dom)
    dec = decoder.decode_sequence([f['stream'] for f in fr], q, dom)
    ok = [np.array_equal(d, f['recon']) for d, f in zip(dec, fr)]
    nbits = sum(len(f['stream']) for f in fr)
    h = hashlib.sha256(np.array(dec, dtype=np.uint8).tobytes()).hexdigest()[:12]
    hf = hashlib.sha256(np.array([f['recon'] for f in fr], dtype=np.uint8).tobytes()).hexdigest()[:12]
    print(f"{dom:5s} q={q:2d}: frames identical {sum(ok)}/{len(ok)}  max|diff|={max(np.abs(d-f['recon']).max() for d,f in zip(dec,fr))}  total bits={nbits}  sha(dec)={h} sha(enc)={hf}")
    allok &= all(ok)
    assert nbits == sum(f['bits_res'] + f['bits_side'] for f in fr)   # bit counters == real stream length
assert allok
print("STAGE 6: decoder is bit-identical to encoder reconstruction")
