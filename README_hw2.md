# Υβριδικός Κωδικοποιητής & Αποκωδικοποιητής Βίντεο (Luma) — Εργασία 2
**Κωδικοποίηση του residual και κλείσιμο του βρόχου (Μέρη Δ, Ε, ΣΤ)**

- **Φοιτητής:** Παναγιώτης Μητσάγγας | **ΑΜ:** `2122211` ($\beta = 1$, $\alpha = 1$)
- **Υλοποίηση:** Καθαρή Python 3 + NumPy (+ Matplotlib για τα γραφήματα). Όλα τα στάδια του κωδικοποιητή και του αποκωδικοποιητή (πρόβλεψη Intra $4\times 4$, εκτίμηση/αντιστάθμιση κίνησης $8\times 8$ με RDO, ορθοκανονικός DCT $4\times 4$ μέσω πίνακα $A$, κβαντοποίηση, σάρωση zig-zag, run–level–last, κώδικας Huffman, κώδικες Exp-Golomb τάξης 0, bitstream writer/parser και βρόχος ανακατασκευής) έχουν υλοποιηθεί εξ ολοκλήρου από εμάς χωρίς βιβλιοθήκες κωδικοποίησης βίντεο. Το `scipy` χρησιμοποιείται προαιρετικά *μόνο* στο `stage1_check_A.py` για την αριθμητική επαλήθευση του $Y = A X A^T$ έναντι του `scipy.fft.dctn`.

---

## 1. Παράμετροι Εργασίας (`config.py`)

| Παράμετρος | Τιμή | Προέλευση / Περιγραφή |
| :--- | :---: | :--- |
| **Αριθμός Μητρώου (ΑΜ)** | `2122211` | $\beta = 1$ (προτελευταίο), $\alpha = 1$ (τελευταίο) |
| **Ακολουθία Εισόδου** | `bus` (`bus_cif.yuv`) | CIF $352 \times 288$, YUV 4:2:0, 8-bit, πρώτα 10 frames (0–9), μόνο Y |
| **Μέγεθος Block Intra & DCT** | `4 × 4` | Κοινή παράμετρος |
| **Μέγεθος Block Κίνησης ($B$)** | `8 × 8` | $\beta = 1$ περιττό $\implies B = 8$, εύρος αναζήτησης $\pm 16$ pixels |
| **Βασική Τιμή $\lambda_1$** | `3` | $\lambda_1 = 1 + ((1 + 1) \bmod 4) = 3$ |
| **Τιμή $\lambda$ στον βρόχο Εργασίας 2** | `12` | $4\lambda_1 = 12$ (Full Search RDO + median MVP) |
| **Βήματα Κβαντοποίησης (Μέρος Δ)** | `4, 8, 16, 32` | Σύγκριση DCT έναντι προσωρινού κβαντιστή πεδίου pixels |
| **Πείραμα Ολίσθησης / Drift (Μέρος Ε)** | `4` και `32` | Κλειστός βρόχος vs πρόβλεψη από αρχικά frames |
| **Κώδικας Πρόβλεψης** | Εργασίας 1 (πλήρης) | `intra.py` (V/H/DC) & `motion.py` (Full Search + RDO), **όχι** εφεδρική |

---

## 2. Εγκατάσταση & Προετοιμασία Αρχείου Εισόδου (`.yuv`)

1. Εγκατάσταση βιβλιοθηκών Python:
```bash
pip install -r requirements.txt
```

2. Μετατροπή της ακολουθίας `bus_cif.y4m` (από τη συλλογή Xiph.org Derf) σε ακατέργαστο planar YUV 4:2:0 (`bus_cif.yuv`, χωρίς headers — η μόνη χρήση του `ffmpeg`):
```bash
ffmpeg -i bus_cif.y4m -f rawvideo -pix_fmt yuv420p bus_cif.yuv
```
Το αρχείο `bus_cif.yuv` τοποθετείται στον ριζικό φάκελο του project (δεν συμπεριλαμβάνεται στο `.zip` παράδοσης, σύμφωνα με τις οδηγίες).

---

## 3. Δομή Κώδικα & Bitstream

### Κύρια Αρθρώματα (Modules)
- `dct4.py` — Κατασκευή ορθοκανονικού πίνακα $A$ ($4\times 4$), ορθός DCT `dct2` ($Y = A X A^T$) και αντίστροφος `idct2` ($X = A^T Y A$).
- `codec2.py` — Διαμέριση frame σε blocks $4\times 4$ και διαγώνια σάρωση `zigzag` / `inv_zigzag`.
- `hybrid.py` — Πλήρης υβριδικός κωδικοποιητής Εργασίας 2 (`encode_intra`, `encode_inter`, `encode_sequence` με επιλογή `domain='dct'|'pixel'` και `drift=False|True`), κβαντοποίηση σε ακέραια levels, `run_level_last` και παραγωγή δυαδικού bitstream.
- `decoder.py` — Αυτόνομος αποκωδικοποιητής (`decode_intra`, `decode_inter`, `decode_sequence`) που ανακατασκευάζει τα frames **αποκλειστικά** από τη δυαδική συμβολοσειρά (`'0'/'1'`) + `(Qstep, domain, B)`.
- `entropy2.py` — Υπολογισμός εμπειρικής εντροπίας, κατασκευή δέντρου & κανονικού κώδικα Huffman από μετρημένες πιθανότητες (με έλεγχο ανισότητας Kraft) και μέσο μήκος Exp-Golomb.
- `runs.py` — Αποθήκευση/ανάκτηση εκτελέσεων κωδικοποιητή σε τοπικό cache (`out/hw2/cache/`) για γρήγορη αναπαραγωγή όλων των γραφημάτων.
- **Κώδικας Πρόβλεψης (από Εργασία 1, αμετάβλητος):** `config.py`, `io_yuv.py`, `intra.py`, `motion.py`, `expgolomb.py`, `quant.py`.

### Μορφή Δυαδικού Ρεύματος (Bitstream Syntax)
- **Block $4\times 4$ Residual:** `1 bit cbf` (`0` αν όλοι οι 16 συντελεστές είναι 0· `1` αν υπάρχει έστω ένας μη μηδενικός, ακολουθούμενο από τριάδες `ue(run) + se(level) + 1-bit last` μέχρι `last=1`).
- **I-frame (Frame 0):** Για κάθε block $4\times 4$ σε σειρά raster: `ue(mode)` + `[cbf + τριάδες]`.
- **P-frames (Frames 1–9):** Πρώτα όλα τα `se(MVD_x) + se(MVD_y)` ανά block $8\times 8$ (ως προς το `median_mvp`), και στη συνέχεια όλα τα 6.336 blocks $4\times 4$ του residual `[cbf + τριάδες]`.

---

## 4. Οδηγίες Εκτέλεσης

### Εκτέλεση Ολόκληρης της Εργασίας 2 με μία εντολή
```bash
python run_all_hw2.py
```
*(Προαιρετικά `python run_all_hw2.py --with-hw1-tests` για να εκτελεστούν πρώτα και τα 732 unit tests πρόβλεψης της Εργασίας 1.)*

### Εκτέλεση Επιμέρους Σταδίων
| Στάδιο | Εντολή | Περιγραφή & Παραγόμενα Αρχεία (`out/hw2/`) |
| :---: | :--- | :--- |
| **1** | `python stage1_check_A.py` | Έλεγχος $A \cdot A^T = I$, Parseval & σύγκριση με `scipy.fft.dctn` |
| **2** | `python stage2_energy.py` | Μέρος Δ.1: Συγκέντρωση ενέργειας (`energy_compaction.png`) |
| **3** | `python stage3_check.py` | Μέρος Δ.2: Round-trip tests zig-zag/RLL & δείγμα block $(x=160, y=80)$ |
| **4** | `python stage4_entropy.py` | Μέρος Δ.3: Εντροπία, Huffman & Exp-Golomb (`stage4_entropy.json`) |
| **5** | `python stage5_rd.py` | Μέρος Δ.4–Δ.5: Καμπύλες PSNR–bits DCT vs Pixel (`stage5_rd.json`) |
| **6** | `python stage6_decoder_check.py` | Μέρος Ε.1: Bit-identical έλεγχος SHA-256 encoder vs decoder (60/60 frames) |
| **7** | `python stage7_drift.py` | Μέρος Ε.2: Πείραμα ολίσθησης Qstep=4 & 32 (`drift.png`, `stage7_drift.json`) |
| **8** | `python stage8_block_trace.py` | Μέρος ΣΤ: Πλήρες trace του block $(x=220, y=132)$ Frame 5 (`block_trace.json`) |
| **9** | `python check_deadzone.py` & `python stage9_extra.py` | Επιβεβαίωση νεκρής ζώνης, RD συνολικών bits (`rd_curves.png`) & ανάλυση MSE drift |
| **10** | `python make_report_assets2.py` | Συγκεντρωτικοί πίνακες (`tables.md`) & κατανομές (`symbol_distributions.png`) |
