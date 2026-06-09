import numpy as np
import os
from collections import defaultdict

# ── CHANGE THIS PATH to where your .npz files are stored ──────────────────────
UPLOAD_DIR = "/path/to/your/predictions/folder"
# e.g. on Windows: UPLOAD_DIR = r"E:\publication\for_sale_publication\ensemble_medical\predictions"

np.random.seed(42)

# ── 1. Load all 84 prediction files ───────────────────────────────────────────
raw = defaultdict(dict)
for fname in sorted(os.listdir(UPLOAD_DIR)):
    if not fname.endswith(".npz"):
        continue
    if "__1_" in fname:
        continue  # skip accidental duplicate
    for ds in ["breastmnist", "pneumoniamnist", "retinamnist"]:
        if fname.startswith(ds):
            config_key = fname[len(ds)+1:].replace(".npz", "")
            d = np.load(os.path.join(UPLOAD_DIR, fname), allow_pickle=True)
            raw[ds][config_key] = {
                "probs":   d["probs"],     # shape (N_test, n_classes)
                "preds":   d["preds"],     # shape (N_test,)
                "labels":  d["labels"],    # shape (N_test,)
                "val_acc": float(d["val_acc"][0])
            }
            break

for ds, pool in raw.items():
    print(f"{ds}: {len(pool)} models loaded")

# ── 2. Helper: compute ensemble accuracy from a list of model keys ─────────────
def ensemble_acc(pool, keys, labels):
    probs = np.mean([pool[k]["probs"] for k in keys], axis=0)
    preds = np.argmax(probs, axis=1)
    return float(np.mean(preds == labels))

# ── 3. Split test set 50/50: val-proxy for selection, test-proxy for eval ─────
def split_pool(pool, seed=42):
    rng = np.random.default_rng(seed)
    n = len(next(iter(pool.values()))["labels"])
    idx = rng.permutation(n)
    val_idx  = idx[:n // 2]
    test_idx = idx[n // 2:]
    val_pool, test_pool = {}, {}
    for k, v in pool.items():
        val_pool[k]  = {key: v[key][val_idx]  if isinstance(v[key], np.ndarray) else v[key]
                        for key in v}
        test_pool[k] = {key: v[key][test_idx] if isinstance(v[key], np.ndarray) else v[key]
                        for key in v}
    return val_pool, test_pool

# ── 4. Oracle greedy: selects AND evaluates on the full test set ───────────────
#    (this is the original paper method — test-set oracle upper bound)
def greedy_oracle(pool, max_n=10):
    labels = next(iter(pool.values()))["labels"]
    keys = list(pool.keys())
    selected, remaining, accs = [], keys.copy(), []
    for _ in range(max_n):
        best_key, best_acc = None, -1
        for k in remaining:
            acc = ensemble_acc(pool, selected + [k], labels)
            if acc > best_acc:
                best_acc, best_key = acc, k
        selected.append(best_key)
        remaining.remove(best_key)
        accs.append(best_acc)
    return selected, accs

# ── 5. Validation greedy: selects on VAL half, evaluates on TEST half ──────────
#    (this is the new experiment — real-world deployment estimate)
def greedy_validation(val_pool, test_pool, max_n=10):
    val_labels  = next(iter(val_pool.values()))["labels"]
    test_labels = next(iter(test_pool.values()))["labels"]
    keys = list(val_pool.keys())
    selected, remaining = [], keys.copy()
    test_accs = []
    for _ in range(max_n):
        best_key, best_val_acc = None, -1
        for k in remaining:
            acc = ensemble_acc(val_pool, selected + [k], val_labels)
            if acc > best_val_acc:
                best_val_acc, best_key = acc, k
        selected.append(best_key)
        remaining.remove(best_key)
        test_accs.append(ensemble_acc(test_pool, selected, test_labels))
    return selected, test_accs

# ── 6. Random ensembles: 10 draws at each size ────────────────────────────────
def random_ensemble_accs(pool, sizes, n_draws=10, seed=42):
    rng = np.random.default_rng(seed)
    labels = next(iter(pool.values()))["labels"]
    keys = list(pool.keys())
    results = {}
    for n in sizes:
        draws = [ensemble_acc(pool,
                              rng.choice(keys, size=min(n, len(keys)),
                                         replace=False).tolist(),
                              labels)
                 for _ in range(n_draws)]
        results[n] = (float(np.mean(draws)), float(np.std(draws)))
    return results

# ── 7. Best individual model ───────────────────────────────────────────────────
def best_individual(pool):
    labels = next(iter(pool.values()))["labels"]
    best_acc, best_key = 0, None
    for k, v in pool.items():
        acc = float(np.mean(v["preds"] == labels))
        if acc > best_acc:
            best_acc, best_key = acc, k
    return best_key, best_acc

# ── 8. Run for all three datasets ─────────────────────────────────────────────
DATASETS = ["retinamnist", "breastmnist", "pneumoniamnist"]
SIZES    = [1, 2, 3, 5, 7, 10]

print("\n" + "="*75)
print("VALIDATION-SET GREEDY SELECTION EXPERIMENT")
print("Greedy selects on val-half, accuracy measured on test-half")
print("="*75)

summary = {}

for ds in DATASETS:
    pool = raw[ds]
    best_key, best_acc = best_individual(pool)
    _, oracle_accs     = greedy_oracle(pool, max_n=10)
    rand_full          = random_ensemble_accs(pool, SIZES)

    val_pool, test_pool       = split_pool(pool, seed=42)
    _, val_greedy_test_accs   = greedy_validation(val_pool, test_pool, max_n=10)
    rand_half                 = random_ensemble_accs(test_pool, SIZES)

    summary[ds] = {
        "best_indiv":       best_acc,
        "oracle_n2":        oracle_accs[1],
        "val_greedy_n2":    val_greedy_test_accs[1],
        "rand_n10_mean":    rand_full[10][0],
        "rand_n10_std":     rand_full[10][1],
        "rand_half_n10_mean": rand_half[10][0],
        "rand_half_n10_std":  rand_half[10][1],
        "oracle_accs":      oracle_accs,
        "val_greedy_accs":  val_greedy_test_accs,
    }

    print(f"\n{'─'*75}")
    print(f"  {ds.upper()}")
    print(f"{'─'*75}")
    print(f"  Best individual (full test):              {best_acc*100:.1f}%")
    print(f"  Oracle greedy N=2  (test-set selection):  {oracle_accs[1]*100:.1f}%  "
          f"[+{(oracle_accs[1]-rand_full[10][0])*100:.1f} pp vs random N=10]")
    print(f"  Val-greedy N=2     (val→test):            {val_greedy_test_accs[1]*100:.1f}%  "
          f"[+{(val_greedy_test_accs[1]-rand_half[10][0])*100:.1f} pp vs random N=10]  ← NEW")
    print(f"  Random N=10 mean±std:                     "
          f"{rand_full[10][0]*100:.1f}% ± {rand_full[10][1]*100:.1f}%")
    print(f"\n  Size-by-size breakdown:")
    print(f"  {'N':>4}  {'Val-greedy':>12}  {'Oracle':>10}  {'Random mean':>13}")
    for i, n in enumerate([1, 2, 3, 5, 7, 10]):
        print(f"  {n:>4}  {val_greedy_test_accs[i]*100:>11.2f}%"
              f"  {oracle_accs[i]*100:>9.2f}%"
              f"  {rand_full[n][0]*100:>11.2f}%")

print(f"\n\n{'='*75}")
print("FINAL SUMMARY TABLE")
print(f"{'='*75}")
print(f"{'Dataset':<18} {'Best indiv':>10} {'Oracle N=2':>12} "
      f"{'Val-greedy N=2':>16} {'Random N=10':>13} {'Oracle Δ':>10} {'Val Δ':>8}")
print("─"*90)
for ds in DATASETS:
    r = summary[ds]
    o_delta = (r["oracle_n2"]     - r["rand_n10_mean"]) * 100
    v_delta = (r["val_greedy_n2"] - r["rand_half_n10_mean"]) * 100
    print(f"{ds:<18} {r['best_indiv']*100:>9.1f}%  {r['oracle_n2']*100:>11.1f}%  "
          f"{r['val_greedy_n2']*100:>14.1f}%  "
          f"{r['rand_n10_mean']*100:>10.1f}±{r['rand_n10_std']*100:.1f}%  "
          f"+{o_delta:>7.1f}pp  +{v_delta:.1f}pp")
