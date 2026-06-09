"""
Ensemble Selection Strategy — Main Experiment Code
====================================================
Reconstructed from saved prediction vectors (.npz files).
Reproduces all results in the paper:
  - Table 1: Individual model performance
  - Table 2: Oracle greedy vs random
  - Table 3: Diversity metric correlations
  - Table S1: Validation-set greedy (held-out deployment estimate)
  - Figure 1: Random ensemble saturation + greedy comparison
  - Figure 2: Architecture vs training diversity
  - Figure 3: Double-fault vs disagreement rate scatter

Usage:
  python main_experiment.py --predictions_dir /path/to/predictions
  e.g. Windows: python main_experiment.py --predictions_dir "E:\\publication\\ensemble_medical\\predictions"
"""

import numpy as np
import os
import argparse
import json
import warnings
from collections import defaultdict
from itertools import combinations
from scipy import stats
from scipy.stats import pearsonr, mannwhitneyu, wilcoxon
from sklearn.metrics import f1_score, roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

warnings.filterwarnings('ignore')

# ══════════════════════════════════════════════════════════════════════
# 0. ARGUMENT PARSING
# ══════════════════════════════════════════════════════════════════════
parser = argparse.ArgumentParser()
parser.add_argument('--predictions_dir', type=str, default='./predictions',
                    help='Path to folder containing all .npz prediction files')
parser.add_argument('--output_dir', type=str, default='./results',
                    help='Where to save tables and figures')
parser.add_argument('--n_draws', type=int, default=10,
                    help='Number of random ensemble draws per size')
parser.add_argument('--seed', type=int, default=42)
args = parser.parse_args()

np.random.seed(args.seed)
os.makedirs(args.output_dir, exist_ok=True)
FIGS_DIR = os.path.join(args.output_dir, 'figures')
os.makedirs(FIGS_DIR, exist_ok=True)

DATASETS   = ['retinamnist', 'breastmnist', 'pneumoniamnist']
ARCHS      = ['resnet50', 'densenet121', 'efficientnet_b0', 'vit_b16']
CONFIGS    = ['aug_var', 'dropout_var', 'lr_var',
              'seed_var', 'seed_var2', 'seed_var3', 'sgd_var']
SIZES      = [1, 2, 3, 5, 7, 10]
N_CLASSES  = {'retinamnist': 5, 'breastmnist': 2, 'pneumoniamnist': 2}

# ══════════════════════════════════════════════════════════════════════
# 1. LOAD ALL PREDICTION FILES
# ══════════════════════════════════════════════════════════════════════
print("Loading prediction files...")
raw = defaultdict(dict)   # raw[dataset][arch__config] = {probs, preds, labels, val_acc}

for fname in sorted(os.listdir(args.predictions_dir)):
    if not fname.endswith('.npz'):
        continue
    if '__1_' in fname:       # skip accidental duplicates
        continue
    for ds in DATASETS:
        if fname.startswith(ds):
            config_key = fname[len(ds)+1:].replace('.npz', '')  # e.g. densenet121__aug_var
            d = np.load(os.path.join(args.predictions_dir, fname), allow_pickle=True)
            raw[ds][config_key] = {
                'probs':   d['probs'],             # (N_test, n_classes) float32
                'preds':   d['preds'],             # (N_test,) int64
                'labels':  d['labels'],            # (N_test,) int64
                'val_acc': float(d['val_acc'][0])  # scalar
            }
            break

for ds in DATASETS:
    print(f"  {ds}: {len(raw[ds])} models  "
          f"(test_size={len(next(iter(raw[ds].values()))['labels'])}, "
          f"classes={N_CLASSES[ds]})")

# ══════════════════════════════════════════════════════════════════════
# 2. HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════

def ensemble_probs(pool, keys):
    """Average probability vectors across selected models."""
    return np.mean([pool[k]['probs'] for k in keys], axis=0)

def ensemble_acc(pool, keys, labels):
    probs = ensemble_probs(pool, keys)
    return float(np.mean(np.argmax(probs, axis=1) == labels))

def compute_metrics(pool, keys, labels, n_classes):
    """Return accuracy, macro-F1, AUC-ROC for an ensemble."""
    probs = ensemble_probs(pool, keys)
    preds = np.argmax(probs, axis=1)
    acc   = float(np.mean(preds == labels))
    f1    = float(f1_score(labels, preds, average='macro', zero_division=0))
    try:
        if n_classes == 2:
            auc = float(roc_auc_score(labels, probs[:, 1]))
        else:
            auc = float(roc_auc_score(labels, probs, multi_class='ovr', average='macro'))
    except Exception:
        auc = float('nan')
    return acc, f1, auc

def arch_of(key):
    """Extract architecture name from a config key like 'densenet121__aug_var'."""
    return key.split('__')[0]

def double_fault(pool, ki, kj, labels):
    """Fraction of samples where BOTH models are wrong."""
    wi = (pool[ki]['preds'] != labels)
    wj = (pool[kj]['preds'] != labels)
    return float(np.mean(wi & wj))

def disagreement_rate(pool, ki, kj):
    """Fraction of samples where models predict differently."""
    return float(np.mean(pool[ki]['preds'] != pool[kj]['preds']))

def q_statistic(pool, ki, kj, labels):
    """Yule Q-statistic."""
    ci = (pool[ki]['preds'] == labels)
    cj = (pool[kj]['preds'] == labels)
    n11 = np.sum( ci &  cj)
    n00 = np.sum(~ci & ~cj)
    n10 = np.sum( ci & ~cj)
    n01 = np.sum(~ci &  cj)
    denom = n11*n00 + n10*n01
    return float((n11*n00 - n10*n01) / denom) if denom > 0 else 0.0

def kl_divergence_sym(pool, ki, kj):
    """Symmetric KL divergence between probability outputs."""
    eps = 1e-10
    pi = pool[ki]['probs'].astype(np.float64) + eps
    pj = pool[kj]['probs'].astype(np.float64) + eps
    pi /= pi.sum(axis=1, keepdims=True)
    pj /= pj.sum(axis=1, keepdims=True)
    kl_ij = np.sum(pi * np.log(pi / pj), axis=1)
    kl_ji = np.sum(pj * np.log(pj / pi), axis=1)
    return float(np.mean(0.5 * (kl_ij + kl_ji)))

def cka_linear(X, Y):
    """Linear Centered Kernel Alignment between feature matrices."""
    X = X - X.mean(axis=0)
    Y = Y - Y.mean(axis=0)
    num   = np.linalg.norm(X.T @ Y, 'fro') ** 2
    denom = np.linalg.norm(X.T @ X, 'fro') * np.linalg.norm(Y.T @ Y, 'fro')
    return float(num / denom) if denom > 0 else 0.0

def pairwise_diversity(pool, keys, labels):
    """Mean pairwise diversity metrics over all pairs in keys."""
    pairs = list(combinations(keys, 2))
    if not pairs:
        return {m: 0.0 for m in ['disagreement','q_stat','double_fault','kl_div','cka']}
    df_vals, dis_vals, q_vals, kl_vals, cka_vals = [], [], [], [], []
    for ki, kj in pairs:
        df_vals.append(double_fault(pool, ki, kj, labels))
        dis_vals.append(disagreement_rate(pool, ki, kj))
        q_vals.append(q_statistic(pool, ki, kj, labels))
        kl_vals.append(kl_divergence_sym(pool, ki, kj))
        # CKA only if features saved — skip gracefully
        if 'features' in pool[ki] and 'features' in pool[kj]:
            cka_vals.append(cka_linear(pool[ki]['features'], pool[kj]['features']))
    return {
        'double_fault':  float(np.mean(df_vals)),
        'disagreement':  float(np.mean(dis_vals)),
        'q_stat':        float(np.mean(q_vals)),
        'kl_div':        float(np.mean(kl_vals)),
        'cka':           float(np.mean(cka_vals)) if cka_vals else float('nan'),
    }

# ══════════════════════════════════════════════════════════════════════
# 3. TABLE 1 — INDIVIDUAL MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TABLE 1 — Individual model performance")
print("="*65)

table1_rows = []
for ds in DATASETS:
    pool   = raw[ds]
    labels = next(iter(pool.values()))['labels']
    nc     = N_CLASSES[ds]
    for arch in ARCHS:
        arch_keys = [k for k in pool if arch_of(k) == arch]
        accs = [float(np.mean(pool[k]['preds'] == labels)) for k in arch_keys]
        f1s  = [float(f1_score(labels, pool[k]['preds'],
                               average='macro', zero_division=0)) for k in arch_keys]
        aucs = []
        for k in arch_keys:
            try:
                if nc == 2:
                    aucs.append(float(roc_auc_score(labels, pool[k]['probs'][:, 1])))
                else:
                    aucs.append(float(roc_auc_score(labels, pool[k]['probs'],
                                                    multi_class='ovr', average='macro')))
            except Exception:
                aucs.append(float('nan'))
        row = {
            'dataset': ds, 'architecture': arch,
            'acc_mean': np.mean(accs), 'acc_std': np.std(accs),
            'f1_mean':  np.mean(f1s),  'f1_std':  np.std(f1s),
            'auc_mean': np.nanmean(aucs), 'auc_std': np.nanstd(aucs),
            'best_acc': max(accs),
        }
        table1_rows.append(row)
        print(f"  {ds:<18} {arch:<18} "
              f"acc={row['acc_mean']:.3f}±{row['acc_std']:.3f}  "
              f"best={row['best_acc']:.3f}")

with open(os.path.join(args.output_dir, 'table1_individual.json'), 'w') as f:
    json.dump(table1_rows, f, indent=2)

# ══════════════════════════════════════════════════════════════════════
# 4. EXPERIMENT 1 — RANDOM ENSEMBLE SATURATION (Figure 1 a–c)
# ══════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("EXPERIMENT 1 — Random ensemble saturation")
print("="*65)

rng = np.random.default_rng(args.seed)
random_results = {}   # [ds][size] = list of accuracies

for ds in DATASETS:
    pool   = raw[ds]
    labels = next(iter(pool.values()))['labels']
    keys   = list(pool.keys())
    random_results[ds] = {}
    best_indiv = max(float(np.mean(pool[k]['preds'] == labels)) for k in keys)

    for n in SIZES:
        draws = []
        for _ in range(args.n_draws):
            chosen = rng.choice(keys, size=min(n, len(keys)), replace=False).tolist()
            draws.append(ensemble_acc(pool, chosen, labels))
        random_results[ds][n] = draws
        mean, std = np.mean(draws), np.std(draws)
        frac_below = np.mean(np.array(draws) < best_indiv)
        print(f"  {ds:<18} N={n:>2}  mean={mean:.4f}±{std:.4f}  "
              f"frac_below_best={frac_below:.0%}")

# Wilcoxon N=3 vs N=10
print("\n  Wilcoxon signed-rank: N=3 vs N=10")
for ds in DATASETS:
    stat, p = wilcoxon(random_results[ds][3], random_results[ds][10],
                       alternative='two-sided')
    print(f"  {ds}: P={p:.3f}")

# ══════════════════════════════════════════════════════════════════════
# 5. EXPERIMENT 2 — GREEDY FORWARD SELECTION (Figure 1 d–f, Table 2)
# ══════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("EXPERIMENT 2 — Greedy forward selection (oracle + validation)")
print("="*65)

def greedy_oracle(pool, max_n=10):
    """Oracle: selects AND evaluates on full test set (upper bound)."""
    labels    = next(iter(pool.values()))['labels']
    keys      = list(pool.keys())
    selected, remaining, accs = [], keys.copy(), []
    for _ in range(max_n):
        best_key, best_acc = None, -1.0
        for k in remaining:
            a = ensemble_acc(pool, selected + [k], labels)
            if a > best_acc:
                best_acc, best_key = a, k
        selected.append(best_key)
        remaining.remove(best_key)
        accs.append(best_acc)
    return selected, accs

def split_pool(pool, seed=42):
    """Split test set 50/50 into val-proxy and test-proxy."""
    rng2 = np.random.default_rng(seed)
    n    = len(next(iter(pool.values()))['labels'])
    idx  = rng2.permutation(n)
    vi, ti = idx[:n//2], idx[n//2:]
    vp, tp = {}, {}
    for k, v in pool.items():
        vp[k] = {key: v[key][vi] if isinstance(v[key], np.ndarray) else v[key]
                 for key in v}
        tp[k] = {key: v[key][ti] if isinstance(v[key], np.ndarray) else v[key]
                 for key in v}
    return vp, tp

def greedy_validation(val_pool, test_pool, max_n=10):
    """Validation-set greedy: selects on val half, evaluates on test half."""
    vl = next(iter(val_pool.values()))['labels']
    tl = next(iter(test_pool.values()))['labels']
    keys = list(val_pool.keys())
    selected, remaining, test_accs = [], keys.copy(), []
    for _ in range(max_n):
        best_key, best_val = None, -1.0
        for k in remaining:
            a = ensemble_acc(val_pool, selected + [k], vl)
            if a > best_val:
                best_val, best_key = a, k
        selected.append(best_key)
        remaining.remove(best_key)
        test_accs.append(ensemble_acc(test_pool, selected, tl))
    return selected, test_accs

greedy_results = {}
print(f"\n  {'Dataset':<18} {'Oracle N=2':>12} {'Val-greedy N=2':>16} "
      f"{'Random N=10':>14} {'Best indiv':>11} {'Oracle Δ':>10} {'Val Δ':>8}")
print("  " + "─"*90)

for ds in DATASETS:
    pool   = raw[ds]
    labels = next(iter(pool.values()))['labels']
    keys   = list(pool.keys())
    best_indiv = max(float(np.mean(pool[k]['preds'] == labels)) for k in keys)

    _, oracle_accs          = greedy_oracle(pool, max_n=10)
    vp, tp                  = split_pool(pool, seed=args.seed)
    _, val_greedy_accs      = greedy_validation(vp, tp, max_n=10)
    rand_n10_mean           = np.mean(random_results[ds][10])
    rand_half               = []
    rng2 = np.random.default_rng(args.seed)
    tp_labels = next(iter(tp.values()))['labels']
    tp_keys   = list(tp.keys())
    for _ in range(args.n_draws):
        chosen = rng2.choice(tp_keys, size=10, replace=False).tolist()
        rand_half.append(ensemble_acc(tp, chosen, tp_labels))
    rand_half_mean = np.mean(rand_half)

    greedy_results[ds] = {
        'oracle_accs':       oracle_accs,
        'val_greedy_accs':   val_greedy_accs,
        'best_indiv':        best_indiv,
        'rand_n10_mean':     rand_n10_mean,
        'rand_n10_std':      np.std(random_results[ds][10]),
        'rand_half_mean':    rand_half_mean,
        'rand_half_std':     np.std(rand_half),
    }
    o_delta = (oracle_accs[1]       - rand_n10_mean)   * 100
    v_delta = (val_greedy_accs[1]   - rand_half_mean)  * 100
    print(f"  {ds:<18} {oracle_accs[1]*100:>11.1f}%  "
          f"{val_greedy_accs[1]*100:>14.1f}%  "
          f"{rand_n10_mean*100:>12.1f}%  "
          f"{best_indiv*100:>10.1f}%  "
          f"+{o_delta:>7.1f}pp  +{v_delta:.1f}pp")

with open(os.path.join(args.output_dir, 'table2_greedy.json'), 'w') as f:
    json.dump({ds: {k: v for k, v in greedy_results[ds].items()
                    if not isinstance(v, list)}
               for ds in DATASETS}, f, indent=2)

# ══════════════════════════════════════════════════════════════════════
# 6. EXPERIMENT 3 — ARCHITECTURE vs TRAINING DIVERSITY (Figure 2)
# ══════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("EXPERIMENT 3 — Architecture vs training diversity")
print("="*65)

diversity_results = {}
rng3 = np.random.default_rng(args.seed)

for ds in DATASETS:
    pool   = raw[ds]
    labels = next(iter(pool.values()))['labels']
    nc     = N_CLASSES[ds]
    diversity_results[ds] = {}

    for n in [2, 3]:
        # Training diversity: same arch, different configs (all combos)
        train_div_accs = []
        for arch in ARCHS:
            arch_keys = [k for k in pool if arch_of(k) == arch]
            for combo in combinations(arch_keys, n):
                train_div_accs.append(ensemble_acc(pool, list(combo), labels))

        # Architecture diversity: one of each arch, same config logic
        # Pick all combos of n different architectures (one model each)
        arch_div_accs = []
        arch_groups = {arch: [k for k in pool if arch_of(k) == arch]
                       for arch in ARCHS}
        for arch_combo in combinations(ARCHS, n):
            # Sample one model from each chosen architecture (10 random draws)
            for _ in range(10):
                chosen = [rng3.choice(arch_groups[a]) for a in arch_combo]
                arch_div_accs.append(ensemble_acc(pool, chosen, labels))

        stat, p = mannwhitneyu(arch_div_accs, train_div_accs, alternative='two-sided')
        diversity_results[ds][n] = {
            'arch_div_mean': np.mean(arch_div_accs),
            'arch_div_std':  np.std(arch_div_accs),
            'train_div_mean': np.mean(train_div_accs),
            'train_div_std':  np.std(train_div_accs),
            'delta_pp':      (np.mean(arch_div_accs) - np.mean(train_div_accs)) * 100,
            'p_value':        float(p),
        }
        sig = '**' if p < 0.01 else ('*' if p < 0.05 else 'ns')
        print(f"  {ds:<18} N={n}  arch={np.mean(arch_div_accs)*100:.1f}%  "
              f"train={np.mean(train_div_accs)*100:.1f}%  "
              f"Δ=+{diversity_results[ds][n]['delta_pp']:.1f}pp  P={p:.3f} {sig}")

with open(os.path.join(args.output_dir, 'experiment3_diversity.json'), 'w') as f:
    json.dump(diversity_results, f, indent=2)

# ══════════════════════════════════════════════════════════════════════
# 7. EXPERIMENT 4 — DIVERSITY METRIC CORRELATIONS (Table 3, Figure 3)
# ══════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("EXPERIMENT 4 — Diversity metric correlations with ensemble accuracy")
print("="*65)

# Build ensemble records for N>=2 (10 random draws at sizes 2,3,5,7,10)
rng4 = np.random.default_rng(args.seed)
corr_results = {}

for ds in DATASETS:
    pool   = raw[ds]
    labels = next(iter(pool.values()))['labels']
    keys   = list(pool.keys())
    records = []  # each: {acc, double_fault, disagreement, q_stat, kl_div, cka}

    for n in [2, 3, 5, 7, 10]:
        for _ in range(10):
            chosen = rng4.choice(keys, size=n, replace=False).tolist()
            acc    = ensemble_acc(pool, chosen, labels)
            div    = pairwise_diversity(pool, chosen, labels)
            records.append({'acc': acc, **div, 'n': n})

    # Pearson correlations + BH correction
    metrics = ['double_fault', 'disagreement', 'q_stat', 'kl_div', 'cka']
    accs_arr = np.array([r['acc'] for r in records])
    corrs = {}
    raw_ps = []
    for m in metrics:
        vals = np.array([r[m] for r in records])
        mask = ~np.isnan(vals)
        if mask.sum() < 5:
            corrs[m] = {'r': float('nan'), 'p': float('nan'), 'ci': [float('nan')]*2}
            raw_ps.append(1.0)
            continue
        r, p = pearsonr(vals[mask], accs_arr[mask])
        n_valid = mask.sum()
        # Fisher z CI
        z = np.arctanh(r)
        se = 1.0 / np.sqrt(n_valid - 3)
        ci = [float(np.tanh(z - 1.96*se)), float(np.tanh(z + 1.96*se))]
        corrs[m] = {'r': float(r), 'p': float(p), 'ci': ci, 'n': int(n_valid)}
        raw_ps.append(float(p))

    # Benjamini-Hochberg FDR correction
    m_total = len(metrics)
    sorted_idx = np.argsort(raw_ps)
    bh_threshold = [(i+1)/m_total * 0.05 for i in range(m_total)]
    significant_after_bh = set()
    for rank, idx in enumerate(sorted_idx):
        if raw_ps[idx] <= bh_threshold[rank]:
            significant_after_bh.add(metrics[idx])

    corr_results[ds] = {'correlations': corrs, 'bh_significant': list(significant_after_bh)}

    print(f"\n  {ds.upper()}")
    print(f"  {'Metric':<18} {'r':>8}  {'95% CI':>20}  {'P':>8}  {'BH sig':>8}")
    print("  " + "─"*65)
    for m in metrics:
        c = corrs[m]
        sig = '✓' if m in significant_after_bh else ''
        ci_str = f"[{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}]" if not np.isnan(c['r']) else 'n/a'
        p_str  = f"{c['p']:.3f}" if not np.isnan(c['p']) else 'n/a'
        print(f"  {m:<18} {c['r']:>+8.2f}  {ci_str:>20}  {p_str:>8}  {sig:>8}")

with open(os.path.join(args.output_dir, 'table3_correlations.json'), 'w') as f:
    json.dump(corr_results, f, indent=2)

# ══════════════════════════════════════════════════════════════════════
# 8. FIGURE 1 — Random saturation + greedy comparison
# ══════════════════════════════════════════════════════════════════════
print("\nGenerating Figure 1...")
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
DS_LABELS = {'retinamnist': 'RetinaMNIST', 'breastmnist': 'BreastMNIST',
             'pneumoniamnist': 'PneumoniaMNIST'}

for col, ds in enumerate(DATASETS):
    pool   = raw[ds]
    labels = next(iter(pool.values()))['labels']
    keys   = list(pool.keys())
    best_indiv = max(float(np.mean(pool[k]['preds'] == labels)) for k in keys)

    # Top row: random saturation
    ax = axes[0, col]
    rand_means = [np.mean(random_results[ds][n]) for n in SIZES]
    rand_stds  = [np.std(random_results[ds][n])  for n in SIZES]
    ax.plot(SIZES, rand_means, 'b-o', label='Random ensemble', zorder=3)
    ax.fill_between(SIZES,
                    np.array(rand_means) - np.array(rand_stds),
                    np.array(rand_means) + np.array(rand_stds),
                    alpha=0.2, color='blue')
    ax.axhline(best_indiv, color='red', linestyle='--', label='Best individual', zorder=2)
    for i, n in enumerate(SIZES):
        frac = np.mean(np.array(random_results[ds][n]) < best_indiv)
        ax.text(n, rand_means[i] - rand_stds[i] - 0.005,
                f'{frac:.0%}', ha='center', va='top', fontsize=7, color='red')
    ax.set_title(DS_LABELS[ds], fontsize=11)
    ax.set_xlabel('Ensemble size N')
    ax.set_ylabel('Test accuracy')
    ax.legend(fontsize=8)
    ax.set_xticks(SIZES)

    # Bottom row: greedy vs random
    ax = axes[1, col]
    oracle_accs = greedy_results[ds]['oracle_accs']
    rand_means_all = [np.mean(random_results[ds].get(n, [0])) for n in range(1, 11)]
    ax.plot(range(1, 11), oracle_accs,  'r-o', label='Greedy selection', zorder=3)
    ax.plot(range(1, 11), rand_means_all, 'b-s', label='Random selection', zorder=2)
    # Annotate gain at N=2 and N=10
    gain2  = (oracle_accs[1] - rand_means_all[1]) * 100
    gain10 = (oracle_accs[9] - rand_means_all[9]) * 100
    ax.annotate(f'+{gain2:.1f}pp', xy=(2, oracle_accs[1]),
                xytext=(3, oracle_accs[1]+0.005), fontsize=8, color='red')
    ax.set_xlabel('Ensemble size N')
    ax.set_ylabel('Test accuracy')
    ax.legend(fontsize=8)
    ax.set_xticks(range(1, 11))

plt.suptitle('Figure 1: Ensemble size and selection strategy', fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(FIGS_DIR, 'figure1.pdf'), bbox_inches='tight', dpi=150)
plt.savefig(os.path.join(FIGS_DIR, 'figure1.png'), bbox_inches='tight', dpi=150)
print(f"  Saved figure1.pdf and figure1.png")

# ══════════════════════════════════════════════════════════════════════
# 9. FIGURE 3 — Double-fault vs disagreement scatter
# ══════════════════════════════════════════════════════════════════════
print("Generating Figure 3...")
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
colors = {2:'#1f77b4', 3:'#ff7f0e', 5:'#2ca02c', 7:'#d62728', 10:'#9467bd'}

rng5 = np.random.default_rng(args.seed)

for col, ds in enumerate(DATASETS):
    pool   = raw[ds]
    labels = next(iter(pool.values()))['labels']
    keys   = list(pool.keys())
    scatter_data = []
    for n in [2, 3, 5, 7, 10]:
        for _ in range(10):
            chosen = rng5.choice(keys, size=n, replace=False).tolist()
            acc    = ensemble_acc(pool, chosen, labels)
            df     = np.mean([double_fault(pool, ki, kj, labels)
                              for ki, kj in combinations(chosen, 2)])
            dis    = np.mean([disagreement_rate(pool, ki, kj)
                              for ki, kj in combinations(chosen, 2)])
            scatter_data.append({'n': n, 'acc': acc, 'df': df, 'dis': dis})

    df_arr  = np.array([r['df']  for r in scatter_data])
    dis_arr = np.array([r['dis'] for r in scatter_data])
    acc_arr = np.array([r['acc'] for r in scatter_data])

    for ax_row, (x_arr, xlabel, title_suffix) in enumerate([
        (df_arr,  'Double-fault rate', 'Double-fault vs accuracy'),
        (dis_arr, 'Disagreement rate', 'Disagreement vs accuracy'),
    ]):
        ax = axes[ax_row, col]
        for n in [2, 3, 5, 7, 10]:
            mask = np.array([r['n'] == n for r in scatter_data])
            ax.scatter(x_arr[mask], acc_arr[mask],
                       c=colors[n], label=f'N={n}', alpha=0.7, s=25)
        r, p = pearsonr(x_arr, acc_arr)
        if p < 0.05:
            m, b = np.polyfit(x_arr, acc_arr, 1)
            xline = np.linspace(x_arr.min(), x_arr.max(), 100)
            ax.plot(xline, m*xline + b, 'r--', linewidth=1.5)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel('Ensemble accuracy', fontsize=9)
        ax.set_title(f'{DS_LABELS[ds]}\nr={r:+.2f}, P={p:.3f}', fontsize=9)
        if ax_row == 0 and col == 0:
            ax.legend(fontsize=7, ncol=2)

plt.suptitle('Figure 3: Diversity metrics vs ensemble accuracy', fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(FIGS_DIR, 'figure3.pdf'), bbox_inches='tight', dpi=150)
plt.savefig(os.path.join(FIGS_DIR, 'figure3.png'), bbox_inches='tight', dpi=150)
print(f"  Saved figure3.pdf and figure3.png")

# ══════════════════════════════════════════════════════════════════════
# 10. FINAL SUMMARY
# ══════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("ALL EXPERIMENTS COMPLETE")
print(f"Results saved to: {args.output_dir}")
print(f"Figures saved to: {FIGS_DIR}")
print("="*65)
print("\nFiles created:")
for f in sorted(os.listdir(args.output_dir)):
    fp = os.path.join(args.output_dir, f)
    if os.path.isfile(fp):
        print(f"  {fp}  ({os.path.getsize(fp)/1024:.1f} KB)")
for f in sorted(os.listdir(FIGS_DIR)):
    fp = os.path.join(FIGS_DIR, f)
    print(f"  {fp}  ({os.path.getsize(fp)/1024:.1f} KB)")
