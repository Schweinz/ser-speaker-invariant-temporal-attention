"""
p3_report.py — rangkuman hasil cross-validation per aktor.

  python p3_report.py --exp CV [--ref P0]

Membuat di report/<exp>/:
  summary.csv / summary.md   mean ± SD lintas fold (nilai tiap fold = rata-rata seed) untuk akurasi,
                             UAR, macro-F1, akurasi arousal/valensi turunan, dan akurasi probe speaker
  per_fold.csv               semua angka per kondisi × fold × seed
  tests.md                   Wilcoxon signed-rank per fold dan McNemar gabungan (semua klip uji) vs --ref
  bar_<metric>.png, cm_<cond>.png, attention.png
Fold yang belum lengkap untuk suatu kondisi tetap ditampilkan (kolom n_folds).
"""
import os, sys, glob, json, argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from p3_model import CONDITIONS
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, binomtest

ap = argparse.ArgumentParser()
ap.add_argument('--exp', default='CV')
ap.add_argument('--ref', default='P0')
A = ap.parse_args()
SRC = os.path.join(C.RUNS_DIR, A.exp); OUT = os.path.join(C.REPORT_DIR, A.exp); os.makedirs(OUT, exist_ok=True)

runs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(SRC, '*.json')))]
if not runs:
    sys.exit(f'Belum ada hasil di {SRC}')
METRICS = ['acc', 'uar', 'macro_f1', 'arousal_acc_from_emo', 'valence_acc_from_emo', 'speaker_probe_acc']
df = pd.DataFrame([{k: r.get(k) for k in ['cond', 'fold', 'seed'] + METRICS + ['best_val_acc', 'train_seconds']}
                   for r in runs])
df.to_csv(os.path.join(OUT, 'per_fold.csv'), index=False)
pf = df.groupby(['cond', 'fold'])[METRICS].mean().reset_index()          # rata-rata seed per fold

rows = []
for c, g in pf.groupby('cond'):
    row = {'cond': c, 'desc': CONDITIONS[c]['desc'], 'n_folds': len(g),
           'n_seeds': int(df[df.cond == c].seed.nunique())}
    for m in METRICS:
        v = g[m].dropna() * 100
        row[m] = f"{v.mean():.2f} ± {v.std(ddof=1) if len(v) > 1 else 0:.2f}"
    rows.append(row)
summ = pd.DataFrame(rows)
summ.to_csv(os.path.join(OUT, 'summary.csv'), index=False)
names = {'acc': 'Akurasi', 'uar': 'UAR', 'macro_f1': 'Macro-F1', 'arousal_acc_from_emo': 'Arousal (dari emosi)',
         'valence_acc_from_emo': 'Valensi (dari emosi)', 'speaker_probe_acc': 'Probe speaker ↓'}
md = [f'## {A.exp}: cross-validation per aktor (mean ± SD lintas fold, %)', '',
      '| Kondisi | Fold | Seed | ' + ' | '.join(names[m] for m in METRICS) + ' |',
      '|---|---|---|' + '---|' * len(METRICS)]
for r in rows:
    md.append(f"| {r['cond']} {r['desc']} | {r['n_folds']} | {r['n_seeds']} | " + ' | '.join(r[m] for m in METRICS) + ' |')
md.append('\nProbe speaker: akurasi regresi logistik menebak aktor dari embedding data train (lebih rendah = '
          'embedding lebih bebas dari identitas pembicara).')
open(os.path.join(OUT, 'summary.md'), 'w').write('\n'.join(md) + '\n')
print('\n'.join(md))

# ── uji statistik vs referensi ───────────────────────────────────────────────
t = [f'\n## Uji terhadap {A.ref}', '', '| Kondisi | Fold berpasangan | Δ akurasi (poin) | Wilcoxon p | '
     'McNemar gabungan: ref benar & lain salah / sebaliknya | McNemar p |', '|---|---|---|---|---|---|']
byk = {(r['cond'], r['fold'], r['seed']): r for r in runs}
for c in sorted(set(df.cond)):
    if c == A.ref:
        continue
    a = pf[pf.cond == A.ref].set_index('fold')['acc']; b = pf[pf.cond == c].set_index('fold')['acc']
    common = sorted(set(a.index) & set(b.index))
    if not common:
        continue
    d = (b[common] - a[common]) * 100
    try:
        wp = wilcoxon(b[common], a[common]).pvalue if len(common) >= 2 and (d != 0).any() else float('nan')
    except ValueError:
        wp = float('nan')
    n01 = n10 = 0
    for (cc, f, s), r in byk.items():
        if cc != c or (A.ref, f, s) not in byk:
            continue
        rr = byk[(A.ref, f, s)]; yt = np.array(r['y_true'])
        pa = np.array(rr['y_pred']) == yt; pb = np.array(r['y_pred']) == yt
        n01 += int((pa & ~pb).sum()); n10 += int((~pa & pb).sum())
    mp = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    t.append(f'| {c} | {len(common)} | {d.mean():+.2f} | {wp:.4f} | {n01} / {n10} | {mp:.4f} |')
t.append('\nWilcoxon memakai akurasi per fold (rata-rata seed); dengan 6 fold, p terkecil yang mungkin = 0,031. '
         'McNemar menggabungkan semua klip uji dari semua fold dan seed.')
open(os.path.join(OUT, 'tests.md'), 'w').write('\n'.join(t) + '\n')
print('\n'.join(t))

# ── grafik ────────────────────────────────────────────────────────────────────
conds = sorted(set(df.cond))
for m in ['acc', 'uar', 'speaker_probe_acc']:
    fig, ax = plt.subplots(figsize=(1.3 * len(conds) + 2, 3.6))
    for i, c in enumerate(conds):
        v = pf[pf.cond == c][m] * 100
        ax.bar(i, v.mean(), 0.6, yerr=v.std(ddof=1) if len(v) > 1 else 0, capsize=3, color=f'C{i}')
        ax.scatter(np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), v, s=10, color='k', zorder=5)
        ax.text(i, v.mean() + 1, f'{v.mean():.1f}', ha='center', fontsize=8)
    ax.set_xticks(range(len(conds))); ax.set_xticklabels(conds); ax.set_ylabel(names[m] + ' (%)')
    ax.set_title(f'{A.exp}: {names[m]} per kondisi (titik = fold)'); ax.grid(axis='y', alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f'bar_{m}.png'), dpi=130); plt.close(fig)

for c in conds:
    cm = sum(np.array(r['confusion']) for r in runs if r['cond'] == c).astype(float)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1) * 100
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    ax.imshow(cmn, cmap='Blues', vmin=0, vmax=100)
    for i in range(C.N_EMO):
        for j in range(C.N_EMO):
            if cm[i, j]:
                ax.text(j, i, f'{cmn[i, j]:.0f}', ha='center', va='center', fontsize=7,
                        color='white' if cmn[i, j] > 55 else 'black')
    ax.set_xticks(range(C.N_EMO)); ax.set_xticklabels(C.EMOTIONS, rotation=45, ha='right')
    ax.set_yticks(range(C.N_EMO)); ax.set_yticklabels(C.EMOTIONS)
    ax.set_xlabel('Prediksi'); ax.set_ylabel('Sebenarnya'); ax.set_title(f'{A.exp} {c}: recall (%) gabungan')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f'cm_{c}.png'), dpi=130); plt.close(fig)

att_runs = [r for r in runs if 'attention_mean_per_emotion' in r]
if att_runs:
    best = max({r['cond'] for r in att_runs})
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for k, e in enumerate(C.EMOTIONS):
        curves = [r['attention_mean_per_emotion'][e] for r in att_runs if r['cond'] == best
                  and e in r['attention_mean_per_emotion']]
        if curves:
            ax.plot(np.linspace(0, C.DURATION, len(curves[0])), np.mean(curves, 0), label=e, color=f'C{k}')
    ax.set_xlabel('Waktu dalam ucapan (detik)'); ax.set_ylabel('Bobot attention rata-rata')
    ax.set_title(f'{A.exp} {best}: attention atas waktu per emosi'); ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'attention.png'), dpi=130); plt.close(fig)
print('\nDisimpan di', OUT)
