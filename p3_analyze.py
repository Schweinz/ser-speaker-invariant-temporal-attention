"""
p3_analyze.py — visualisasi embedding (t-SNE) untuk membandingkan kondisi, misalnya P0 vs P3.

  python p3_analyze.py --exp CV --conds P0 P3 --fold 0 --seed 42

Embedding dari klip validasi + uji fold tersebut (8 aktor yang tidak dilatih) diproyeksikan dengan t-SNE,
lalu diwarnai menurut emosi (kiri) dan menurut aktor (kanan). Embedding yang bebas identitas pembicara
seharusnya mengelompok menurut emosi, bukan menurut aktor. Juga dihitung silhouette score untuk keduanya.
Output: report/<exp>/tsne_f<fold>_s<seed>.png dan .json
"""
import os, sys, json, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import p3_data as D

ap = argparse.ArgumentParser()
ap.add_argument('--exp', default='CV')
ap.add_argument('--conds', nargs='+', default=['P0', 'P3'])
ap.add_argument('--fold', type=int, default=0)
ap.add_argument('--seed', type=int, default=42)
A = ap.parse_args()

import tensorflow as tf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
import p3_model as M

WEIGHTS = None if os.environ.get('SER3_NO_WEIGHTS') == '1' else 'imagenet'
DATA = D.load_cache()
X, EMO, ACT = DATA['X'], DATA['emo'], DATA['actor']
_, va, te = D.split_indices(ACT, A.fold)
idx = np.concatenate([va, te])
OUT = os.path.join(C.REPORT_DIR, A.exp); os.makedirs(OUT, exist_ok=True)

fig, axs = plt.subplots(len(A.conds), 2, figsize=(10, 4.4 * len(A.conds)), squeeze=False)
info = {}
for r, cond in enumerate(A.conds):
    w = os.path.join(C.RUNS_DIR, A.exp, f'{cond}_f{A.fold}_s{A.seed}.weights.h5')
    if not os.path.exists(w):
        print('belum ada:', w); continue
    tf.keras.backend.clear_session()
    model, _, _, probe = M.build_model(cond, weights=WEIGHTS)
    model.load_weights(w)
    ds = tf.data.Dataset.from_tensor_slices(X[idx]).map(lambda x: tf.cast(x, tf.float32) / 255.0).batch(32)
    emb = probe.predict(ds, verbose=0)['emb']
    z = TSNE(2, perplexity=30, random_state=0, init='pca').fit_transform(emb)
    info[cond] = {'silhouette_emotion': float(silhouette_score(emb, EMO[idx])),
                  'silhouette_actor': float(silhouette_score(emb, ACT[idx]))}
    for c, (lab, names, ttl) in enumerate([(EMO[idx], C.EMOTIONS, 'emosi'),
                                           (ACT[idx], None, 'aktor')]):
        ax = axs[r, c]
        for k in np.unique(lab):
            m = lab == k
            ax.scatter(z[m, 0], z[m, 1], s=8, label=names[k] if names else f'aktor {k}')
        ax.set_title(f"{cond}: diwarnai menurut {ttl} (silhouette "
                     f"{info[cond]['silhouette_' + ('emotion' if c == 0 else 'actor')]:.3f})", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([]); ax.legend(fontsize=6, markerscale=1.5, ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(OUT, f'tsne_f{A.fold}_s{A.seed}.png'), dpi=130)
json.dump(info, open(os.path.join(OUT, f'tsne_f{A.fold}_s{A.seed}.json'), 'w'), indent=1)
print(json.dumps(info, indent=1))
