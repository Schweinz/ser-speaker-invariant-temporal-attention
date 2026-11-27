"""
p3_train.py — training + evaluasi Paper 3 dengan cross-validation per aktor (speaker-independent).

Contoh:
  python p3_train.py --exp CV --conds P0 P3 --folds 0 1          # uji cepat
  python p3_train.py --exp CV --conds P0 P1 P2 P3 --seeds 42     # semua fold
Run yang sudah selesai (file metrics-nya ada) dilewati, jadi aman dijalankan ulang setelah Colab terputus.

Output per run (runs/<exp>/):
  <cond>_f<fold>_s<seed>.json          metrik, prediksi, riwayat training, probe speaker, attention
  <cond>_f<fold>_s<seed>.weights.h5    bobot terbaik (akurasi emosi validasi)
"""
import os, sys, json, time, math, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import p3_data as D

ap = argparse.ArgumentParser()
ap.add_argument('--exp', default='CV')
ap.add_argument('--conds', nargs='+', default=['P0', 'P1', 'P2', 'P3'])
ap.add_argument('--folds', nargs='+', type=int, default=None, help='default: semua fold')
ap.add_argument('--seeds', nargs='+', type=int, default=[42])
ap.add_argument('--batch', type=int, default=16)
ap.add_argument('--epochs1', type=int, default=15, help='fase 1: backbone beku')
ap.add_argument('--epochs2', type=int, default=80, help='fase 2: fine-tuning')
ap.add_argument('--lr1', type=float, default=5e-4)
ap.add_argument('--lr2', type=float, default=5e-5)
ap.add_argument('--unfreeze', type=int, default=60, help='jumlah layer terakhir backbone yang dilatih di fase 2')
ap.add_argument('--patience', type=int, default=20)
ap.add_argument('--w-aux', type=float, default=0.3, help='bobot loss arousal dan valensi')
ap.add_argument('--w-spk', type=float, default=0.5, help='bobot loss klasifikasi aktor (diskriminator)')
ap.add_argument('--adv-mode', default='confusion', choices=['confusion', 'grl'])
ap.add_argument('--lam-max', type=float, default=None,
                help='λ maksimum (default 1.0 untuk confusion, 0.3 untuk grl)')
ap.add_argument('--no-mixed', action='store_true', help='matikan mixed precision float16')
ap.add_argument('--no-skip', action='store_true')
A = ap.parse_args()
if A.lam_max is None:
    A.lam_max = 1.0 if A.adv_mode == 'confusion' else 0.3

import tensorflow as tf
import keras
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import p3_model as M

if not A.no_mixed and tf.config.list_physical_devices('GPU'):
    keras.mixed_precision.set_global_policy('mixed_float16')
WEIGHTS = None if os.environ.get('SER3_NO_WEIGHTS') == '1' else 'imagenet'
H, W = C.IMG_SIZE[1], C.IMG_SIZE[0]
OUT = os.path.join(C.RUNS_DIR, A.exp); os.makedirs(OUT, exist_ok=True)
FOLDS = A.folds if A.folds is not None else list(range(C.N_FOLDS))
print(f"TF {tf.__version__} | GPU {tf.config.list_physical_devices('GPU')} | policy "
      f"{keras.mixed_precision.global_policy().name} | folds {FOLDS} | seeds {A.seeds} | conds {A.conds}")

DATA = D.load_cache()
X, EMO, ACT = DATA['X'], DATA['emo'], DATA['actor']
ARO = np.array([C.AROUSAL[C.EMOTIONS[e]] for e in EMO], np.int32)
VAL = np.array([C.VALENCE[C.EMOTIONS[e]] for e in EMO], np.int32)
SPK = ACT - 1
print("Data:", X.shape, "| aktor:", sorted(set(ACT.tolist())))


# ── data pipeline ─────────────────────────────────────────────────────────────
def augment(x):
    """Geser waktu (±15 kolom) + SpecAugment (2 mask frekuensi ≤20, 2 mask waktu ≤25), sama untuk 4 channel.
    Tidak memakai flip horizontal (membalik waktu) karena model ini memodelkan urutan waktu."""
    x = tf.roll(x, shift=tf.random.uniform([], -15, 16, dtype=tf.int32), axis=1)
    for _ in range(2):
        f = tf.random.uniform([], 0, 21, dtype=tf.int32); f0 = tf.random.uniform([], 0, H - f + 1, dtype=tf.int32)
        r = tf.range(H); x = x * tf.cast((r < f0) | (r >= f0 + f), x.dtype)[:, None, None]
    for _ in range(2):
        t = tf.random.uniform([], 0, 26, dtype=tf.int32); t0 = tf.random.uniform([], 0, W - t + 1, dtype=tf.int32)
        c = tf.range(W); x = x * tf.cast((c < t0) | (c >= t0 + t), x.dtype)[None, :, None]
    return x


def make_ds(idx, heads, train, seed):
    ys = {'emo': EMO[idx]}
    if 'aro' in heads: ys['aro'] = ARO[idx]
    if 'val' in heads: ys['val'] = VAL[idx]
    if 'spk' in heads: ys['spk'] = SPK[idx]
    if 'conf' in heads: ys['conf'] = SPK[idx]          # tidak dipakai loss; hanya placeholder
    ds = tf.data.Dataset.from_tensor_slices((X[idx], ys))
    if train:
        ds = ds.shuffle(len(idx), seed=seed, reshuffle_each_iteration=True)
    to_f = lambda x: tf.cast(x, tf.float32) / 255.0
    if train:
        ds = ds.map(lambda x, y: (augment(to_f(x)), y), num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.map(lambda x, y: (to_f(x), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(A.batch).prefetch(tf.data.AUTOTUNE)


def predict(model_or_probe, idx):
    ds = tf.data.Dataset.from_tensor_slices(X[idx]).map(lambda x: tf.cast(x, tf.float32) / 255.0).batch(32)
    return model_or_probe.predict(ds, verbose=0)


# ── callbacks ─────────────────────────────────────────────────────────────────
class Tracker(keras.callbacks.Callback):
    """Simpan bobot terbaik (akurasi emosi validasi) lintas fase + early stopping sendiri
    (nama metrik Keras berbeda antara model 1 output dan multi-output)."""
    def __init__(self, path, patience):
        super().__init__(); self.path, self.patience = path, patience
        self.best, self.wait, self.hist = -1.0, 0, []

    def on_train_begin(self, logs=None):
        self.wait = 0

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        key = next(k for k in logs if k.startswith('val_') and 'emo' in k and 'acc' in k) \
            if any(k.startswith('val_') and 'emo' in k and 'acc' in k for k in logs) else 'val_accuracy'
        v = float(logs.get(key, 0.0))
        tkey = key[4:]
        h = {'acc': float(logs.get(tkey, 0.0)), 'val_acc': v, 'loss': float(logs.get('loss', 0.0))}
        if 'spk_accuracy' in logs:
            h['spk_train_acc'] = float(logs['spk_accuracy'])      # akurasi diskriminator aktor (diagnostik)
        self.hist.append(h)
        if v > self.best:
            self.best, self.wait = v, 0
            self.model.save_weights(self.path)
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.model.stop_training = True


class LambdaRamp(keras.callbacks.Callback):
    """λ(p) = λmax · (2/(1+exp(−10p)) − 1), p = kemajuan training total (Ganin & Lempitsky)."""
    def __init__(self, grl, total_steps, offset=0):
        super().__init__(); self.grl, self.total, self.step = grl, total_steps, offset

    def on_train_batch_begin(self, batch, logs=None):
        p = min(1.0, self.step / max(1, self.total))
        self.grl.set_lambda(A.lam_max * (2.0 / (1.0 + math.exp(-10 * p)) - 1.0))
        self.step += 1


# ── satu run ──────────────────────────────────────────────────────────────────
def run(cond, fold, seed):
    tag = f'{cond}_f{fold}_s{seed}'
    jpath, wpath = os.path.join(OUT, tag + '.json'), os.path.join(OUT, tag + '.weights.h5')
    if os.path.exists(jpath) and not A.no_skip:
        print(f'[{tag}] sudah ada → dilewati'); return
    keras.backend.clear_session(); keras.utils.set_random_seed(seed)
    tr, va, te = D.split_indices(ACT, fold)
    print(f'\n===== {tag}: {M.CONDITIONS[cond]["desc"]} | train {len(tr)} val {len(va)} test {len(te)} '
          f'| aktor test {C.fold_actors(fold)[2]}')
    model, backbone, grl, probe = M.build_model(cond, weights=WEIGHTS, adv_mode=A.adv_mode)
    heads = list(model.output.keys()) if isinstance(model.output, dict) else ['emo']
    losses = {h: keras.losses.SparseCategoricalCrossentropy() for h in heads}
    if 'conf' in heads:
        tr_spk = tf.constant(sorted(set((ACT[tr] - 1).tolist())), tf.int32)

        def confusion_loss(y_true, p):
            """Cross-entropy terhadap distribusi seragam atas aktor training (minimum = prediksi seragam)."""
            q = tf.gather(tf.cast(p, tf.float32), tr_spk, axis=1)
            q = q / (tf.reduce_sum(q, axis=1, keepdims=True) + 1e-7)
            return -tf.reduce_mean(tf.math.log(q + 1e-7), axis=1)
        losses['conf'] = confusion_loss
    lw = {'emo': 1.0, 'aro': A.w_aux, 'val': A.w_aux, 'spk': A.w_spk, 'conf': 1.0}
    lw = {h: lw[h] for h in heads}
    metrics = {h: ['accuracy'] for h in heads if h != 'conf'}
    ds_tr, ds_va = make_ds(tr, heads, True, seed), make_ds(va, heads, False, seed)
    steps = math.ceil(len(tr) / A.batch)
    tracker = Tracker(wpath, A.patience)
    cbs = [tracker]
    ramp = LambdaRamp(grl, steps * (A.epochs1 + A.epochs2)) if grl is not None else None
    if ramp: cbs.append(ramp)
    t0 = time.time()

    model.compile(keras.optimizers.Adam(A.lr1), loss=losses, loss_weights=lw, metrics=metrics)
    model.fit(ds_tr, validation_data=ds_va, epochs=A.epochs1, callbacks=cbs, verbose=2)
    n1 = len(tracker.hist)

    backbone.trainable = True
    for l in backbone.layers[:-A.unfreeze]:
        l.trainable = False
    for l in backbone.layers:
        if isinstance(l, keras.layers.BatchNormalization):
            l.trainable = False
    sched = keras.optimizers.schedules.CosineDecay(A.lr2, decay_steps=steps * A.epochs2, alpha=0.05)
    model.compile(keras.optimizers.Adam(sched), loss=losses, loss_weights=lw, metrics=metrics)
    model.fit(ds_tr, validation_data=ds_va, epochs=A.epochs2, callbacks=cbs, verbose=2)
    secs = time.time() - t0

    model.load_weights(wpath)
    out = predict(model, te)
    out = out if isinstance(out, dict) else {'emo': out}
    out.pop('conf', None)
    p_emo = out['emo'].argmax(1); y = EMO[te]
    res = dict(cond=cond, fold=fold, seed=seed, desc=M.CONDITIONS[cond]['desc'],
               test_actors=C.fold_actors(fold)[2], n_train=int(len(tr)), n_val=int(len(va)), n_test=int(len(te)),
               acc=float(accuracy_score(y, p_emo)),
               uar=float(recall_score(y, p_emo, average='macro')),
               macro_f1=float(f1_score(y, p_emo, average='macro')),
               arousal_acc_from_emo=float(np.mean(ARO[te] == np.array([C.AROUSAL[C.EMOTIONS[k]] for k in p_emo]))),
               valence_acc_from_emo=float(np.mean(VAL[te] == np.array([C.VALENCE[C.EMOTIONS[k]] for k in p_emo]))),
               best_val_acc=float(tracker.best), epochs=[n1, len(tracker.hist) - n1], train_seconds=round(secs),
               y_true=y.tolist(), y_pred=p_emo.tolist(), test_stems=[str(s) for s in DATA['stems'][te]],
               confusion=confusion_matrix(y, p_emo, labels=range(C.N_EMO)).tolist(),
               history=tracker.hist, args=vars(A))
    res['adv_mode'] = A.adv_mode if M.CONDITIONS[cond]['adv'] else None
    if 'aro' in out:
        res['arousal_head_acc'] = float(np.mean(out['aro'].argmax(1) == ARO[te]))
        res['valence_head_acc'] = float(np.mean(out['val'].argmax(1) == VAL[te]))

    # probe speaker: seberapa mudah identitas aktor ditebak dari embedding (lebih rendah = lebih invarian)
    pr_tr = predict(probe, tr)
    emb_tr = pr_tr['emb']
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    cnt = np.bincount(ACT[tr]); nspl = int(min(5, cnt[cnt > 0].min()))
    res['speaker_probe_acc'] = float(cross_val_score(
        clf, emb_tr, ACT[tr], cv=StratifiedKFold(nspl, shuffle=True, random_state=0)).mean())
    res['speaker_probe_chance'] = 1.0 / len(set(ACT[tr].tolist()))
    pr_te = predict(probe, te)
    if 'att' in pr_te:
        att = pr_te['att']
        res['attention_mean_per_emotion'] = {C.EMOTIONS[k]: att[y == k].mean(0).round(4).tolist()
                                             for k in range(C.N_EMO) if (y == k).any()}
    json.dump(res, open(jpath, 'w'))
    print(f">>> {tag}: acc {res['acc']*100:.2f}% | UAR {res['uar']*100:.2f}% | macro-F1 {res['macro_f1']*100:.2f}% "
          f"| probe speaker {res['speaker_probe_acc']*100:.1f}% (chance {res['speaker_probe_chance']*100:.1f}%) "
          f"| {secs/60:.1f} menit")


if __name__ == '__main__':
    for seed in A.seeds:
        for fold in FOLDS:
            for cond in A.conds:
                run(cond, fold, seed)
    print("\nSelesai. Rangkuman: python p3_report.py --exp", A.exp)
