"""
p3_model.py — arsitektur Paper 3.

Kondisi (lihat CONDITIONS):
  P0  Baseline Paper 2: ResNet50V2 (7×7×2048) → SE → 49 posisi diratakan → BiGRU (state akhir)
  P1  Temporal: fitur conv4 (14×14×1024) → SE → rata-rata sumbu FREKUENSI → 14 langkah WAKTU
      → BiGRU (seluruh urutan) → attention pooling atas waktu
  P2  P1 + multi-task (arousal 2 kelas, valensi 3 kelas)
  P3  P2 + speaker-adversarial                                                ← usulan
      adv_mode='confusion' (default): diskriminator aktor dilatih biasa pada embedding yang
      di-stop-gradient; encoder dilatih agar prediksi diskriminator (bobot dibekukan) mendekati
      seragam atas aktor training (domain confusion). Ini menghindari kegagalan GRL di mana encoder
      hanya "menipu" diskriminator (akurasi aktor di bawah peluang) tanpa membuang informasi aktor.
      adv_mode='grl': gradient reversal klasik (Ganin & Lempitsky).
  P4  P1 + speaker-adversarial saja (untuk memisahkan efek multi-task dan adversarial)
  P5  kontrol: BiGRU temporal + attention pada fitur conv5 (7 langkah waktu)
  P6  kontrol: BiGRU spasial seperti P0 tetapi pada fitur conv4 (196 posisi)
  P7  resolusi waktu lebih tinggi: BiGRU temporal + attention pada conv3 (28 langkah waktu)

Input selalu 4 channel DIP (Mel, MFCC, CQT, Chroma) 224×224, diproyeksikan ke 3 channel dengan
Conv 1×1 + BN + ReLU seperti Paper 2. Semua head keluaran float32 (mixed precision aman).
"""
import tensorflow as tf
import keras
from keras import layers, regularizers, ops

import config as C

CONDITIONS = {
    'P0': dict(temporal=False, mtl=False, adv=False, desc='Paper 2 baseline (spatial BiGRU)'),
    'P1': dict(temporal=True, mtl=False, adv=False, desc='Temporal BiGRU + attention'),
    'P2': dict(temporal=True, mtl=True, adv=False, desc='P1 + multi-task arousal/valence'),
    'P3': dict(temporal=True, mtl=True, adv=True, desc='P2 + speaker-adversarial (proposed)'),
    'P4': dict(temporal=True, mtl=False, adv=True, desc='P1 + speaker-adversarial'),
    # kontrol untuk memisahkan efek "membaca sumbu waktu" dari efek "fitur conv4":
    'P5': dict(temporal=True, mtl=False, adv=False, layer='conv5', desc='Temporal BiGRU + attention on conv5 (7 steps)'),
    'P6': dict(temporal=False, mtl=False, adv=False, layer='conv4', desc='Spatial BiGRU on conv4 (196 positions)'),
    'P7': dict(temporal=True, mtl=False, adv=False, layer='conv3', desc='Temporal BiGRU + attention on conv3 (28 steps)'),
}
for _c in CONDITIONS.values():
    _c.setdefault('layer', 'conv4' if _c['temporal'] else 'conv5')
L2 = 1e-4


@keras.saving.register_keras_serializable(package='ser3')
class GradientReversal(layers.Layer):
    """Identitas saat forward; gradien dikali −λ saat backward. λ diubah lewat set_lambda()."""
    def __init__(self, **kw):
        super().__init__(**kw)
        self.lam = tf.Variable(0.0, trainable=False, dtype=tf.float32, name='grl_lambda')

    def set_lambda(self, v):
        self.lam.assign(float(v))

    def call(self, x):
        lam = tf.cast(self.lam, x.dtype)

        @tf.custom_gradient
        def _rev(z):
            return tf.identity(z), lambda dy: -lam * dy
        return _rev(x)


@keras.saving.register_keras_serializable(package='ser3')
class ScaleGradient(layers.Layer):
    """Identitas saat forward; gradien dikali +λ saat backward (λ di-ramp lewat set_lambda())."""
    def __init__(self, **kw):
        super().__init__(**kw)
        self.lam = tf.Variable(0.0, trainable=False, dtype=tf.float32, name='conf_lambda')

    def set_lambda(self, v):
        self.lam.assign(float(v))

    def call(self, x):
        lam = tf.cast(self.lam, x.dtype)

        @tf.custom_gradient
        def _sc(z):
            return tf.identity(z), lambda dy: lam * dy
        return _sc(x)


class StopGrad(layers.Layer):
    def call(self, x):
        return tf.stop_gradient(x)


class FrozenDense(layers.Layer):
    """Memakai bobot layer Dense lain tanpa mengalirkan gradien ke bobot itu."""
    def __init__(self, src, activation=None, **kw):
        super().__init__(**kw); self.src, self.act = src, keras.activations.get(activation)

    def call(self, x):
        k = tf.stop_gradient(tf.cast(self.src.kernel, x.dtype)); b = tf.stop_gradient(tf.cast(self.src.bias, x.dtype))
        return self.act(tf.matmul(x, k) + b)


@keras.saving.register_keras_serializable(package='ser3')
class AttentionPool(layers.Layer):
    """Additive attention atas langkah waktu: (B,T,D) → (B,D) dan bobot (B,T)."""
    def __init__(self, units=128, **kw):
        super().__init__(**kw); self.units = units

    def build(self, shape):
        self.w = self.add_weight(name='w', shape=(shape[-1], self.units), initializer='glorot_uniform')
        self.b = self.add_weight(name='b', shape=(self.units,), initializer='zeros')
        self.v = self.add_weight(name='v', shape=(self.units, 1), initializer='glorot_uniform')

    def call(self, h):
        e = ops.matmul(ops.tanh(ops.matmul(h, ops.cast(self.w, h.dtype)) + ops.cast(self.b, h.dtype)),
                       ops.cast(self.v, h.dtype))                       # (B,T,1)
        a = ops.softmax(ops.cast(e, 'float32'), axis=1)
        pooled = ops.sum(ops.cast(a, h.dtype) * h, axis=1)
        return pooled, ops.squeeze(a, -1)

    def compute_output_shape(self, s):
        return (s[0], s[2]), (s[0], s[1])

    def get_config(self):
        return {**super().get_config(), 'units': self.units}


def se_block(x, ratio=16, name='se'):
    ch = x.shape[-1]
    s = layers.GlobalAveragePooling2D(name=f'{name}_squeeze')(x)
    s = layers.Dense(ch // ratio, activation='relu', name=f'{name}_fc1', kernel_regularizer=regularizers.l2(L2))(s)
    s = layers.Dense(ch, activation='sigmoid', name=f'{name}_fc2', kernel_regularizer=regularizers.l2(L2))(s)
    s = layers.Reshape((1, 1, ch), name=f'{name}_reshape')(s)
    return layers.Multiply(name=f'{name}_scale')([x, s])


def build_model(cond, gru_units=64, weights='imagenet', adv_mode='confusion'):
    """→ (model, backbone, grl_or_None). Output dict: emo [, aro, val] [, spk], plus 'emb' dan 'att'."""
    cfg = CONDITIONS[cond]
    H, W = C.IMG_SIZE[1], C.IMG_SIZE[0]
    inp = layers.Input((H, W, len(C.CHANNELS)), name='input_4ch')
    x = layers.Rescaling(2.0, offset=-1.0, name='to_minus1_1')(inp)
    x = layers.Conv2D(3, 1, use_bias=False, name='proj_conv', kernel_regularizer=regularizers.l2(L2))(x)
    x = layers.BatchNormalization(name='proj_bn')(x)
    x = layers.Activation('relu', name='proj_relu')(x)

    full = keras.applications.ResNet50V2(include_top=False, weights=weights, input_shape=(H, W, 3))
    if cfg['layer'] == 'conv4':
        backbone = keras.Model(full.input, full.get_layer('conv4_block5_out').output, name='resnet50v2_conv4')
    elif cfg['layer'] == 'conv3':
        backbone = keras.Model(full.input, full.get_layer('conv3_block3_out').output, name='resnet50v2_conv3')
    else:
        backbone = keras.Model(full.input, full.output, name='resnet50v2')
    backbone.trainable = False
    f = backbone(x, training=False)                                     # (B,14,14,1024) atau (B,7,7,2048)
    f = se_block(f)

    att = None
    if cfg['temporal']:
        # sumbu 1 = frekuensi (baris gambar), sumbu 2 = waktu (kolom) → rata-rata frekuensi
        seq = layers.Lambda(lambda t: ops.mean(t, axis=1), name='freq_pool')(f)          # (B,14,1024)
        seq = layers.Bidirectional(layers.GRU(gru_units, return_sequences=True,
                                              kernel_regularizer=regularizers.l2(L2),
                                              recurrent_regularizer=regularizers.l2(L2 / 10)), name='bigru')(seq)
        h, att = AttentionPool(128, name='time_attention')(seq)
    else:
        seq = layers.Reshape((f.shape[1] * f.shape[2], f.shape[3]), name='flatten_positions')(f)  # (B,49,2048)
        h = layers.Bidirectional(layers.GRU(gru_units, kernel_regularizer=regularizers.l2(L2),
                                            recurrent_regularizer=regularizers.l2(L2 / 10)), name='bigru')(seq)

    e = layers.Dense(128, kernel_regularizer=regularizers.l2(L2), name='emb_dense')(h)
    e = layers.BatchNormalization(name='emb_bn')(e)
    emb = layers.Activation('relu', name='emb', dtype='float32')(e)                     # embedding bersama
    z = layers.Dropout(0.5, name='head_dropout')(emb)

    out = {'emo': layers.Dense(C.N_EMO, activation='softmax', dtype='float32', name='emo')(z)}
    if cfg['mtl']:
        out['aro'] = layers.Dense(C.N_AROUSAL, activation='softmax', dtype='float32', name='aro')(z)
        out['val'] = layers.Dense(C.N_VALENCE, activation='softmax', dtype='float32', name='val')(z)
    grl = None
    if cfg['adv'] and adv_mode == 'grl':
        grl = GradientReversal(name='grl')
        s = grl(emb)
        s = layers.Dense(128, activation='relu', dtype='float32', name='spk_hidden')(s)
        out['spk'] = layers.Dense(C.N_ACTORS, activation='softmax', dtype='float32', name='spk')(s)
    elif cfg['adv']:
        d1 = layers.Dense(128, activation='relu', dtype='float32', name='spk_hidden')
        d2 = layers.Dense(C.N_ACTORS, activation='softmax', dtype='float32', name='spk')
        out['spk'] = d2(d1(StopGrad(name='spk_stopgrad')(emb)))          # melatih diskriminator saja
        grl = ScaleGradient(name='conf_scale')                             # ramp λ untuk encoder
        c = grl(emb)
        c = FrozenDense(d1, 'relu', dtype='float32', name='conf_hidden')(c)
        out['conf'] = FrozenDense(d2, 'softmax', dtype='float32', name='conf')(c)   # melatih encoder saja
    model = keras.Model(inp, out, name=f'SER3_{cond}')
    # model pembantu untuk analisis: embedding dan bobot attention (kalau ada)
    aux = {'emb': emb}
    if att is not None:
        aux['att'] = att
    probe = keras.Model(inp, aux, name=f'SER3_{cond}_probe')
    return model, backbone, grl, probe
