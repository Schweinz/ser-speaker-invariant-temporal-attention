"""
config.py — pengaturan bersama Paper 3
(Speaker-Invariant Temporal Attention Network untuk SER dari spektrogram multi-channel).

Semua path bisa diganti lewat environment variable, sehingga kode yang sama jalan di
Google Colab (default) maupun di komputer lokal.
"""
import os, json

# ── PATH ──────────────────────────────────────────────────────────────────────
BASE_DIR = os.environ.get('SER3_BASE', '/content/drive/MyDrive/SER_Paper3')
# Folder Paper 2: kalau spektrogram DIP-nya sudah lengkap, dipakai ulang (hemat ±40 menit)
PAPER2_DIR = os.environ.get('SER3_PAPER2', '/content/drive/MyDrive/SER_Advanced')

RAW_DIR   = os.path.join(BASE_DIR, 'ravdess_data')
SPEC_DIR  = os.path.join(BASE_DIR, 'spectrograms')            # tanpa DIP (cadangan)
ENH_DIR   = os.path.join(BASE_DIR, 'enhanced_spectrograms')   # dengan DIP (dipakai model)
CACHE_DIR = os.path.join(BASE_DIR, 'cache')
CACHE_NPZ = os.path.join(CACHE_DIR, 'ravdess_dip_uint8.npz')
RUNS_DIR  = os.path.join(BASE_DIR, 'runs')
REPORT_DIR = os.path.join(BASE_DIR, 'report')
LOCAL_CACHE = '/content/ravdess_dip_uint8.npz' if os.path.isdir('/content') else CACHE_NPZ

# ── AUDIO & SPEKTROGRAM (sama dengan Paper 2) ─────────────────────────────────
SAMPLE_RATE = 22050
DURATION = 3.0
IMG_SIZE = (224, 224)
N_MELS, N_FFT, HOP_LENGTH = 128, 2048, 512
N_MFCC, N_BINS, BINS_PER_OCTAVE = 40, 84, 12
CHANNELS = ['mel', 'mfcc', 'cqt', 'chroma']

# ── DIP (sama dengan Paper 2) ─────────────────────────────────────────────────
CLAHE_CLIP, CLAHE_GRID = 2.0, (8, 8)
UM_SIGMA, UM_AMOUNT = 1.0, 1.5

# ── LABEL ─────────────────────────────────────────────────────────────────────
EMOTION_CODES = {'01': 'neutral', '02': 'calm', '03': 'happy', '04': 'sad',
                 '05': 'angry', '06': 'fearful', '07': 'disgust', '08': 'surprised'}
EMOTIONS = list(EMOTION_CODES.values())
N_EMO = len(EMOTIONS)
# Tugas tambahan (multi-task). Pemetaan mengikuti model sirkumpleks yang umum dipakai untuk
# RAVDESS; "surprised" dianggap positif dan "calm" positif-rendah. Ubah di sini kalau perlu.
AROUSAL = {'neutral': 0, 'calm': 0, 'sad': 0,
           'happy': 1, 'angry': 1, 'fearful': 1, 'disgust': 1, 'surprised': 1}          # 0 rendah, 1 tinggi
VALENCE = {'sad': 0, 'angry': 0, 'fearful': 0, 'disgust': 0,
           'neutral': 1,
           'calm': 2, 'happy': 2, 'surprised': 2}                                         # 0 neg, 1 netral, 2 pos
N_AROUSAL, N_VALENCE = 2, 3
N_ACTORS = 24

# ── CROSS-VALIDATION PER AKTOR (speaker-independent) ─────────────────────────
# 6 fold; tiap fold menguji 4 aktor (2 pria = ganjil, 2 wanita = genap),
# validasi = 4 aktor fold berikutnya, sisanya (16 aktor) untuk training.
_default_test = [[4 * k + 1, 4 * k + 2, 4 * k + 3, 4 * k + 4] for k in range(6)]
FOLD_TEST_ACTORS = json.loads(os.environ['SER3_FOLDS']) if 'SER3_FOLDS' in os.environ else _default_test
N_FOLDS = len(FOLD_TEST_ACTORS)


def fold_actors(k):
    """→ (train_actors, val_actors, test_actors) untuk fold k."""
    test = FOLD_TEST_ACTORS[k]
    val = FOLD_TEST_ACTORS[(k + 1) % N_FOLDS]
    allact = sorted({a for f in FOLD_TEST_ACTORS for a in f})
    train = [a for a in allact if a not in test and a not in val]
    return train, val, test


def make_dirs():
    for d in [BASE_DIR, RAW_DIR, SPEC_DIR, ENH_DIR, CACHE_DIR, RUNS_DIR, REPORT_DIR]:
        os.makedirs(d, exist_ok=True)
