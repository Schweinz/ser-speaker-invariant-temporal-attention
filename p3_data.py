"""
p3_data.py — menyiapkan data Paper 3.

1. Cari spektrogram DIP 4-channel (Mel, MFCC, CQT, Chroma; 224×224):
   - pakai ulang hasil Paper 2 (MyDrive/SER_Advanced/enhanced_spectrograms) kalau lengkap, atau
   - buat sendiri dari 1.440 file .wav RAVDESS (pengaturan identik dengan Paper 2).
2. Simpan semuanya dalam satu cache uint8 (1440, 224, 224, 4) + label + ID aktor,
   supaya training tidak membaca 5.760 PNG dari Drive setiap epoch.

Pemakaian:  python p3_data.py            (sekali saja; file yang sudah ada dilewati)
"""
import os, sys, glob, shutil
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C


def parse_name(stem):
    """'03-01-05-02-01-01-12' → (emosi 0–7, aktor 1–24)."""
    p = stem.split('-')
    return C.EMOTIONS.index(C.EMOTION_CODES[p[2]]), int(p[6])


# ── ekstraksi (sama dengan step2/step3 Paper 2) ───────────────────────────────
def load_audio(path):
    import librosa
    y, sr = librosa.load(path, sr=C.SAMPLE_RATE)
    n = int(C.SAMPLE_RATE * C.DURATION)
    if len(y) < n:
        y = np.pad(y, (0, n - len(y)), mode='reflect')
    elif len(y) > n:
        s = (len(y) - n) // 2
        y = y[s:s + n]
    return y, sr


def spectrograms(y, sr):
    import librosa
    mel = librosa.power_to_db(librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=C.N_MELS, n_fft=C.N_FFT, hop_length=C.HOP_LENGTH), ref=np.max)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=C.N_MFCC, n_fft=C.N_FFT, hop_length=C.HOP_LENGTH)
    cqt = librosa.amplitude_to_db(np.abs(librosa.cqt(
        y=y, sr=sr, n_bins=C.N_BINS, bins_per_octave=C.BINS_PER_OCTAVE, hop_length=C.HOP_LENGTH)), ref=np.max)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=C.N_FFT, hop_length=C.HOP_LENGTH)
    return {'mel': mel, 'mfcc': mfcc, 'cqt': cqt, 'chroma': chroma}


def to_image(s):
    lo, hi = s.min(), s.max()
    x = (s - lo) / (hi - lo) * 255 if hi - lo > 1e-8 else np.zeros_like(s)
    return cv2.resize(x.astype(np.uint8), C.IMG_SIZE, interpolation=cv2.INTER_AREA)


def dip(img):
    img = cv2.createCLAHE(clipLimit=C.CLAHE_CLIP, tileGridSize=C.CLAHE_GRID).apply(img)
    blur = cv2.GaussianBlur(img, (0, 0), sigmaX=C.UM_SIGMA, sigmaY=C.UM_SIGMA)
    return cv2.addWeighted(img, 1 + C.UM_AMOUNT, blur, -C.UM_AMOUNT, 0)     # identik dengan Paper 2


def process(wav):
    stem = os.path.splitext(os.path.basename(wav))[0]
    if all(os.path.exists(os.path.join(C.ENH_DIR, f'{stem}_{c}.png')) for c in C.CHANNELS):
        return
    y, sr = load_audio(wav)
    for c, s in spectrograms(y, sr).items():
        img = to_image(s)
        cv2.imwrite(os.path.join(C.SPEC_DIR, f'{stem}_{c}.png'), img)
        cv2.imwrite(os.path.join(C.ENH_DIR, f'{stem}_{c}.png'), dip(img))


def stems_in(d):
    groups = {}
    for p in glob.glob(os.path.join(d, '*.png')):
        stem, ch = os.path.splitext(os.path.basename(p))[0].rsplit('_', 1)
        groups.setdefault(stem, set()).add(ch)
    return sorted(s for s, ch in groups.items() if set(C.CHANNELS) <= ch)


def find_enhanced_dir():
    p2 = os.path.join(C.PAPER2_DIR, 'enhanced_spectrograms')
    if os.path.isdir(p2) and len(stems_in(p2)) >= 1440:
        return p2
    return C.ENH_DIR


def build_cache(enh_dir):
    stems = stems_in(enh_dir)
    H, W = C.IMG_SIZE[1], C.IMG_SIZE[0]
    X = np.zeros((len(stems), H, W, len(C.CHANNELS)), np.uint8)
    emo = np.zeros(len(stems), np.int32); actor = np.zeros(len(stems), np.int32)
    for i, s in enumerate(stems):
        for j, c in enumerate(C.CHANNELS):
            img = cv2.imread(os.path.join(enh_dir, f'{s}_{c}.png'), cv2.IMREAD_GRAYSCALE)
            if img.shape != (H, W):
                img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
            X[i, :, :, j] = img
        emo[i], actor[i] = parse_name(s)
    np.savez(C.CACHE_NPZ, X=X, emo=emo, actor=actor, stems=np.array(stems), source=enh_dir)
    return len(stems)


def load_cache():
    """→ dict X (N,224,224,4) uint8, emo, actor, stems. Disalin ke disk lokal Colab dulu (lebih cepat)."""
    src = C.CACHE_NPZ
    if C.LOCAL_CACHE != src:
        if not os.path.exists(C.LOCAL_CACHE) or os.path.getsize(C.LOCAL_CACHE) != os.path.getsize(src):
            shutil.copy(src, C.LOCAL_CACHE)
        src = C.LOCAL_CACHE
    d = np.load(src)
    return {k: d[k] for k in ['X', 'emo', 'actor', 'stems']}


def split_indices(actor, k):
    tr_a, va_a, te_a = C.fold_actors(k)
    pick = lambda A: np.where(np.isin(actor, A))[0]
    return pick(tr_a), pick(va_a), pick(te_a)


if __name__ == '__main__':
    C.make_dirs()
    if os.path.exists(C.CACHE_NPZ):
        d = np.load(C.CACHE_NPZ)
        print(f"Cache sudah ada: {C.CACHE_NPZ} | {d['X'].shape} | sumber: {d['source']}")
        sys.exit(0)
    enh = find_enhanced_dir()
    if enh == C.ENH_DIR:
        wavs = sorted(glob.glob(os.path.join(C.RAW_DIR, '**', '*.wav'), recursive=True))
        print(f"Spektrogram Paper 2 tidak ditemukan; membuat sendiri dari {len(wavs)} file .wav ...")
        if not wavs:
            sys.exit(f"Tidak ada .wav di {C.RAW_DIR}. Siapkan dataset RAVDESS dulu.")
        from joblib import Parallel, delayed
        from tqdm import tqdm
        Parallel(n_jobs=-1)(delayed(process)(w) for w in tqdm(wavs))
    else:
        print("Memakai ulang spektrogram DIP Paper 2:", enh)
    n = build_cache(enh)
    print(f"Cache dibuat: {C.CACHE_NPZ} ({n} klip, {os.path.getsize(C.CACHE_NPZ) / 1e6:.0f} MB)")
