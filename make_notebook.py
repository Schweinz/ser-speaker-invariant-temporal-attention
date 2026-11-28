"""Membuat Paper3_SER_Colab.ipynb (jalankan: python make_notebook.py)."""
import nbformat as nbf

REPO = 'https://github.com/Schweinz/ser-speaker-invariant-temporal-attention.git'
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# Paper 3 — Speaker-Invariant Temporal Attention Network untuk SER

Notebook ini menjalankan eksperimen Paper 3 dengan **cross-validation per aktor** (6 fold; tiap fold menguji
4 aktor yang tidak pernah dilihat saat training).

| Kondisi | Isi |
|---|---|
| **P0** | Baseline Paper 2: ResNet50V2 + SE + BiGRU atas 49 posisi spasial |
| **P1** | BiGRU membaca 14 langkah **waktu** (frekuensi dirata-rata) + attention pooling |
| **P2** | P1 + multi-task arousal/valensi |
| **P3** | P2 + speaker-adversarial (gradient reversal) — **usulan** |
| P4 (opsional) | P1 + speaker-adversarial saja |

**Runtime → Change runtime type → GPU (T4; A100 lebih cepat).** Jalankan sel berurutan.
Data dan hasil disimpan di `MyDrive/SER_Paper3`. Run yang sudah selesai otomatis dilewati, jadi kalau Colab
terputus cukup jalankan sel 1–6 lalu ulangi sel yang terputus.

**Perkiraan waktu per run (1 kondisi × 1 fold)**: ±10–15 menit di T4, ±4–6 menit di A100.
Satu kondisi untuk 6 fold ≈ 1–1,5 jam (T4).""")

md("## 1. Cek GPU")
code("""import tensorflow as tf
print("TensorFlow:", tf.__version__, "| GPU:", tf.config.list_physical_devices('GPU') or "TIDAK ADA")""")

md("## 2. Hubungkan Google Drive")
code("""from google.colab import drive
drive.mount('/content/drive')
import os
os.environ['SER3_BASE'] = '/content/drive/MyDrive/SER_Paper3'
os.environ['SER3_PAPER2'] = '/content/drive/MyDrive/SER_Advanced'   # dipakai ulang kalau ada
os.makedirs(os.environ['SER3_BASE'], exist_ok=True)
EXP = 'CV'       # hasil utama (fase 2 ≤80 epoch, patience 20, adversarial domain-confusion)
print(os.environ['SER3_BASE'], '| eksperimen:', EXP)""")

md("## 3. Ambil kode dari GitHub")
code(f"""import subprocess, shutil, glob
REPO = '{REPO}'
os.chdir('/content')                      # keluar dulu dari /content/repo sebelum folder itu dihapus
if os.path.exists('/content/repo'):
    shutil.rmtree('/content/repo')
r = subprocess.run(['git', 'clone', '-q', REPO, '/content/repo'], capture_output=True, text=True)
if r.returncode:
    raise RuntimeError('git clone gagal: ' + r.stderr)
print(subprocess.run(['git', '-C', '/content/repo', 'log', '-1', '--oneline'], capture_output=True, text=True).stdout)
%cd /content/repo""")

md("## 4. Install library")
code("""!pip install -q librosa opencv-python-headless scikit-learn scipy pandas tqdm joblib""")

md("""## 5. Dataset
Kalau spektrogram DIP Paper 2 (`MyDrive/SER_Advanced/enhanced_spectrograms`, 5.760 PNG) sudah ada, sel ini
tidak melakukan apa-apa. Kalau belum, file `.wav` RAVDESS disiapkan di `SER_Paper3/ravdess_data`
(dari zip di Drive atau diunduh dari Zenodo).""")
code("""import zipfile
BASE, P2 = os.environ['SER3_BASE'], os.environ['SER3_PAPER2']
n_p2 = len(glob.glob(f'{P2}/enhanced_spectrograms/*.png'))
if n_p2 >= 5760:
    print(f"Spektrogram Paper 2 ditemukan ({n_p2} PNG) → dipakai ulang, .wav tidak diperlukan.")
else:
    RAW = f'{BASE}/ravdess_data'; os.makedirs(RAW, exist_ok=True)
    if len(glob.glob(f'{RAW}/**/*.wav', recursive=True)) < 1440:
        zips = glob.glob(f'{BASE}/Audio_Speech_Actors*.zip') + glob.glob(f'{P2}/Audio_Speech_Actors*.zip') \\
             + glob.glob('/content/drive/MyDrive/Audio_Speech_Actors*.zip')
        zp = zips[0] if zips else '/content/ravdess.zip'
        if not zips:
            subprocess.run(['wget', '-q', '-O', zp,
                            'https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1'], check=True)
        zipfile.ZipFile(zp).extractall(RAW)
    print("File .wav:", len(glob.glob(f'{RAW}/**/*.wav', recursive=True)))""")

md("""## 6. Siapkan cache data
Menggabungkan 5.760 PNG menjadi satu file (`SER_Paper3/cache/ravdess_dip_uint8.npz`, ±290 MB) supaya training
cepat. Hanya lama saat pertama kali (±5–10 menit; ±40 menit kalau spektrogram harus dibuat dari awal).""")
code("""!python p3_data.py""")

md("""## 7. Uji cepat: P0, P2, dan P3 pada fold 0
P2 ikut dijalankan supaya efek adversarial (P3 vs P2) bisa dipisahkan dari efek multi-task (±40 menit di T4).
Lihat juga `spk_accuracy` di log P3: kalau jauh **di bawah** peluang (1/16 ≈ 6%), encoder hanya "menipu" diskriminator.""")
code("""!python p3_train.py --exp {EXP} --conds P0 P2 P3 --folds 0 --seeds 42""")

md("""### 7b. Rapikan hasil fold 0
Di folder `runs/CV`, P0 dan P3 fold 0 masih berasal dari kode versi pertama (fase 2 ≤60 epoch, GRL).
Sel ini menggantinya dengan run fold 0 dari `runs/CV2` yang memakai pengaturan final, supaya semua fold konsisten.
File lama dipindah ke `runs/CV_old_fold0`, bukan dihapus.""")
code("""import json
RUNS = f"{os.environ['SER3_BASE']}/runs"
os.makedirs(f'{RUNS}/CV_old_fold0', exist_ok=True)
for c in ['P0', 'P3']:
    for ext in ['.json', '.weights.h5']:
        old, new = f'{RUNS}/CV/{c}_f0_s42{ext}', f'{RUNS}/CV2/{c}_f0_s42{ext}'
        if os.path.exists(old) and json.load(open(f'{RUNS}/CV/{c}_f0_s42.json'))['args'].get('epochs2') == 60:
            if os.path.exists(new):
                shutil.move(old, f'{RUNS}/CV_old_fold0/'); shutil.copy(new, old)
                print('diganti:', os.path.basename(old))
for c in ['P0', 'P1', 'P2', 'P3']:
    p = f'{RUNS}/CV/{c}_f0_s42.json'
    if os.path.exists(p):
        a = json.load(open(p))['args']; print(c, 'fold 0: epochs2', a['epochs2'], '| patience', a['patience'])""")

md("""## 8. Eksperimen lengkap — semua fold, seed 42
Satu sel = satu kondisi untuk 6 fold. Hasil fold 0 dari sel 7 otomatis dilewati.""")
code("""!python p3_train.py --exp {EXP} --conds P0 --seeds 42""")
code("""!python p3_train.py --exp {EXP} --conds P1 --seeds 42""")
code("""!python p3_train.py --exp {EXP} --conds P2 --seeds 42""")
code("""!python p3_train.py --exp {EXP} --conds P3 --seeds 42""")
code("""# opsional: memisahkan efek adversarial tanpa multi-task
# !python p3_train.py --exp {EXP} --conds P4 --seeds 42""")

md("""### 8b. Kontrol: dari mana keuntungan P1?
P1 berbeda dari P0 dalam dua hal sekaligus: (1) BiGRU membaca sumbu **waktu** dengan attention, dan (2) fitur diambil
dari **conv4** (14×14) bukan conv5 (7×7). Dua kontrol ini memisahkan keduanya (±1–1,5 jam per kondisi):

| | conv5 (7×7) | conv4 (14×14) |
|---|---|---|
| BiGRU spasial (posisi diratakan) | P0 | **P6** |
| BiGRU temporal + attention | **P5** (7 langkah) | P1 (14 langkah) |""")
code("""!python p3_train.py --exp {EXP} --conds P5 P6 --seeds 42""")

md("""### 8b-2. Kontrol P5/P6 dengan seed tambahan + resolusi waktu 28 langkah (P7)
P5 dan P6 baru punya seed 42. P7 menguji apakah resolusi waktu yang lebih tinggi (conv3, 28 langkah) membantu lagi.""")
code("""!python p3_train.py --exp {EXP} --conds P5 P6 --seeds 123 2024""")
code("""!python p3_train.py --exp {EXP} --conds P7 --seeds 42 123 2024""")

md("""### 8c. Seed tambahan untuk P0 dan P1
Supaya mean ± SD dan uji statistik lebih kuat (±2,5 jam per seed).""")
code("""!python p3_train.py --exp {EXP} --conds P0 P1 --seeds 123""")
code("""!python p3_train.py --exp {EXP} --conds P0 P1 --seeds 2024""")

md("""## 9. Rangkuman dan uji statistik
Bisa dijalankan kapan saja, juga saat baru sebagian fold selesai.""")
code("""!python p3_report.py --exp {EXP} --ref P0
from IPython.display import Markdown, Image, display
R = f"{os.environ['SER3_BASE']}/report/{EXP}"
display(Markdown(open(f'{R}/summary.md').read())); display(Markdown(open(f'{R}/tests.md').read()))
for f in ['bar_acc.png', 'bar_uar.png', 'bar_speaker_probe_acc.png', 'attention.png']:
    if os.path.exists(f'{R}/{f}'): display(Image(filename=f'{R}/{f}', width=600))""")

md("## 10. t-SNE embedding: P0 vs P3 (fold 0)")
code("""!python p3_analyze.py --exp {EXP} --conds P0 P3 --fold 0 --seed 42
display(Image(filename=f'{R}/tsne_f0_s42.png', width=800))""")

md("## 11. Unduh hasil (ZIP, tanpa bobot model)")
code("""from google.colab import files
tmp = '/content/hasil_paper3'
shutil.rmtree(tmp, ignore_errors=True)
shutil.copytree(f"{os.environ['SER3_BASE']}/report", f'{tmp}/report')
os.makedirs(f'{tmp}/runs', exist_ok=True)
for p in glob.glob(f"{os.environ['SER3_BASE']}/runs/*/*.json"):
    d = f"{tmp}/runs/{os.path.basename(os.path.dirname(p))}"; os.makedirs(d, exist_ok=True); shutil.copy(p, d)
files.download(shutil.make_archive('/content/hasil_paper3', 'zip', tmp))""")

md("""### Catatan
- Angka utama untuk paper: **akurasi dan UAR (unweighted average recall)** mean ± SD lintas 6 fold.
- *Probe speaker* = seberapa mudah identitas aktor ditebak dari embedding; untuk P3 diharapkan lebih rendah dari P0.
- Pemetaan arousal/valensi ada di `config.py` (surprised dianggap positif, calm positif-rendah).
- Pengaturan bisa diubah lewat argumen, misalnya `--lam-max 0.5`, `--w-spk 1.0`, `--batch 8` (kalau memori GPU kurang).""")

nb['cells'] = C
nb.metadata.update({'accelerator': 'GPU', 'colab': {'provenance': [], 'gpuType': 'T4'},
                    'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}})
nbf.write(nb, 'Paper3_SER_Colab.ipynb')
print(len(C), 'sel')
