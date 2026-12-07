"""ONE-TIME spectrogram PNG cache from rare_event_revision/window_manifest.csv.
Run before any model. Outputs spectrogram_cache_manifest.csv. Rerun resumes missing files.
Warning: ~360k images; allow significant disk space and generation time.
"""
from pathlib import Path
import os
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.signal import spectrogram
from matplotlib import colormaps
from PIL import Image

ROOT = Path(os.environ.get("PGFD_DATA_ROOT", r"C:\PGFD_data"))
DIR = ROOT / 'rare_event_revision'
CACHE = DIR / 'spectrogram_cache'
FS = 100
WINDOW_SIZE = 1000
IMG_SIZE = (224, 224)
N_PER_SEG = 128
N_OVERLAP = 64
REBUILD_CACHE = False  # True only when intentionally regenerating EVERY image


def settings_signature(manifest_path):
    h = hashlib.sha256()
    with manifest_path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    h.update(repr((FS, WINDOW_SIZE, IMG_SIZE, N_PER_SEG, N_OVERLAP,
                   'inferno', 'per-window-minmax', 'flipud', 'RGB')).encode())
    return h.hexdigest()


def generate_image(signal):
    _, _, sxx = spectrogram(signal, fs=FS, nperseg=N_PER_SEG,
                            noverlap=N_OVERLAP)
    log_sxx = 10 * np.log10(sxx + 1e-10)
    low, high = float(log_sxx.min()), float(log_sxx.max())
    scaled = ((log_sxx - low) / (high - low)) if high > low else np.zeros_like(log_sxx)
    rgb = np.asarray(colormaps['inferno'](scaled)[..., :3] * 255,
                     dtype=np.uint8)
    # Same orientation as the original on-the-fly implementation.
    img = Image.fromarray(np.flipud(rgb), mode='RGB')
    return img.resize(IMG_SIZE, resample=Image.Resampling.BILINEAR)


def main():
    source = DIR / 'window_manifest.csv'
    if not source.is_file():
        raise FileNotFoundError(f'Run rare-event partitioning first: {source}')
    df = pd.read_csv(source)
    for field in ('window_id', 'day', 'split', 'npy_file', 'start_sample', 'label'):
        if field not in df:
            raise ValueError(f'Missing manifest column: {field}')
    if not df.window_id.is_unique:
        raise ValueError('window_id must be unique.')
    signature = settings_signature(source)
    CACHE.mkdir(parents=True, exist_ok=True)
    meta_path = CACHE / 'cache_metadata.json'
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding='utf-8'))
        if old.get('signature') != signature and not REBUILD_CACHE:
            raise RuntimeError('Manifest or image settings changed. Set REBUILD_CACHE=True to regenerate.')
    # Unique filename includes both day and window start, never class/split changes.
    df['image_file'] = [str((CACHE / str(day) / f'w_{int(start):09d}.png').resolve())
                        for day, start in zip(df.day, df.start_sample)]
    if df.image_file.duplicated().any():
        raise ValueError('Duplicated day/start_sample in manifest.')
    current_path, current_signal = None, None
    created, reused = 0, 0
    for i, row in enumerate(df.itertuples(index=False), 1):
        path = Path(row.image_file)
        if path.exists() and not REBUILD_CACHE:
            reused += 1
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        if row.npy_file != current_path:
            current_signal = np.load(row.npy_file, mmap_mode='r')
            current_path = row.npy_file
        start = int(row.start_sample)
        signal = np.asarray(current_signal[start:start + WINDOW_SIZE], dtype=np.float64)
        if len(signal) != WINDOW_SIZE or not np.isfinite(signal).all():
            raise ValueError(f'Incomplete / invalid window {row.window_id}')
        image = generate_image(signal)
        temp = path.with_suffix('.tmp.png')
        image.save(temp, format='PNG', optimize=False)
        temp.replace(path)
        created += 1
        if i % 2000 == 0:
            print(f'{i:,}/{len(df):,} checked; new={created:,}, reused={reused:,}', flush=True)
    meta_path.write_text(json.dumps({'signature':signature,
                                    'format':'224x224 RGB Inferno STFT PNG',
                                    'windows':len(df)}, indent=2), encoding='utf-8')
    out = DIR / 'spectrogram_cache_manifest.csv'
    df.to_csv(out, index=False)
    print(f'Complete: {created:,} images generated, {reused:,} reused.\nManifest: {out}')
    print('Images cached for ALL three model scripts. No new spectrogram computation during training.')
    print('WARNING: timestamp/sample continuity remains to be verified.')

if __name__ == '__main__':
    main()
