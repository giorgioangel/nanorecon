"""Render the four row-124 comparisons from one completed nanorecon run."""

import json
import shutil
import argparse
import csv
import math
import subprocess as sp
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import CubicHermiteSpline


ROOT = Path(__file__).resolve().parent
W, H, PANEL = 3840, 2160, 292
V = H - PANEL
N, FPS = 4635, 60
STEP = 216
VARIANTS = ('original', 'slow', 'synchronized', 'locked')
WINDOWS = {'A': (-0.01, 0.108), 'B': (-0.01, 0.108), 'C': (-0.10, 0.20), 'D': (-0.19, 0.29)}
COLORS = dict(A='#F1BD7C', B='#9FBFFF', C='#7EE8D0', D='#E7B5F1')
BG = '#0e1319'
FG = '#F6F9FC'
SUB = '#B9C4CF'


def inputs(base):
    # The first key is the validation winner. Held-out scores never choose a movie.
    key, p = next(iter(json.loads((base / 'selected.json').read_text()).items()))
    angle, method, kernel, _ = key.split('__')
    kind = {'linear': 'Linear', 'keys_cubic': 'Keys cubic', 'lanczos3': 'Lanczos-3'}[kernel]
    sampling = 'Individual' if angle == 'individual_exposure_angles' else 'Uniform'
    amount = p['unsharp_amount']
    eps = p.get('tikhonov_epsilon')
    modes = dict(
        A=('2025 HA', 'Uniform angles', '1000', '4   ·   σ 1.2 px', 'Off'),
        B=('2025 HA + geometry & time fixes', 'Uniform angles', '1000', '4   ·   σ 1.2 px', 'Off'),
        C=(
            f'Optimized · {kind} {method.upper()}',
            f'{sampling} · wide window',
            f'{p["paganin_delta_beta"]:.2f}' if p['paganin_delta_beta'] else 'Off',
            f'{amount:.3f}   ·   σ {p["unsharp_sigma_px"]:.3f} px' if amount else 'Off',
            f'ε {eps:.3f}' if eps else 'Off',
        ),
        D=('Unfiltered', 'Ram-Lak  ·  Wide window', 'Off', 'Off', 'Off'),
    )
    prefix = 'uniformly_rebinned_angles__ghbp__linear__'
    keys = dict(
        A=prefix + 'historical_ha_2025',
        B=prefix + 'geometry_and_timing_only',
        C=key,
        D=prefix + 'no_phase_retrieval',
    )
    images = {
        mode: np.load(base / 'held_out/full' / f'{name}.npy', mmap_mode='r') for mode, name in keys.items()
    }
    for a in images.values():
        assert a.shape == (N, N) and a.dtype == np.float32
    return images, modes


regions = {
    r['region_id']: (int(r['x']) + 128, int(r['y']) + 128)
    for r in csv.DictReader((ROOT / 'config/compressed_regions.csv').open())
}


def path():
    cx, cy = regions['challenge-center-01']
    ex, ey = regions['east-03']
    nx, ny = regions['challenge-northeast-02']
    # Coordinates are native sample centres. Interpolate the magnification in log space.
    pts = np.array(
        [
            [2317, 2317, 4980],
            [cx - 85, cy + 180, 810],
            [cx, cy, 350],
            [cx + 118, cy - 53, 255],
            [cx + 215, cy - 92, 269],
            [ex - 231, ey - 290, 350],
            [ex - 100, ey - 384, 291],
            [nx - 265, ny + 42, 235],
        ],
        dtype=float,
    )
    pts[:, 2] = np.log(pts[:, 2])
    speeds = np.array(
        [
            [0, 0, 0],
            [33, -72, -0.285],
            [19, -22, -0.095],
            [20, -8, -0.028],
            [24, -9, 0.035],
            [29, -17, 0],
            [26, -16, -0.052],
            [0, 0, 0],
        ]
    )
    return CubicHermiteSpline(np.arange(8) * STEP / FPS, pts, speeds)


def position(i, step, locked):
    if locked:
        cx, cy = regions['challenge-center-01']
        t = min(i / (step - 1), 1)
        h = 4980 * math.exp(t**3 * (10 + t * (6 * t - 15)) * math.log(256 / 4980)) if t < 1 else 256.0
        u = (4980 - h) / (4980 - 256)
        return 2317 + u * (cx - 0.5 - 2317), 2317 + u * (cy - 0.5 - 2317), h
    x, y, lh = camera((i + 0.5) * STEP / (step * FPS))
    return x, y, math.exp(lh)


camera = path()


@lru_cache(None)
def font(size, weight=500, width=100):
    face = Path('/usr/share/fonts/truetype/ubuntu/UbuntuSans[wdth,wght].ttf')
    if not face.exists():
        from matplotlib.font_manager import FontProperties, findfont

        style = 'bold' if weight >= 600 else 'normal'
        return ImageFont.truetype(
            findfont(FontProperties(family='DejaVu Sans', weight=style)), round(size * 0.81)
        )
    f = ImageFont.truetype(str(face), size)
    f.set_variation_by_axes([width, weight])
    return f


@lru_cache(None)
def panel(mode):
    p = Image.new('RGB', (W, PANEL), BG)
    d = ImageDraw.Draw(p)
    title, tech, *params = MODES[mode]
    accent = COLORS[mode]
    d.rounded_rectangle((94, 64, 106, 228), 6, accent)
    d.text(
        (154, 99),
        'PHerc0306B    /    HA row 124    /    ' + tech,
        font=font(46, 540),
        fill=accent,
        anchor='ls',
    )
    d.text((151, 219), title, font=font(89, 665, 92), fill=FG, anchor='ls')
    for x, label, number in zip([1590, 2010, 2720], ['Paganin  δ/β', 'Unsharp', 'Tikhonov'], params):
        d.text((x, 104), label, font=font(50, 520), fill=SUB, anchor='ls')
        d.text((x, 211), number, font=font(65, 565), fill=FG, anchor='ls')
    for x in [1498, 3140]:
        d.line((x, 65, x, 226), fill='#344150', width=3)
    return p


def bar(h, div):
    px = V / h / 8.64
    step = next(m for m in [10000, 5000, 2000, 1000, 500, 200, 100] if m * px <= 495)
    label = f'{step // 1000} mm' if step >= 1000 else f'{step} µm'
    return gauge(label, round(step * px / 2), div)


@lru_cache(1024)
def gauge(label, half, div):
    strip = Image.new('RGB', (640, PANEL), BG)
    d = ImageDraw.Draw(strip)
    d.text((250, 114), label, font=font(60, 570), anchor='ms', fill=FG)
    for x in (250 - half, 250 + half):
        d.line((round(x), 165, round(x), 208), width=7, fill=FG)
    d.line((round(250 - half), 187, round(250 + half), 187), width=8, fill=FG)
    return yuv(resize(strip, div))


def build():
    import ctypes as ct
    from tempfile import TemporaryDirectory

    global sampler
    with TemporaryDirectory() as tmp:
        so = tmp + '/sampler.so'
        sp.run(
            [
                'g++',
                '-std=c++17',
                '-fPIC',
                '-O3',
                '-march=native',
                '-ffast-math',
                '-shared',
                str(ROOT / 'native/sample.cpp'),
                '-o',
                so,
            ],
            check=True,
        )
        sampler = ct.CDLL(so).render
    sampler.argtypes = [
        ct.c_void_p,
        ct.c_int,
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_double,
        ct.c_double,
        ct.c_double,
        ct.c_float,
        ct.c_float,
    ]


def yuv(im):
    r, g, b = np.asarray(im, dtype='f').transpose(2, 0, 1) / 255
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b

    def chroma(val):
        grid = val.reshape(val.shape[0] // 2, 2, val.shape[1] // 2, 2)
        return np.uint8(np.rint(128 + 224 * grid.mean(axis=(1, 3))))

    return np.uint8(np.rint(16 + 219 * y)), chroma((b - y) / 1.8556), chroma((r - y) / 1.5748)


def planes(buf):
    j = W * H
    return (
        buf[:j].reshape(H, W),
        buf[j : j * 5 // 4].reshape(H // 2, W // 2),
        buf[j * 5 // 4 :].reshape(H // 2, W // 2),
    )


def resize(image, div):
    return (
        image
        if div == 1
        else image.resize((image.width // div, image.height // div), Image.Resampling.LANCZOS)
    )


@lru_cache(None)
def overlay(m, div):
    return yuv(resize(panel(m), div))


def draw(x, y, h, modes):
    div = 2 if len(modes) == 4 else 1
    w, height, v = W // div, H // div, V // div
    pitch = h / v
    arr = np.empty(H * W * 3 // 2, dtype=np.uint8)
    channels = planes(arr)
    for c in channels[1:]:
        c.fill(128)
    tile = np.empty((v, w), dtype=np.uint8)
    gauge = bar(h, div)
    for n, m in enumerate(modes):
        status = sampler(images[m].ctypes.data, N, tile.ctypes.data, w, v, x, y, pitch, *WINDOWS[m])
        if status:
            raise RuntimeError(f'Sampling failed for {m}')
        if (
            div == 2
            and m in 'CD'
            and math.hypot(abs(x - 2317) + w * pitch / 2, abs(y - 2317) + v * pitch / 2) > 2317
        ):
            dx = x - 2317 + (np.arange(w) - (w - 1) / 2) * pitch
            dy = y - 2317 + (np.arange(v) - (v - 1) / 2) * pitch
            tile[dy[:, None] ** 2 + dx**2 > 2317**2] = 35
        left, top = (n % div) * w, (n // div) * height
        channels[0][top : top + v, left : left + w] = tile
        for plane, caption, scale, factor in zip(channels, overlay(m, div), gauge, (1, 2, 2)):
            footer = plane[
                (top + v) // factor : (top + height) // factor, left // factor : (left + w) // factor
            ]
            footer[:] = caption
            footer[:, -scale.shape[1] :] = scale
    if div == 2:
        channels[0][:, w - 2 : w + 2] = 31
    return arr


def encode(filename, variant):
    locked = variant == 'locked'
    seq = 'AABCDCBCDC' if locked else 'ABCDCBC'
    step = STEP if variant == 'original' else 5 * FPS
    count = len(seq) * step
    stills = {m: draw(*position(step, step, True), m) for m in 'ABCD'} if locked else {}

    def frame(i):
        modes = 'ABCD' if variant == 'synchronized' else seq[i // step]
        if locked and i >= step:
            return stills[modes]
        return draw(*position(i, step, locked), modes)

    import time

    options = [
        'ffmpeg',
        '-hide_banner',
        '-y',
        '-loglevel',
        'warning',
        '-f',
        'rawvideo',
        '-pixel_format',
        'yuv420p',
        '-video_size',
        f'{W}x{H}',
        '-framerate',
        str(FPS),
        '-i',
        '-',
        '-vf',
        'setsar=1',
        '-an',
        '-c:v',
        'libx264',
        '-preset',
        'medium',
        '-crf',
        '11',
        '-threads',
        '24',
        '-x264-params',
        'aq-mode=2:aq-strength=0.85:deblock=-1,-1',
        '-colorspace',
        'bt709',
        '-color_primaries',
        'bt709',
        '-color_trc',
        'bt709',
        '-color_range',
        'tv',
        '-g',
        str(step),
        '-force_key_frames',
        f'expr:gte(n,n_forced*{step})',
        '-movflags',
        '+faststart',
        '-metadata',
        'title=PHerc0306B | HA row 124 | Reconstruction comparison',
        str(filename),
    ]
    t = time.monotonic()
    with sp.Popen(options, stdin=sp.PIPE) as proc, ThreadPoolExecutor(4) as pool:
        for first in range(0, count, 16):
            for f in pool.map(frame, range(first, min(first + 16, count))):
                proc.stdin.write(f)
            n = min(first + 16, count)
            dt = time.monotonic() - t
            print(f'{n}/{count}   {dt:.1f} s   {n / dt:.1f} fps', flush=True)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('ffmpeg failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refit', action='store_true', help='Read the results of run.py --refit.')
    parser.add_argument('--only', choices=VARIANTS, help='Render one movie. Default is all four.')
    args = parser.parse_args()
    base = ROOT / 'work' / ('sequences' if args.refit else 'sequence_replay')
    if not (base / 'selected.json').is_file():
        parser.error('First run uv run run.py' + (' --refit' if args.refit else ''))
    if not shutil.which('ffmpeg') or not shutil.which('g++'):
        parser.error('Install FFmpeg with libx264 and g++ to render video.')
    images, MODES = inputs(base)
    build()
    output = base / 'videos'
    output.mkdir(exist_ok=True)
    for variant in [args.only] if args.only else VARIANTS:
        movie = output / f'HA124_{variant}_4K60.mp4'
        print(movie, flush=True)
        tmp = movie.with_suffix('.part.mp4')
        encode(tmp, variant)
        tmp.replace(movie)
