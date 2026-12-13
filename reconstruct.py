"""HA scan 5. All vertical coordinates are relative to the first exposure of the turn."""

import csv
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import h5py
import numpy as np
from numpy.ctypeslib import ndpointer
from scipy import fft

sys.path.insert(0, str(Path(".build").resolve()))
root = Path(os.environ.get("NANORECON_WORK","work/sequence_replay"))
cache = root / "strips"
cfg = json.loads(Path("config/detector_calibration.json").read_text())
rows = list(csv.DictReader(Path("config/compressed_regions.csv").open()))
master = next(Path("data/PHerc0306B").glob("**/HA/*_0001/*.h5"))
VIEW_COUNT, DETECTOR_WIDTH, STRIP_HEIGHT = 13000, 2528, 46
distance = 1.1919883738942316
pitch = 8.64e-6
historical_center_px = 2317.245
historical_reconstruction = "uniformly_rebinned_angles__ghbp__linear__historical_ha_2025"
geometry_and_timing_only = "uniformly_rebinned_angles__ghbp__linear__geometry_and_timing_only"
field = cfg["smear_coefficients"]
unfiltered = dict(paganin_delta_beta=0.0, unsharp_amount=0.0, unsharp_sigma_px=0.0)
published_filters = dict(paganin_delta_beta=1000.0, unsharp_amount=4.0, unsharp_sigma_px=1.2)
controls = dict(
    published_phase_and_unsharp=published_filters,
    no_phase_retrieval=unfiltered,
)
f32 = ndpointer("f", flags="C_CONTIGUOUS")
f64 = ndpointer("d", flags="C_CONTIGUOUS")
i32 = ndpointer("i", flags="C_CONTIGUOUS")
I = ctypes.c_int
NOMINAL_A = 0.2


def current_a(measurement):
    ma = measurement["current"]
    if ma.attrs["units"] != "mA" or not np.all(np.isfinite(ma[:]) & (ma[:] > 0)):
        raise ValueError(f"Invalid current data in {ma.name}")
    return ma[:] * 1e-3


def average(measurement, dark=None, normalize=False):
    """Match etfscan's dark-preserving 0.2 A flat normalization in small batches."""
    data = measurement["det3"]
    total = np.zeros(data.shape[1:], "d")
    if normalize:
        scale = np.float32(NOMINAL_A) / current_a(measurement).astype("f")
    for start in range(0, len(data), 10):
        block = data[start : start + 10]
        if np.any(block.max(axis=(1, 2)) == 0):
            raise ValueError(f"Missing calibration frames in {data.name} near {start}")
        if normalize:
            block = dark + (block.astype("f") - dark) * scale[start : start + 10, None, None]
        total += block.sum(axis=0, dtype="d")
    return (total / len(data)).astype("f")


def prepare(folder):
    """Read one plane, caching only 66 rows per exposure for both geometries."""
    dest = root / folder
    for p in (dest / "crops", dest / "ray_predictions", dest / "full", cache):
        p.mkdir(exist_ok=True, parents=True)
    mask = np.loadtxt("config/withheld_view_pairs.csv", delimiter=",", skiprows=1, dtype=int)
    assert mask.shape == (130, 2) and len(np.unique(mask)) == 260
    ids = mask[:, int(folder == "held_out")]
    ids = np.r_[ids, ids + VIEW_COUNT // 2]
    assert ids.min() > 2 and ids.max() < VIEW_COUNT - 3 and np.diff(ids).min() > 4
    np.save(dest / "withheld_views.npy", ids)
    with h5py.File(master) as f:
        scan = f["1.1/technique/scan"]
        np.testing.assert_allclose(
            [scan[k][()] for k in ("tomo_n", "energy", "sample_pixel_size", "effective_propagation_distance")],
            [VIEW_COUNT, 116, 8.64, distance * 1000],
        )
        dark = average(f["2.1/measurement"])
        before, after = [average(f[f"{k}.1/measurement"], dark, True) - dark for k in (3, 7)]
        m, monitor = f["5.1/measurement"], f["5.2/measurement"]
        turn = slice(78000, 91000)
        angle = m["mrsrot"][turn]
        angle += 360 * np.rint((m["mrsrot_trig"][turn] - angle) / 360)
        # Check each exposure midpoint against its opening and closing encoder ticks.
        for channel, scale, centers in [("mrsrot", -1 / 11111.1111, angle), ("mrsz", 0.0002, m["mrsz"][turn])]:
            ticks = m[channel + "_raw"][2 * turn.start : 2 * turn.stop].astype(float).reshape(-1, 2)
            np.testing.assert_allclose((ticks * scale).mean(1), centers, atol=2e-10, rtol=0)
        np.testing.assert_allclose(np.diff(m["timer_trig"][turn]), 0.033, atol=2e-6, rtol=0)
        np.testing.assert_allclose(m["timer_delta"][turn], 0.030, atol=2e-6, rtol=0)
        frac = np.interp(angle, [f["4.1/measurement/mrsrot"][0], f["6.1/measurement/mrsrot"][-1]], [0.0, 1.0])
        control = np.interp(m["epoch_trig"][turn], monitor["epoch"][:], current_a(monitor))
        z = m["mrsz"][turn] * 1e-3

    # Row 124 uses the last available pixels. Center its cache on 122.
    row, center = (74, 74) if folder == "development" else (124, 122)
    y = center - (z - z[0]) / pitch
    origin = np.clip(np.floor(y).astype("int64") - 32, 0, 1134)
    uncorrected_rows = y - y[0] + row
    corrected_rows = 599.5 + (uncorrected_rows - 599.5) / cfg["axial_scale"]
    timing_offset_views = (corrected_rows - 599.5) * cfg["seconds_per_detector_row"] / 0.033
    corrected_rows += timing_offset_views * (1050 / VIEW_COUNT) / cfg["axial_scale"]
    angles_deg = angle - 2520 + timing_offset_views * 360 / VIEW_COUNT
    assert np.diff(np.r_[angles_deg, angles_deg[0] + 360]).min() > 0
    np.savez(
        dest / "exposure_geometry.npz",
        origin=origin,
        uncorrected_rows=uncorrected_rows,
        corrected_rows=corrected_rows,
        uncorrected_angles_deg=angle - 2520,
        angles_deg=angles_deg,
    )
    np.save(dest / "corrected_angles_rad.npy", np.deg2rad(angles_deg))
    for b in range(130):
        strip = np.empty((100, 66, DETECTOR_WIDTH), "f")
        with h5py.File(master.parent / f"scan0005/det3_{b + 780:04d}.h5") as f:
            data = f["entry_0000/instrument/det3/data"]
            for j in range(100):
                i = 100 * b + j
                r = slice(origin[i], origin[i] + 66)
                t = np.float32(frac[i])
                strip[j] = (
                    (data[j, r] - dark[r]) * np.float32(0.2 / control[i]) / ((1 - t) * before[r] + t * after[r])
                )
        assert np.isfinite(strip).all()
        np.save(cache / f"{b}.npy", strip)
        if b % 20 == 0:
            print(folder, "calibrated", (b + 1) * 100, flush=True)


def rectify(folder, corrected):
    """Apply one common pose before parity splitting. Check every sampled row."""
    lib = ctypes.CDLL(".build/rectify.so")
    lib.rectify.argtypes = [f32, f32, f64, ndpointer("int64", flags="C_CONTIGUOUS"), I, I, f64]
    lib.strip_rows.argtypes = [f64, I, I, f64, i32, i32]
    lib.rectify.restype = lib.strip_rows.restype = None
    pose = np.load(root / folder / "exposure_geometry.npz")
    y = pose["corrected_rows" if corrected else "uncorrected_rows"]
    origin = pose["origin"]
    coeff = np.array(cfg["inverse_distortion_model"]["eu"] + cfg["inverse_distortion_model"]["ev"])
    if corrected:
        lo, hi = np.empty((2, VIEW_COUNT), "i")
        lib.strip_rows(y, VIEW_COUNT, DETECTOR_WIDTH, coeff, lo, hi)
        np.save(root / folder / "detector_row_bounds.npy", [lo, hi])
        if folder == "held_out":
            gap = lo - np.load(root / "development/detector_row_bounds.npy")[1] - 1
            assert gap.min() >= 0
            print("Unused detector rows between planes", gap.min(), gap.max(), flush=True)
    else:
        lo, hi = np.floor(y - 22), np.floor(y + 23) + 1
    assert (lo >= origin).all() and (hi < origin + 66).all()
    for b in range(130):
        src = np.load(cache / f"{b}.npy", mmap_mode="r")
        sl = slice(100 * b, 100 * b + 100)
        dst = np.empty((100, STRIP_HEIGHT, DETECTOR_WIDTH), "f")
        lib.rectify(src, dst, y[sl], origin[sl], 100, int(corrected), coeff)
        assert np.isfinite(dst).all()
        yield sl, dst


# Tile the 2D transmission filter across the detector, blending 64 px at seams.
TILE_WIDTH, TILE_PADDING, FFT_WIDTH, FFT_HEIGHT, FREQUENCY_COUNT = 316, 98, 512, 96, 257
v = np.arange(-22, 24)
A = np.pi * 1.239842e-3 / 116 * distance * 1e6 / 8.64**2


def kernels(parameters):
    import cupy as cp

    fy, fx = np.meshgrid(fft.fftfreq(FFT_HEIGHT), fft.rfftfreq(FFT_WIDTH), indexing="ij")
    a, b, c, d, e, g = field
    discrete = (np.sin(np.pi * fx) ** 2 + np.sin(np.pi * fy) ** 2) / np.pi**2
    bank = np.empty((3, 8, FREQUENCY_COUNT, STRIP_HEIGHT, len(parameters)), np.complex64)
    for k, p in enumerate(parameters):
        transfer = 1 / (1 + A * float(p["paganin_delta_beta"]) * discrete)
        if p["unsharp_amount"] > 0:
            s = p["unsharp_sigma_px"]

            def gf(f):
                grid = np.arange(-16, 17)
                weights = np.exp(-0.5 * (grid / s) ** 2)
                return np.cos(2 * np.pi * f[..., None] * grid) @ (weights / weights.sum())

            transfer *= 1 + p["unsharp_amount"] * (1 - gf(fx[0])[None] * gf(fy[:, 0])[:, None])
        eps = p.get("tikhonov_epsilon", 1.0)
        for iy, row in enumerate([0, 599.5, 1199]):
            Y = (row - 599.5) * 0.001
            X = ((np.arange(8) * TILE_WIDTH + (TILE_WIDTH - 1) / 2) - 1263.5) * 0.001
            sx = (a * X + b * Y + e)[:, None, None]
            sy = (c * X + d * Y + g)[:, None, None]
            psf = np.exp(-2 * np.pi**2 * p.get("blur_sigma_px", 0.0) ** 2 * (fx**2 + fy**2)) * np.sinc(
                p.get("motion_smear_multiplier", 0.0) * (sx * fx + sy * fy)
            )
            psf[:, FFT_HEIGHT // 2, :] = 0.5 * (
                psf[:, FFT_HEIGHT // 2, :]
                + np.exp(-2 * np.pi**2 * p.get("blur_sigma_px", 0.0) ** 2 * (fx[0] ** 2 + 0.25))
                * np.sinc(p.get("motion_smear_multiplier", 0.0) * (sx * fx[0] + sy * 0.5))[:, 0]
            )
            psf[:, :, -1] = 0.5 * (psf[:, :, -1] + psf[:, (-np.arange(FFT_HEIGHT)) % FFT_HEIGHT, -1])
            kernel = transfer * (1 + eps) * psf / (psf * psf + eps)
            filt = fft.ifft(kernel, axis=1)[:, (-v) % FFT_HEIGHT, :]
            filt /= filt.sum(axis=1)[:, None, :1]
            bank[iy, :, :, :, k] = filt.transpose(0, 2, 1)
    return cp.asarray(bank)


def make_index():
    import cupy as cp

    ix = np.arange(FFT_WIDTH)[None] + TILE_WIDTH * np.arange(8)[:, None] - TILE_PADDING
    ix = np.where(ix < 0, -1 - ix, np.where(ix >= DETECTOR_WIDTH, 2 * DETECTOR_WIDTH - 1 - ix, ix))
    return cp.asarray(ix)


def apply(unfiltered, ys, bank, index):
    import cupy as cp

    n = len(ys)
    nf = bank.shape[-1]
    result = cp.empty((n, nf, DETECTOR_WIDTH), "f")
    frames = cp.asarray(unfiltered)[:, :, index].transpose(2, 0, 1, 3)
    spec = cp.ascontiguousarray(cp.fft.rfft(frames, axis=-1).transpose(0, 3, 1, 2))
    t = cp.asarray(ys / 599.5, dtype="f")[None, None, :, None]
    comb = cp.matmul(spec, bank[1])
    comb += cp.maximum(1 - t, 0) * (cp.matmul(spec, bank[0]) - comb) + cp.maximum(t - 1, 0) * (
        cp.matmul(spec, bank[2]) - comb
    )
    cropped = cp.fft.irfft(comb.transpose(0, 2, 3, 1), axis=-1)
    result[:] = (
        cropped[:, :, :, TILE_PADDING : TILE_PADDING + TILE_WIDTH]
        .transpose(1, 2, 0, 3)
        .reshape(n, nf, DETECTOR_WIDTH)
    )
    w = 0.5 - 0.5 * cp.cos(cp.linspace(0, cp.pi, 64, dtype="f"))
    for j in range(1, 8):
        result[:, :, j * TILE_WIDTH - 32 : j * TILE_WIDTH + 32] = (1 - w) * cropped[
            j - 1, :, :, TILE_PADDING + TILE_WIDTH - 32 : TILE_PADDING + TILE_WIDTH + 32
        ] + w * cropped[j, :, :, TILE_PADDING - 32 : TILE_PADDING + 32]
    return result.get()


def project(data, angles, axis, method, backend):
    from nabuxx import ghbp_cuda_py as gpu

    th = np.asarray(angles, "f")
    if method == "ghbp":
        a = gpu.recon_on_device(data, -th, 4635, axis, 1.0e9, 8.64, 0, 2, 8, 1 / 0.000864, True)
    else:
        a = gpu.fbp_backproj_on_device(data, th, 4635, axis, 0, 0, True, 1 / 0.000864, True)
    assert np.isfinite(a).all() and a.std() > 0 and a.shape == (4635, 4635)
    return a


def fill_withheld_views(z, angles, ix):
    """Interpolate only from retained angles of this reconstruction."""
    assert ix.min() > 0 and ix.max() < len(z) - 1 and np.diff(ix).min() > 1
    t = ((angles[ix] - angles[ix - 1]) / (angles[ix + 1] - angles[ix - 1]))[:, None, None]
    z[ix] = z[ix - 1] * (1 - t) + z[ix + 1] * t


def accumulate(folder, mode, angle_sampling, signals, directory):
    """One native ETF pass per angular sampling method and split. Each channel is one filter."""
    from nabuxx import etfscan, gridded_accumulator

    native_phase = signals is None
    historical = native_phase and historical_reconstruction in json.loads(
        (directory.parent / "tasks.json").read_text()
    )
    axis = historical_center_px if historical else cfg["rotation_center_px"]
    use_individual_angles = angle_sampling == "individual_exposure_angles"
    dest = root / folder
    views = np.arange(mode, VIEW_COUNT, 2) if mode < 2 else np.arange(VIEW_COUNT)
    angles_deg = np.load(dest / "exposure_geometry.npz")[
        "uncorrected_angles_deg" if historical else "angles_deg"
    ][views]
    n = len(views)
    uniform = np.arange(n) * 360.0 / n
    k = 1 if native_phase else len(signals)
    margin = 20 if native_phase else 0
    start = 22 if native_phase else 1
    phase_settings = None
    if native_phase:
        phase_settings = dict(
            distance_m=distance,
            energy_kev=116.0,
            delta_beta=1000.0,
            pixel_size_m=pitch,
            margin_up=20,
            margin_down=20,
            unsharp=dict(sigma=1.2, coeff=4.0, method="gaussian", sigma_2=0.0, coeff_2=0.0),
        )
    with h5py.File(directory / "projections.h5", "w") as f:
        g = f.create_group("globals")
        g["bliss_original_files"] = [str(master.resolve())]
        g["beam_energy_kev"] = 116.0
        g["distance_m"] = distance
        g["estimated_cor_from_motor_pix"] = axis - 1263.5
        for dim in "xy":
            g[dim + "_pixel_size_m"] = pitch
            g[dim + "_original_pixel_size_m"] = pitch
        a = f.create_group("framewise")
        for key in ["angles_deg", "unwrapped_angles_deg"]:
            a[key] = uniform if use_individual_angles else angles_deg
        for key in ["y_translation_m", "z_translation_m", "lateral_correction_m"]:
            a[key] = np.zeros(n)
        a["control"] = np.full(n, 0.2)
        a["count_time"] = np.full(n, 0.03)
        ds = f.create_dataset("data", (n, STRIP_HEIGHT if native_phase else k + 2, DETECTOR_WIDTH), dtype="f")
        if native_phase:
            # The geometry-only control shares the historical phase worker and GHBP.
            blocks = rectify(folder, False) if historical else corrected_strips()
            for sl, block in blocks:
                if mode < 2:
                    ds[sl.start // 2 : sl.stop // 2] = block[mode::2]
                else:
                    ds[sl] = block
        else:
            for i in range(0, n, 100):
                part = signals[:, views[i : i + 100]].transpose(1, 0, 2)
                ds[i : i + 100] = np.pad(part, ((0, 0), (1, 1), (0, 0)), mode="edge")
        if mode < 3:
            ids = np.load(dest / "withheld_views.npy")
            ix = ids if mode == 2 else ids[ids % 2 == mode] // 2
            fill_withheld_views(ds, angles_deg, ix)

    scan = etfscan.EtfScan(str(directory), 8, [0, 0, 0, 0], "", False)
    scan.tune_span_info(float(margin), False, 5.0)
    data = np.zeros((n, k, DETECTOR_WIDTH), "f")
    weights = np.zeros_like(data)
    acc = gridded_accumulator.GriddedAccumulator(
        scan,
        data,
        weights,
        0.0,
        {
            "apply_ramp_filter": True,
            "ramp_filter_pad_stretch": 1,
            "mend_null_weights": {"fractional_threshold": 0.0},
            "do_divide_by_weights": True,
            "take_log": {"clip_min": 1e-6, "clip_max": 10.0},
            "rebalance": {"rot_center": axis},
            "chebychev_straightening": False,
            "paganin": phase_settings,
        },
    )
    acc.set_vertical_range(np.array([start, start + k], dtype="i4"))
    acc.read_and_process(96)
    data = data.reshape(k, n, DETECTOR_WIDTH)
    if use_individual_angles:
        spacing = np.diff(np.r_[angles_deg[-1] - 360, angles_deg, angles_deg[0] + 360])
        weight = 0.5 * (spacing[1:] + spacing[:-1]) * n / 360.0
        data *= weight[None, :, None].astype("f")
    assert np.isfinite(data).all() and (data.std(axis=(1, 2)) > 0).all()
    return data, np.deg2rad(angles_deg if use_individual_angles else uniform)


def backproject(folder, interpolator, tasks, stage):
    """Reuse the same filtered sinogram for either projector in a fixed CUDA process."""
    from nabuxx import ghbp_cuda_py  # noqa: F401 - load the shared library before checking its path

    library = Path(
        ".build", "nabuxx" if interpolator == "linear" else interpolator, "libghbp_cuda.so"
    ).resolve()
    assert str(library) in Path("/proc/self/maps").read_text(), f"Wrong CUDA library for {interpolator}"
    dest = root / folder
    ids = np.load(dest / "withheld_views.npy")
    forward_project = ctypes.CDLL(".build/forward.so").project
    forward_project.argtypes = [f32, I, f64, I, ctypes.c_double, f32, I]
    forward_project.restype = None
    for name, idx in tasks.items():
        angle_sampling, backprojector, backend, filter_family = name.split("__", 3)
        if backend != interpolator:
            continue
        axis = historical_center_px if name == historical_reconstruction else cfg["rotation_center_px"]
        crops = []
        for path in sorted(stage.glob(f"{angle_sampling}__?.npy")):
            mode = int(path.stem[-1])
            data = np.load(path, mmap_mode="r")[idx]
            angles = np.load(path.with_suffix(".angles.npy"))
            img = project(data, angles, axis, backprojector, interpolator)
            if mode < 2:
                crops.append(
                    [img[y : y + 256, x : x + 256] for x, y in [(int(r["x"]), int(r["y"])) for r in rows]]
                )
            elif mode == 2:
                # The forward model always predicts the same corrected detector coordinates.
                ray_predictions = np.empty((len(ids), DETECTOR_WIDTH), "f")
                angles_rad = np.load(dest / "corrected_angles_rad.npy")[ids].copy()
                forward_project(
                    img,
                    len(img),
                    angles_rad,
                    len(ids),
                    cfg["rotation_center_px"],
                    ray_predictions,
                    DETECTOR_WIDTH,
                )
                assert np.isfinite(ray_predictions).all()
                np.save(dest / "ray_predictions" / name, ray_predictions)
            else:
                np.save(dest / "full" / name, img)
        if crops:
            np.save(dest / "crops" / name, np.asarray(crops))
        print("Saved", folder, name, flush=True)


def worker(stage, job, *args, env=None):
    # Upstream workers write verbose diagnostics even with phase logging disabled.
    log = root / "native.log"
    with log.open("a") as f:
        try:
            subprocess.run(
                [sys.executable, __file__, str(stage), job, *args],
                check=True,
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
            )
        except subprocess.CalledProcessError:
            print(log.read_text()[-2400:], file=sys.stderr)
            raise


def corrected_strips():
    for b in range(130):
        yield slice(100 * b, 100 * b + 100), np.load(cache / f"{b}.npy", mmap_mode="r")


class InvalidTransmission(ValueError):
    """The native negative logarithm is undefined for these filter outputs."""


def execute(folder, jobs, render=False):
    """Batch up to eight phase filters. Native HDF5 and CUDA get isolated processes."""
    print(folder, "full" if render else "masked", len(jobs), "cases", next(iter(jobs)), flush=True)
    parameters = []
    tasks = {}
    for key, p in jobs.items():
        if p not in parameters:
            parameters.append(p)
        tasks[key] = parameters.index(p)
    assert 0 < len(parameters) <= 8
    native_phase = historical_reconstruction in jobs or geometry_and_timing_only in jobs
    assert not native_phase or len(jobs) == 1
    dest = root / folder
    with tempfile.TemporaryDirectory(dir=os.getenv("NANORECON_TMP", root)) as tmp:
        stage = Path(tmp)
        if not native_phase:
            y = np.load(dest / "exposure_geometry.npz")["corrected_rows"]
            signals = np.lib.format.open_memmap(
                stage / "signals.npy", mode="w+", dtype="f", shape=(len(parameters), VIEW_COUNT, DETECTOR_WIDTH)
            )
            bank, index = kernels(parameters), make_index()
            for sl, strip in corrected_strips():
                signals[:, sl] = apply(strip, y[sl], bank, index).transpose(1, 0, 2)
                if unfiltered in parameters:
                    signals[parameters.index(unfiltered), sl] = strip[:, 22]
            minima = signals.min(axis=(1, 2))
            if not np.all(np.isfinite(minima) & (minima > 0)):
                raise InvalidTransmission({name:float(minima[i]) for name,i in tasks.items()
                                           if not np.isfinite(minima[i]) or minima[i] <= 0})
            if unfiltered in parameters:
                ids = np.load(dest / "withheld_views.npy")
                np.save(
                    dest / "withheld_log_transmission.npy", -np.log(signals[parameters.index(unfiltered), ids])
                )
            del signals
        (stage / "tasks.json").write_text(json.dumps(tasks))
        for mode in [3] if render else [0, 1, 2]:
            for angle_sampling in sorted({k.split("__")[0] for k in jobs}):
                worker(stage, "ramp", folder, str(mode), angle_sampling)
        for interpolator in sorted({k.split("__")[2] for k in jobs}):
            lib = Path(".build", "nabuxx" if interpolator == "linear" else interpolator).resolve()
            env = dict(os.environ, LD_LIBRARY_PATH=str(lib) + ":" + os.getenv("LD_LIBRARY_PATH", ""))
            worker(stage, "backprojector", folder, interpolator, env=env)


def correct(folder):
    # The uncorrected 66-row input is no longer needed after the HA recreation.
    for sl, block in rectify(folder, True):
        path = cache / f"{sl.start // 100}.npy"
        np.save(cache / "next.npy", block)
        (cache / "next.npy").replace(path)


if __name__ == "__main__":
    stage, job, folder, *args = sys.argv[1:]
    stage = Path(stage)
    if job == "ramp":
        mode, angle_sampling = args
        path = stage / "signals.npy"
        signals = np.load(path, mmap_mode="r") if path.exists() else None
        with tempfile.TemporaryDirectory(dir=stage, suffix=".etf") as etf:
            m, a = accumulate(folder, int(mode), angle_sampling, signals, Path(etf))
        np.save(stage / f"{angle_sampling}__{mode}", m)
        np.save(stage / f"{angle_sampling}__{mode}.angles.npy", a)
    elif job == "backprojector":
        backproject(folder, args[0], json.loads((stage / "tasks.json").read_text()), stage)
