#!/usr/bin/env python3
"""Build the native ETF, accumulation and backprojection components."""

import argparse
import fcntl
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy as np
import pybind11

ROOT = Path(__file__).resolve().parent
BUILD_DIR = ROOT / ".build"
UPSTREAM = "https://gitlab.esrf.fr/night_rail/applications/tools/nabuxx.git"
NABUXX_COMMIT = "4aa7fd4db4f5b7fc62c7ed3a5440e5a7810f4fc5"


def checkout_nabuxx():
    checkout = BUILD_DIR / "upstream"
    git_env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    if not (checkout / ".git").is_dir():
        subprocess.run(
            ["git", "clone", "--filter=blob:none", "--no-checkout", UPSTREAM, checkout],
            check=True,
            env=git_env,
        )
    git = ["git", "-C", checkout]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if head != NABUXX_COMMIT:
        subprocess.run([*git, "checkout", "--detach", NABUXX_COMMIT], check=True, env=git_env)
    subprocess.run(
        [*git, "submodule", "update", "--init", "--recursive", "--depth", "1", "--jobs", "4"],
        check=True,
        env=git_env,
    )
    return checkout / "nabuxx"


def ubuntu_dependencies():
    if subprocess.run(["pkg-config", "--exists", "hdf5", "fftw3", "fftw3f"]).returncode == 0:
        return ""
    distro = platform.freedesktop_os_release()
    if distro.get("ID") != "ubuntu" or distro.get("VERSION_ID") != "24.04":
        return ""
    if platform.machine() != "x86_64":
        return ""

    prefix = BUILD_DIR / "apt-noble"
    if prefix.is_dir():
        return prefix

    # Download authenticated Ubuntu packages into .build without installing them.
    hdf5 = "1.10.10+repack-3.1ubuntu4"
    fftw = "3.3.10-1ubuntu3"
    with tempfile.TemporaryDirectory(dir=BUILD_DIR) as temporary:
        folder = Path(temporary)
        subprocess.run(
            ["apt-get", "download", f"libhdf5-dev={hdf5}", f"libhdf5-103-1t64={hdf5}",
             f"libfftw3-dev={fftw}", f"libfftw3-double3={fftw}", f"libfftw3-single3={fftw}"],
            cwd=folder,
            check=True,
        )
        extracted = folder / "root"
        for package in sorted(folder.glob("*.deb")):
            subprocess.run(["dpkg-deb", "--extract", package, extracted], check=True)
        extracted.rename(prefix)
    return prefix


def write_source(path, content):
    if not path.exists() or path.read_text() != content:
        path.write_text(content)


def replace_region(source, start, end, replacement):
    first = source.index(start)
    last = source.index(end, first)
    return source[:first] + replacement + "\n\n" + source[last:]


def prepare_roi_fbp(linear, cubic, variant):
    """Reuse the pinned FBP samplers and its float32 quadrant coordinates."""
    def sampler(source):
        start = source.index("static inline __device__ float linear_interpolation(")
        end = source.index("__global__ void fbp_backproj_kernel", start)
        return source[start:end].strip()

    def statement(prefix):
        line = next(line.lstrip() for line in linear.splitlines() if line.lstrip().startswith(prefix))
        return line.split("//", 1)[0].rstrip()

    write_source(variant / "roi_fbp_source.cuh", f"""// Generated from the pinned Nabuxx FBP sources.
#include "interpolation.cuh"

{sampler(linear)}

{sampler(cubic).replace("linear_interpolation(", "cubic_interpolation(")}

static inline __device__ float roi_relative_coordinate(int x, float offset_x, float axis_position, int Gx) {{
    const bool second_half = x >= Gx;
    if (second_half)
        x -= Gx;
    {statement("float xr  =")}
    {statement("float xrp =")}
    return second_half ? xrp : xr;
}}

static inline __device__ float roi_detector_coordinate(
    float costheta, float msintheta, float xr, float yr, float axis_position
) {{
    const float axcorr = 0.f;
    {statement("float c1 =")}
    {statement("float s1 =")}
    {statement("float h1 =")}
    return h1;
}}
""")


def prepare_roi_ghbp(ghbp, variant):
    """Compile the pinned host hierarchy, stopping before full-grid device allocation."""
    source = (ghbp / 'ghbp_cuda.cu').read_text()
    header = (ghbp / 'ghbp_cuda.hpp').read_text().replace('namespace ghbp', 'namespace roi_native')
    header = header.replace('private:', 'public:', 1)
    geometry = source[source.index('void GHBP::mat3x3_mul'):source.index('// Upload transforms for each level')]
    geometry = replace_region(geometry,'    const size_t nbytes_setups =','    // (2) First level', '')
    helpers = source[source.index('__device__ float  dot3'):source.index('inline __device__ int is_in_circle')]
    sample = source[source.index('__device__ float bilinear('):source.index('// grids are indexed')]
    write_source(variant / 'roi_ghbp_source.cuh',
                 header + '\nnamespace roi_native {\n' + geometry + '\n}\n}\n' + helpers + sample)


def prepare_interpolation(ghbp):
    variant = BUILD_DIR / "interpolation"
    variant.mkdir(exist_ok=True)
    linear_fbp = (ghbp / "fbp_cuda.cu").read_text()
    fbp = replace_region(
        linear_fbp,
        "static inline __device__ float linear_interpolation(",
        "__global__ void fbp_backproj_kernel",
        """#include "interpolation.cuh"

static inline __device__ float linear_interpolation(const float* arr, int Nx, float x, int y) {
    return interpolate_detector_row(arr + y*Nx, Nx, x);
}""",
    )
    helical = replace_region(
        (ghbp / "ghbp_cuda.cu").read_text(),
        "__device__ float bilinear(",
        "// grids are indexed",
        """#include "interpolation.cuh"

__device__ float bilinear(float* data, int width, int height, float x, float y) {
    return interpolate_grid(data, width, height, x, y);
}""",
    )
    helical = replace_region(
        helical,
        "                const int ih0 = (int) floorf(h);",
        "\n            }\n        }\n        const size_t pos",
        "                val += interpolate_detector_row(sinogram + (size_t)setup_i*sino_width, sino_width, h);",
    )
    write_source(variant / "fbp_cuda.cu", fbp)
    prepare_roi_fbp(linear_fbp, fbp, variant)
    prepare_roi_ghbp(ghbp, variant)
    write_source(variant / "ghbp_cuda.cu", helical)

    x = np.arange(1025)[:, None] / 1024 - np.arange(-2, 4)
    weights = np.sinc(x) * np.sinc(x / 3)
    weights /= weights.sum(axis=1, keepdims=True)
    table = ",\n".join("{" + ",".join(f"{weight:.10e}f" for weight in row) + "}" for row in weights)
    write_source(variant / "lanczos_table.cuh", f"static __device__ const float tab3[1025][6] = {{\n{table}\n}};\n")
    return variant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda-architectures", default=os.environ.get("CUDAARCHS", "native"),
                        help="CMake CUDA architecture list (default: native)")
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1),
                        help="Number of parallel build jobs")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")

    BUILD_DIR.mkdir(exist_ok=True)
    with (BUILD_DIR / "build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        source = checkout_nabuxx()
        apt_root = ubuntu_dependencies()
        variant = prepare_interpolation(source / "ghbp")
        cmake_build = BUILD_DIR / "cmake"
        subprocess.run(
            [
                "cmake", "-S", ROOT / "native", "-B", cmake_build, "-G", "Ninja",
                "-DCMAKE_BUILD_TYPE=Release",
                f"-DCMAKE_CUDA_ARCHITECTURES={args.cuda_architectures}",
                f"-DPython_EXECUTABLE={sys.executable}",
                f"-Dpybind11_DIR={pybind11.get_cmake_dir()}",
                f"-DNABUXX_SRC={source}", f"-DVARIANT_SRC={variant}",
                f"-DOUTPUT_DIR={BUILD_DIR}", f"-DAPT_ROOT={apt_root}",
            ],
            check=True,
        )
        subprocess.run(["cmake", "--build", cmake_build, "--parallel", str(args.jobs)], check=True)
        write_source(BUILD_DIR / "nabuxx" / "__init__.py", '"""Native modules built for nanorecon."""\n')


if __name__ == "__main__":
    main()
