# nanorecon

nanorecon is a minimal pipeline for reconstructing CT slices and optimizing their filters in selected regions. Allow **about 110 GiB of free disk space** for one run, including 80.3 GiB of data (could actually use even less, but we download a bit more than needed for immediate compatibility), 25 GiB of working space and 1 GiB for videos.

We reconstruct two slices from 13,000 HA projections of [PHerc0306B at ESRF BM18](https://vesuvius-challenge-open-data.s3.amazonaws.com/index.html#PHerc0306B/projections/20250510062844/). We correct the rotation center, detector distortion and axial scale, then adjust each exposure’s angle and height for detector row readout timing.

JAX differentiates through native GPU reconstruction of selected regions. Bounded L-BFGS-B tunes Paganin phase retrieval, unsharp masking and Tikhonov deconvolution across several configurations of filters, angle sampling, backprojection and interpolation.

Optimization is on selected regions (ROIs) and not on full slices for faster optimizer steps.

## Objective

We optimize for repeatable layer separation without ground truth. L-BFGS-B minimizes the negative [score](objective.py) below. **Changing the objective can change both the fitted parameters and which reconstruction wins.**

```python
loss = -(0.4 * ray + 0.4 * span + 0.1 * line + 0.1 * frc)
```

| Term | What it rewards |
|---|---|
| `ray` | Agreement between predicted and withheld detector measurements |
| `span` | Continuous recovery of four neighboring ridges and three valleys across split reconstructions |
| `line` | Fourier correlation of line profiles perpendicular to the layers |
| `frc` | Directional Fourier ring correlation within ±15° of local layer normals |

[Sequence recovery](sequences.py) uses nine sections spaced 2 px apart. The span is the longest uninterrupted matching length divided by 16 px, minus the mean fraction at offsets of ±23 px.

## Why fitting uses a surrogate

Each optimizer step reconstructs nine 256 × 256 pixel [regions of interest (ROIs)](config/compressed_regions.csv) on row 74. Native GPU backprojection produces these crops for the sequence and Fourier terms. Training uses soft sequence matches and an energy floor for both Fourier terms, with no additive penalties.

A detector ray crosses the whole slice. To avoid reconstructing all 4,635 × 4,635 pixels at every step, fitting and checkpoint selection use a [spectral surrogate](measurements.py) for the **40% ray term**. It estimates ray correlation by reweighting the projected spectrum of a fixed reference slice with each candidate filter’s frequency response.

For final validation ranking and testing, we reconstruct full slices, [project them directly](native/forward.cpp) at the withheld angles and use hard sequence matches. The surrogate can change which filter parameters the optimizer finds. Validation also requires at least half the reference high-frequency RMS.

## Training, validation and test regions

| Split | Slice | ROIs | Purpose |
|---|---|---:|---|
| Training | Row 74 | 6 | Fit the filter parameters. |
| Validation | Row 74 | 3 | Choose the best optimization step and starting point, then rank eligible configurations. |
| Test | Row 124 | 23 | Evaluate the selected methods with the parameters and ranking fixed. |

The test slice comes from the same scan. It reuses the nine crop locations from row 74 at a different height and adds 14 more.

## Run

From the repository root, verify or download the data and build [Night Rail](https://gitlab.esrf.fr/night_rail/applications/tools/nabuxx/-/tree/4aa7fd4db4f5b7fc62c7ed3a5440e5a7810f4fc5) once.

```sh
uv run --locked download.py
uv run --locked build.py
```

| Goal | Reconstruct and evaluate | Render four 4K videos | Output |
|---|---|---|---|
| Optimize from 204 starts | `uv run --locked run.py --refit` | `uv run --locked video.py --refit` | `work/sequences/` |
| Replay [saved settings](config/filters.csv) | `uv run --locked run.py` | `uv run --locked video.py` | `work/sequence_replay/` |

Edit `score` in [objective.py](objective.py) and rerun with `--refit` to change the objective. For one video, use `--only` with `locked`, `original`, `slow` or `synchronized`.

Use Linux with uv, Git, an NVIDIA GPU, CUDA 13 with nvcc, CMake ≥3.24, Ninja, pkg-config, g++ with OpenMP, and HDF5 and FFTW development libraries. Videos require FFmpeg with libx264.

## Reference result

Validation favored **Keys cubic FBP at individual exposure angles** with all three filters. On held-out row 124 it scored **0.64832** and recovered **46 of 103 sequences** over at least seven consecutive sections. Fibers and fringes can also repeat.

[Ranking](results/ranking.csv) · [All 84 fits](results/filter_matrix.svg) · [Frequency response](results/gain.svg)

## Perspectives
Per ROI and per slice reconstruction filter optimization could benefit everything coming downstream in any Vesuvius Challenge pipeline, from segmentation of recto, fibers and also ink. E.g., once the community will have produced enough 3D labels of ink, an end-to-end reconstruction to ink detection (in slices) optimization could select the best combinations of filters parameters (Paganin, Unsharp mask, Tikhonov etc.) to detect the ink.
