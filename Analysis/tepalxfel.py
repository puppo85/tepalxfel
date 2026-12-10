"""Helpers for the Te tr-RXD beamtime at PAL-XFEL FXS (December 2026).

Data layout of one run (see DATA_OVERVIEW.md):
  * Lance  (``*.lance`` directories, one or many minute partitions): one row per shot with
    timing flags, I0 monitors, Jungfrau ROI moments and the scan coordinates.
    Small enough to load completely  ->  ``load_shots``.
  * Zarr   (``*.zarr`` group): Jungfrau frames ``(step, pulse, 512, 1024)`` and an index
    ``(step, pulse, [timestamp, pulse_id])``. Far too large to load (~130 GB per run),
    so it is always read through a region of interest  ->  ``load_roi``.

Shots and frames are matched on (timestamp, pulseId), never on row order  ->  ``match_frames``.

Usage in a notebook placed next to this file::

    import tepalxfel as tp
    shots = tp.load_shots("/Volumes/DRIVE/run0012")
    roi, idx = tp.load_roi("/Volumes/DRIVE/run0012/raw.zarr", roi=(318, 68, 120, 120))
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

__all__ = ["load_shots", "lance_columns", "make_roi", "load_roi", "match_frames", "roi_config",
           "find_frame", "load_frame", "plot_frame",
           "find_lance", "find_zarr", "DETECTOR"]

DETECTOR = "det-eh1-jungfrau2"


# --------------------------------------------------------------------------- progress bar
try:                                    # tqdm if installed (pip install tqdm), else a plain text bar
    from tqdm.auto import tqdm as _tqdm
except ImportError:                     # pragma: no cover
    _tqdm = None


class _TextBar:
    """Minimal stand-in for tqdm: one line, updated in place."""

    def __init__(self, total=None, desc="", unit="it", disable=False):
        self.total, self.desc, self.unit, self.disable = total, desc, unit, disable
        self.n, self.t0, self._last, self._drawn = 0, time.time(), 0.0, -1

    def update(self, n=1):
        self.n += n
        now = time.time()
        if not self.disable and (now - self._last > 0.2 or (self.total and self.n >= self.total)):
            self._last = now
            self._draw(now)

    def _draw(self, now):
        self._drawn = self.n
        el = now - self.t0
        if self.total:
            f = min(self.n / self.total, 1.0)
            bar = "#" * int(30 * f) + "-" * (30 - int(30 * f))
            eta = el / f - el if f > 0 else 0
            txt = f"\r{self.desc} |{bar}| {self.n:,}/{self.total:,} {self.unit} [{el:.0f}s<{eta:.0f}s]"
        else:
            txt = f"\r{self.desc} {self.n:,} {self.unit} [{el:.0f}s]"
        sys.stdout.write(txt)
        sys.stdout.flush()

    def close(self):
        if not self.disable:
            if self._drawn != self.n:
                self._draw(time.time())
            sys.stdout.write("\n")
            sys.stdout.flush()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _bar(total=None, desc="", unit="it", disable=False):
    if _tqdm is not None:
        return _tqdm(total=total, desc=desc, unit=unit, disable=disable, unit_scale=True)
    return _TextBar(total=total, desc=desc, unit=unit, disable=disable)


# --------------------------------------------------------------------------- finding files
def _expand(path, suffix):
    """A store itself, a folder containing stores, a glob, or a list of any of these."""
    if isinstance(path, (list, tuple)):
        out = []
        for p in path:
            out += _expand(p, suffix)
        return out
    path = os.path.expanduser(str(path))
    if any(c in path for c in "*?["):
        hits = sorted(glob.glob(path))
    elif path.rstrip("/").endswith(suffix):
        hits = [path]
    elif os.path.isdir(path):
        hits = sorted(glob.glob(os.path.join(path, "**", f"*{suffix}"), recursive=True))
    else:
        hits = []
    hits = [h.rstrip("/") for h in hits if os.path.isdir(h)]
    if not hits:
        raise FileNotFoundError(f"no {suffix} store found at {path!r}")
    return hits


def find_lance(path):
    """Sorted list of ``.lance`` directories (minute partitions) under ``path``."""
    return _expand(path, ".lance")


def find_zarr(path):
    """Sorted list of ``.zarr`` groups under ``path``."""
    return _expand(path, ".zarr")


# --------------------------------------------------------------------------- Lance: shots
def _lance():
    import lance
    if not hasattr(lance, "dataset"):
        raise ImportError(f"'lance' at {lance.__file__} is not the Lance data library: "
                          "pip uninstall lance; pip install pylance pyarrow")
    return lance


def _short_name(col, detector=DETECTOR):
    """'det-eh1-jungfrau2:bi111:m00' -> 'bi111_m00', 'te:scan:motor:delay' -> 'delay', ..."""
    parts = col.split(":")
    if parts[0] == detector:                                  # Jungfrau ROI / background
        return "_".join(parts[1:])
    if len(parts) >= 3 and parts[1] == "scan":                # <exp>:scan:...
        if parts[2] == "motor" and len(parts) > 3:
            return "_".join(parts[3:])                        # delay, second angle, ...
        return "scan" if parts[2] == "scan" else "_".join(parts[2:])
    if parts[0].startswith("qbpm_") and parts[-1] == "integral_total":
        return "_".join(parts[0].split("_")[:2])              # qbpm_eh1, qbpm_oh1
    return col.replace(":", "_")


def lance_columns(path):
    """All column names (union over partitions) with their short names, as a DataFrame."""
    lance = _lance()
    cols = {}
    for p in find_lance(path):
        for f in lance.dataset(p).schema:
            cols.setdefault(f.name, str(f.type))
    return pd.DataFrame({"column": list(cols), "type": list(cols.values()),
                         "short": [_short_name(c) for c in cols]})


def load_shots(path, columns=None, runs=None, short_names=True, beam_only=False,
               batch_size=65536, progress=True):
    """Load the shot-wise Lance table(s) into one DataFrame (one row per shot).

    path        : a ``.lance`` directory, a folder containing them (searched recursively,
                  e.g. the run folder on the external drive), a glob, or a list.
    columns     : full or short column names to keep (default: all). ``timestamp`` and
                  ``pulseId`` are always kept because they are the join keys.
    runs        : run number or list of runs to keep (filter on ``<exp>:scan:run``).
    short_names : rename columns to short names (``bi111_m00``, ``delay``, ``step``, ``run``,
                  ``qbpm_eh1``...). The mapping short -> original is in ``df.attrs['columns']``.
    beam_only   : keep only shots with ``XFEL_HX_BEAM == True``.

    Partitions can have different columns: missing ones become NaN / None.
    """
    lance = _lance()
    paths = find_lance(path)
    datasets = [lance.dataset(p) for p in paths]
    all_cols = []
    for ds in datasets:
        all_cols += [n for n in ds.schema.names if n not in all_cols]

    if columns is not None:
        wanted = {columns} if isinstance(columns, str) else set(columns)
        keep = [c for c in all_cols
                if c in wanted or _short_name(c) in wanted or c in ("timestamp", "pulseId")]
        missing = wanted - set(keep) - {_short_name(c) for c in keep}
        if missing:
            raise KeyError(f"columns not found in any partition: {sorted(missing)}")
    else:
        keep = all_cols

    run_col = next((c for c in all_cols if c.endswith(":scan:run")), None)
    filt = []
    if runs is not None:
        if run_col is None:
            raise KeyError("no '<exp>:scan:run' column to select runs")
        runs = [runs] if np.isscalar(runs) else list(runs)
        filt.append(f"`{run_col}` IN ({', '.join(str(int(r)) for r in runs)})")
        if run_col not in keep:
            keep.append(run_col)
    if beam_only and "XFEL_HX_BEAM" in all_cols:
        filt.append("XFEL_HX_BEAM = true")
    filt = " AND ".join(filt) or None

    totals = [ds.count_rows(filter=filt) for ds in datasets]
    frames = []
    with _bar(total=sum(totals), desc=f"Lance ({len(paths)} part.)", unit="shot",
              disable=not progress) as bar:
        for ds, n in zip(datasets, totals):
            if n == 0:
                continue
            cols = [c for c in keep if c in ds.schema.names]
            batches = []
            for b in ds.to_batches(columns=cols, filter=filt, batch_size=batch_size):
                batches.append(b.to_pandas())
                bar.update(b.num_rows)
            if batches:
                frames.append(pd.concat(batches, ignore_index=True))

    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=keep)
    df = df.reindex(columns=keep)
    df = df.sort_values(["timestamp", "pulseId"], kind="stable").reset_index(drop=True)
    for c in df.columns:                       # ROI configs repeat on every shot
        if c.endswith(":config") or c.endswith(":status"):
            df[c] = df[c].astype("category")

    mapping = {c: c for c in df.columns}
    if short_names:
        short = {c: _short_name(c) for c in df.columns}
        dup = pd.Series(list(short.values())).duplicated(keep=False)
        if dup.any():                          # keep originals where short names collide
            for c, s in list(short.items()):
                if list(short.values()).count(s) > 1:
                    short[c] = c
        df = df.rename(columns=short)
        mapping = {s: c for c, s in short.items()}
    df.attrs["columns"] = mapping
    df.attrs["paths"] = paths
    return df


def roi_config(shots, roi):
    """The ROI rectangle(s) stored in the shots table: DataFrame of x, y, w, h and shot counts.

    More than one row means the ROI was moved during the selection."""
    col = next(c for c in (f"{roi}_config", f"{DETECTOR}:{roi}:config") if c in shots.columns)
    counts = shots[col].value_counts(dropna=True)
    rows = [dict(json.loads(k), n_shots=int(v)) for k, v in counts.items()]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- Zarr: ROI images
def _zarr():
    import zarr
    try:                                       # registers numcodecs.shuffle used by the endstation
        from zarr.codecs.numcodecs import Shuffle  # noqa: F401
    except ImportError:
        pass
    return zarr


DETECTOR_SHAPE = (512, 1024)            # Jungfrau (ny, nx)


def make_roi(xmin, xmax, ymin, ymax, name="roi", shape=DETECTOR_SHAPE):
    """Define a rectangular ROI from pixel limits, for ``load_roi``.

    Limits follow Python slicing: columns xmin ... xmax-1 and rows ymin ... ymax-1 are
    included, so the ROI is ``frame[ymin:ymax, xmin:xmax]`` and has (xmax-xmin) x (ymax-ymin)
    pixels. x is the detector column (0 ... 1023), y the row (0 ... 511), as in ``imshow``.

    Returns a dict in the same format as the ROI configs stored by the endstation
    (``{"id", "x", "y", "w", "h"}``) plus the limits, so it can be passed directly to
    ``load_roi`` and compared with ``roi_config``.
    """
    xmin, xmax, ymin, ymax = (int(round(v)) for v in (xmin, xmax, ymin, ymax))
    ny, nx = shape
    if not (0 <= xmin < xmax <= nx):
        raise ValueError(f"need 0 <= xmin < xmax <= {nx}, got xmin={xmin}, xmax={xmax}")
    if not (0 <= ymin < ymax <= ny):
        raise ValueError(f"need 0 <= ymin < ymax <= {ny}, got ymin={ymin}, ymax={ymax}")
    return {"id": name, "x": xmin, "y": ymin, "w": xmax - xmin, "h": ymax - ymin,
            "xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax}


def _roi_box(roi):
    """(x, y, w, h) from a tuple, a dict or a JSON config string."""
    if isinstance(roi, str):
        roi = json.loads(roi)
    if isinstance(roi, dict):
        return int(roi["x"]), int(roi["y"]), int(roi["w"]), int(roi["h"])
    x, y, w, h = roi
    return int(x), int(y), int(w), int(h)


def _as_index(sel, n):
    if sel is None:
        return np.arange(n)
    if isinstance(sel, slice):
        return np.arange(n)[sel]
    return np.atleast_1d(np.asarray(sel, dtype=int))


def load_roi(zarr_path, roi, steps=None, pulses=None, detector=DETECTOR, reduce=None,
             progress=True):
    """Read a rectangular region of the Jungfrau frames from a Zarr group.

    zarr_path : the ``.zarr`` group (or a folder containing exactly one).
    roi       : (x, y, w, h) in pixels, a dict, or a stored ROI config string, e.g.
                ``roi_config(shots, 'bi111').iloc[0]``. The box is y:y+h, x:x+w.
    steps     : zero-based Zarr step indices (= scan step - 1); default all.
    pulses    : pulse indices inside each step; default all.
    reduce    : None to return the pixels, or 'sum' / 'mean' to return one number per shot
                (NaN-aware) instead, which keeps memory small for long scans.

    Returns (data, index):
      data  : float32 array (n_steps, n_pulses, h, w), or (n_steps, n_pulses) with ``reduce``.
      index : DataFrame, one row per (step, pulse): zarr_step, zarr_pulse, timestamp,
              pulseId, valid (False for missing shots, index -1 / NaN frame).
    """
    zarr = _zarr()
    zp = find_zarr(zarr_path)
    if len(zp) != 1:
        raise ValueError(f"expected one Zarr group, found {len(zp)}: {zp}")
    g = zarr.open_group(zp[0], mode="r")
    images, index = g[detector], g["index"]
    n_steps, n_pulses, ny, nx = images.shape

    x, y, w, h = _roi_box(roi)
    if not (0 <= x < x + w <= nx and 0 <= y < y + h <= ny):
        raise ValueError(f"ROI {(x, y, w, h)} outside the {ny} x {nx} detector")
    si, pi = _as_index(steps, n_steps), _as_index(pulses, n_pulses)
    psel = slice(pi[0], pi[-1] + 1) if np.all(np.diff(pi) == 1) else pi

    shape = (len(si), len(pi)) if reduce else (len(si), len(pi), h, w)
    data = np.full(shape, np.nan, dtype=np.float32 if not reduce else np.float64)
    idx = np.full((len(si), len(pi), 2), -1, dtype=np.int64)
    with _bar(total=len(si), desc=f"Zarr ROI {w}x{h}", unit="step", disable=not progress) as bar:
        for k, s in enumerate(si):
            block = images[int(s), psel, y:y + h, x:x + w]          # (pulse, h, w), one step
            if reduce == "sum":
                data[k] = np.nansum(block, axis=(1, 2))
                data[k][np.isnan(block).all(axis=(1, 2))] = np.nan
            elif reduce == "mean":
                with np.errstate(all="ignore"):
                    data[k] = np.nanmean(block, axis=(1, 2))
            elif reduce is None:
                data[k] = block
            else:
                raise ValueError("reduce must be None, 'sum' or 'mean'")
            idx[k] = index[int(s), psel, :]
            bar.update(1)

    S, P = np.meshgrid(si, pi, indexing="ij")
    ix = pd.DataFrame({"zarr_step": S.ravel(), "zarr_pulse": P.ravel(),
                       "timestamp": idx[..., 0].ravel(), "pulseId": idx[..., 1].ravel()})
    ix["valid"] = (ix["timestamp"] >= 0) & (ix["pulseId"] >= 0)
    ix.attrs.update(roi=(x, y, w, h), zarr=zp[0], detector=detector)
    return data, ix


def match_frames(index, shots, how="left"):
    """Join the Zarr index (from ``load_roi``) with the shots table on (timestamp, pulseId).

    Returns ``index`` with the shot columns added. ``how='left'`` keeps every frame; rows
    with no matching shot get NaN. Raises if a key occurs more than once in ``shots``."""
    keys = ["timestamp", "pulseId"]
    if shots.duplicated(keys).any():
        raise ValueError("duplicate (timestamp, pulseId) in shots: select a single run first")
    return index.merge(shots, on=keys, how=how, validate="many_to_one")


# --------------------------------------------------------------------------- single frames
def _open_images(zarr_path, detector=DETECTOR):
    zarr = _zarr()
    zp = find_zarr(zarr_path)
    if len(zp) != 1:
        raise ValueError(f"expected one Zarr group, found {len(zp)}: {zp}")
    g = zarr.open_group(zp[0], mode="r")
    return g[detector], g["index"], zp[0]


def find_frame(zarr_path, pulse_id=None, timestamp=None, step=None, pulse=None,
               detector=DETECTOR):
    """Locate one frame in the Zarr group. Give either

    * ``pulse_id`` (the Lance ``pulseId``), optionally with ``timestamp`` if the pulse ID
      repeats in the run, or ``timestamp`` alone, or
    * ``step`` and ``pulse`` (zero-based Zarr indices; ``pulse`` defaults to 0).

    Returns a dict: zarr_step, zarr_pulse, timestamp, pulseId.
    """
    _, index, _ = _open_images(zarr_path, detector)
    if pulse_id is None and timestamp is None:
        if step is None:
            raise ValueError("give pulse_id and/or timestamp, or step (and pulse)")
        pulse = 0 if pulse is None else int(pulse)
        ts, pid = (int(v) for v in index[int(step), pulse, :])
        return dict(zarr_step=int(step), zarr_pulse=pulse, timestamp=ts, pulseId=pid)

    idx = index[:]                                   # (step, pulse, 2), small: ~1 MB per run
    hit = np.ones(idx.shape[:2], bool)
    if pulse_id is not None:
        hit &= idx[..., 1] == int(pulse_id)
    if timestamp is not None:
        hit &= idx[..., 0] == int(timestamp)
    s, p = np.nonzero(hit)
    if len(s) == 0:
        raise KeyError(f"no frame with pulseId={pulse_id}, timestamp={timestamp}")
    if len(s) > 1:
        found = [(int(a), int(b), int(idx[a, b, 0])) for a, b in zip(s, p)]
        raise KeyError(f"{len(s)} frames match; add the timestamp. (step, pulse, timestamp): {found[:10]}")
    s, p = int(s[0]), int(p[0])
    return dict(zarr_step=s, zarr_pulse=p, timestamp=int(idx[s, p, 0]), pulseId=int(idx[s, p, 1]))


def load_frame(zarr_path, pulse_id=None, timestamp=None, step=None, pulse=None,
               detector=DETECTOR):
    """Full 512 x 1024 frame of one shot (see ``find_frame`` for how to select it).

    Returns (frame, info): float32 array (y, x) and the dict from ``find_frame``."""
    info = find_frame(zarr_path, pulse_id, timestamp, step, pulse, detector)
    images, _, _ = _open_images(zarr_path, detector)
    frame = np.asarray(images[info["zarr_step"], info["zarr_pulse"]])
    return frame, info


def plot_frame(zarr_path, pulse_id=None, timestamp=None, step=None, pulse=None, roi=None,
               ax=None, vmin=None, vmax=None, percentiles=(1, 99.5), log=False, cmap="viridis",
               detector=DETECTOR, colorbar=True):
    """Plot the full frame of one shot, with ROI box(es) drawn on top.

    Select the shot as in ``find_frame`` (``pulse_id`` = Lance pulseId, or ``step``/``pulse``).
    roi : one ROI or a list of ROIs, each from ``make_roi``, a stored ROI config (dict or
          JSON string, e.g. ``roi_config(shots, 'bi111').iloc[0]``) or (x, y, w, h).
    Colour limits default to the 1 / 99.5 percentiles; ``log=True`` for a log colour scale.

    Returns (ax, frame, info).
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Rectangle

    frame, info = load_frame(zarr_path, pulse_id, timestamp, step, pulse, detector)
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 5.5))
    pix = frame[np.isfinite(frame) & (frame > 0)] if log else frame[np.isfinite(frame)]
    lo, hi = np.percentile(pix, percentiles) if pix.size else (1e-3, 1)
    vmin = lo if vmin is None else vmin
    vmax = hi if vmax is None else vmax
    if log:
        norm = LogNorm(vmin=max(vmin, 1e-3), vmax=max(vmax, 2e-3))
        im = ax.imshow(np.where(frame > 0, frame, np.nan), norm=norm, cmap=cmap)
    else:
        im = ax.imshow(frame, vmin=vmin, vmax=vmax, cmap=cmap)

    if roi is not None:
        rois = roi if isinstance(roi, list) else [roi]
        colors = ["r", "w", "c", "m", "orange", "lime"]
        for k, r in enumerate(rois):
            if hasattr(r, "to_dict"):
                r = r.to_dict()
            elif isinstance(r, str):
                r = json.loads(r)
            x, y, w, h = _roi_box(r)
            c = colors[k % len(colors)]
            ax.add_patch(Rectangle((x - .5, y - .5), w, h, fill=False, ec=c, lw=1.5))
            name = r.get("id") if isinstance(r, dict) else None
            if name:
                ax.text(x, y - 6, str(name), color=c, fontsize=9)

    ax.set(xlabel="x (pixel)", ylabel="y (pixel)",
           title=f"pulseId {info['pulseId']}, timestamp {info['timestamp']} "
                 f"(zarr step {info['zarr_step']}, pulse {info['zarr_pulse']})")
    if colorbar:
        ax.figure.colorbar(im, ax=ax, shrink=0.8)
    return ax, frame, info


#michele note to test git
