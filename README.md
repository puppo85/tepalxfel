# BEAMTIME_PAL

Analysis helpers for PAL-XFEL FXS beamtime data, where each run is stored as

* **Lance** (`*.lance` directories): one row per shot with timing flags, I0 monitors, Jungfrau ROI moments and scan coordinates;
* **Zarr** (`*.zarr` group): Jungfrau frames `(step, pulse, 512, 1024)` float32 plus an index `(step, pulse, [timestamp, pulse_id])`.

## Contents

| File | |
|---|---|
| `Analysis/tepalxfel.py` | `load_shots` (Lance → pandas DataFrame, progress bar), `load_roi` (ROI box from the Zarr frames, optional per-shot sum), `match_frames` (join on timestamp + pulseId), `roi_config`, `lance_columns` |
| `Analysis/example.ipynb` | Unzips the example package into `Analysis/example_data/` and walks through the loaders |
| `FXS_Zarr_Lance_example.zip` | Small anonymized format example (3 Jungfrau frames + 3 shot rows) |

## Quick start

```bash
python -m venv ~/venv/palxfel
source ~/venv/palxfel/bin/activate
pip install -r requirements.txt
cd Analysis
jupyter lab example.ipynb
```

```python
import tepalxfel as tp
shots = tp.load_shots("/Volumes/DRIVE/run0012")                 # every .lance partition below the folder
roi, index = tp.load_roi("/Volumes/DRIVE/run0012/raw.zarr", (318, 68, 120, 120))
frames = tp.match_frames(index, shots)                           # join on (timestamp, pulseId)
```
