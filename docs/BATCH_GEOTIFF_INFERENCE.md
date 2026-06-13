# Batch GeoTIFF Inference for 180k Pan-Qinghai-Tibet Settlement Tiles

This workflow applies the final HERD-HCPR checkpoint to all GeoTIFFs under:

```text
PLEASE_SET_LOCAL_PATH
```

and writes same-name detection files under:

```text
PLEASE_SET_LOCAL_PATH
```

## Output Per Image

For each source image:

```text
source.tif
```

the script writes:

```text
source.json
source.geojson
```

The JSON file is written even when no target is detected:

```json
{
  "num_detections": 0,
  "detections": []
}
```

This makes the run safely resumable.

Each detection preserves:

- class id and class name;
- final score after HERD role-score fusion;
- adapted score before role-score fusion;
- baseline score if present in the model output;
- logit delta if present;
- role probabilities;
- pixel bbox and center;
- inferred/map bbox polygon;
- WGS84 bbox polygon when available.

## Default Threshold

The default command uses:

```text
score >= 0.70
target classes only: NSV, NCV
```

This avoids forcing boxes onto empty mountain or remote-area tiles. For a stricter first production run, use `--score-threshold 0.80`.

## Smoke Test

Run one image first:

```powershell
cd PLEASE_SET_LOCAL_PATH

PLEASE_SET_LOCAL_PATH
  --limit 1 `
  --batch-size 1 `
  --score-threshold 0.70
```

## Production Run

```powershell
cd PLEASE_SET_LOCAL_PATH

PLEASE_SET_LOCAL_PATH
  --batch-size 8 `
  --score-threshold 0.70 `
  --progress-every 100
```

If CUDA memory is tight, reduce `--batch-size` to `4` or `2`.

## Resume

The script skips images whose same-name JSON already exists. To resume after interruption, run the same command again.

To force regeneration:

```powershell
--overwrite
```

## Georeference Handling

If `rasterio` is installed, the script reads the GeoTIFF transform and CRS directly.

If `rasterio` is not installed, it falls back to PIL for pixels and tries to infer Web-Mercator georeference from names such as:

```text
z17_0000001_x101104_y50158_1536x1536.tif
```

In that fallback, the output uses:

```text
CRS: EPSG:3857
```

and also writes WGS84 polygons for convenient downstream merging.

For maximum geospatial fidelity, install rasterio:

```powershell
pip install rasterio
```
