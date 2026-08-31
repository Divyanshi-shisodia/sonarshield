# sample_data/

## What's here

- `sonar/shipwreck/shipwreck_demo.png`, `sonar/fishing_gear/fishing_gear_demo.png`,
  `sonar/pipeline/pipeline_demo.png` — single-target demo images for the
  **Analyze Sonar** page.
- `sonar/scan_01.png`, `scan_02.png`, `scan_03.png` — a 3-scan demo series
  of the same small survey area (same fishing-gear target seen in all
  three, a shipwreck seen in two of three) for the **Multi-Scan Analysis**
  / fusion demo.
- `metadata.csv` — GPS metadata (`scan_id, latitude, longitude, timestamp`)
  matching `scan_01/02/03`, for the geotagging + map demo.

**These images are SYNTHETIC.** They are procedurally generated
(speckle noise + along-track banding + a few embedded bright/dark
shapes) by `tools/generate_demo_data.py` — they are not real sonar
recordings, and the app never claims otherwise. They exist purely so
`LOAD DEMO SONAR` / `LOAD DEMO SCANS` have something real to run the
full pipeline on, out of the box, with no external downloads. Regenerate
them any time with:

```
python tools/generate_demo_data.py
```

## Using real datasets

This environment does not auto-download anything. To use real side-scan
sonar data, download it yourself and drop it into the matching folder:

| Dataset | Target class | Folder |
|---|---|---|
| AI4Shipwrecks (or your own shipwreck SSS captures) | Shipwreck | `sample_data/sonar/shipwreck/` |
| Ghost Gear / fishing-gear SSS imagery | Fishing Gear | `sample_data/sonar/fishing_gear/` |
| SubPipe (or your own pipeline/cable SSS captures) | Pipeline/Cable | `sample_data/sonar/pipeline/` |

Supported formats: PNG, JPG, JPEG, TIFF.

If you have GPS metadata for your own scans, add rows to `metadata.csv`
(or upload your own CSV in the app's Multi-Scan Analysis page) with
columns `scan_id, latitude, longitude, timestamp` — `scan_id` must match
the image filename (without extension).
