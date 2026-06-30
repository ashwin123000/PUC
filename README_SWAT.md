# SWaT Setup

This repo now supports the SWaT dataset end to end.

## Environment setup

```bash
bash setup_env.sh
```

If you want to pin a specific interpreter:

```bash
PYTHON_BIN=python3.10 bash setup_env.sh
```

## Preprocess

```bash
python preprocess.py --dataset swat
```

What this does:
- reads `SWaT_Dataset_Normal_v1_wo_header.xlsx` and `SWaT_Dataset_Attack_v0_wo_header.xlsx`
- maps the SWaT schema to the expected 53-column layout
- writes raw cleaned CSVs to `data/SWaT/`
- writes processed arrays to `processed/SWaT/`

## Train

```bash
python main.py --dataset swat --mode train --device auto
```

This trains the selected model, saves the checkpoint under `checkpoints/<model>_SWaT/`, and exits without running evaluation.

## Test / evaluation

```bash
python main.py --dataset swat --mode test --device auto
```

This loads the checkpoint if it exists, runs inference on the SWaT test split, and writes:
- `results/score.npy`
- `results/labels.npy`
- plots under `results/SWaT/` and `plots/`

## Metrics

For the saved test scores:

```bash
python extract_metrics.py
```

This reads `results/score.npy` and `results/labels.npy` and saves CSV metrics to `results/metrics_accuracy_precision.csv`.

As an alternative, you can recompute metrics directly from processed data:

```bash
python generate_metrics.py --dataset swat --model PUC
```

## Output layout

- `processed/SWaT/train.npy`: normalized SWaT normal-train matrix
- `processed/SWaT/test.npy`: normalized SWaT attack-test matrix
- `processed/SWaT/labels.npy`: binary per-timestamp attack labels
- `results/score.npy`: per-timestep anomaly score matrix from `main.py --mode test`
- `results/labels.npy`: labels copied from the test split for metric extraction

## Schema assumption

The SWaT workbooks in this repo already contain the 53-column schema in row 1:
- `Timestamp`
- 51 process/sensor/actuator tags
- `Normal/Attack`

The loader treats that first row as the header if it is present. If you ever swap in a true headerless workbook, it falls back to the official 53-column schema.
