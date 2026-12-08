# EXSU500-Pancreatic-Segmentation

## Project Overview

This project investigates the use of artificial intelligence to accurately identify and delineate pancreatic tumours on CT imaging. Automated tumour segmentation could provide a foundation for computer-assisted visualization of tumor anatomy during preoperative planning and future image-guided surgical systems. 

The project will involve training and comparing multiple machine learning models to determine how accurately they can perform the segmentation task.

The project is being completed as part of **EXSU 500: Fundamentals of Artificial Intelligence in Medicine** at McGill University.

The intended use of the model is **research**. It is not intended for clinical decision-making.

---

## Task Definition

**Task type:** Multi-class image segmentation

**Specific task:** Voxel-wise segmentation of background, pancreas, and pancreatic tumour

### Task Description

The models take **CT** medical images as input and predict background (label 0), pancreas (label 1), and pancreatic tumour (label 2) at the voxel level. The classical models and 3D U-Net also support a tumour-versus-rest binary target.

---

## Dataset

Dataset from Task07 of the Medical Segmentation Decathlon - 421 3D volumes of portal venous phase CT scans of patients with pancreatic tumours. 

All scans are sourced from the Memorial Sloan Kettering Cancer Center (New York City, NY, USA). 

### Source

**Dataset provider:** Medical Segmentation Decathlon

**URL:** http://medicaldecathlon.com/

**Citation:** https://arxiv.org/abs/1902.09063 

---

## Python environment

The project dependencies are pinned in `requirements.txt` and were exported from Python 3.11.7. To recreate the environment from the repository root:

```bash
python3.11 -m venv .pancsegenv
source .pancsegenv/bin/activate
python -m pip install -r requirements.txt
```

The virtual environment itself is excluded by `.gitignore`; share the requirements file rather than committing the machine-specific environment directory.

---

## Logistic regression baseline

The logistic-regression model follows the model-selection workflow in [`nov_22_latest_logistic_regression_code.ipynb`](./nov_22_latest_logistic_regression_code.ipynb), using the shared patient-level `train`/`val`/`test` split and preprocessed arrays. Each voxel is represented by the normalized CT intensity values in its edge-padded 3 x 3 x 3 neighbourhood (27 features). Training samples up to 250 voxels per class per training patient, then caps each class at 10,000 samples. The model uses L2 regularization, `C=1.0`, the `lbfgs` solver, balanced class weights, and seed 42. The normalized input values are used directly; no additional feature scaler, atlas, or contextual features are applied.

Run training, validation-based candidate selection, and validation prediction from the repository root:

```bash
python models/logistic_regression.py train
python models/logistic_regression.py tune
python models/logistic_regression.py predict --split val
```

`train` saves the baseline artifact to `data/models/logistic_regression.joblib`. `tune` compares seven prespecified classifiers on the validation patients and replaces the artifact with the converged candidate having the highest mean per-patient tumour Dice. In a tie, the first candidate in the table wins. A candidate that reaches its iteration limit is excluded. The candidate metrics are saved to `data/results/logistic_regression/validation_candidates.csv` and `validation_by_case.csv`; the selected settings are also recorded in `settings.json` and the model artifact. Artifacts created by the earlier 33-feature implementation are incompatible; retrain the model before prediction or tuning.

| Candidate | Difference from the baseline |
|---|---|
| GitHub default | L2, `C=1.0`, balanced class weights, equal sample caps. |
| Stronger regularization | L2 with `C=0.1`. |
| Weaker regularization | L2 with `C=10.0`. |
| L1 regularization | L1 with `C=1.0`; uses SAGA. |
| More background weight | L2 with class weights 4:1:1 (background:pancreas:tumour). |
| More background samples | Unweighted L2 with sample caps 10,000:2,500:2,500 (background:pancreas:tumour). |
| Combined | L2 with `C=0.1`, 10,000:2,500:2,500 sample caps, and 4:1:1 class weights. |

Validation comparison evaluates all candidates using batches of at most 100,000 voxels and reuses each batch's extracted features. It reports per-case pancreas and tumour Dice; the selection criterion is the mean validation tumour Dice.

Predictions are written as compressed `.npz` files to `data/predictions/logistic_regression/`. The command reports mean per-case Dice, excluding a class/case pair when both reference and prediction are empty, and writes per-case metrics and a summary JSON beside the predictions. After model selection is complete, evaluate the held-out test patients once:

```bash
python models/logistic_regression.py predict --split test
```

The default model predicts background (0), pancreas (1), and tumour (2). The optional binary mode trains tumour versus everything else and writes predictions using the original label values (0 for non-tumour and 2 for tumour). For example:

```bash
python models/logistic_regression.py train --target tumour
python models/logistic_regression.py predict --split val
```

`tune` is defined for the multiclass task. Its fixed comparison uses seed 42, up to 250 samples per class per case, and the 10,000-per-class overall cap for the equal-cap candidates. The 4:1:1-cap candidates use 10,000 background samples and 2,500 samples for each foreground class. Balanced weighting uses inverse sampled class frequencies; uniform weighting applies no class weights; 4:1:1 gives background four times the weight of each foreground class.

### Logistic-regression command-line parameters

| Option | Command | Default | Purpose |
|---|---|---:|---|
| `--target` | `train` | `multiclass` | Predict all three labels or tumour versus everything else. |
| `--c` | `train` | `1.0` | Inverse regularization strength for the baseline; smaller values mean stronger regularization. |
| `--max-iter` | `train` | `500` | Maximum iterations for the baseline fit. |
| `--samples-per-class` | `train` | `10000` | Maximum training samples retained per class overall. |
| `--samples-per-class-per-case` | `train` | `250` | Maximum samples per class drawn from each training case. |
| `--seed` | `train` | `42` | Seed for reproducible voxel sampling and estimator initialization. |
| `--batch-size` | `tune`, `predict` | `100000` | Number of voxels processed per inference batch. |
| `--split` | `predict` | required | Labelled split to predict: `train`, `val`, or `test`. |
| `--data` | all | `data/processed` | Directory containing processed `.npz` cases. |
| `--splits` | all | `data/processed/splits.json` | Shared patient-level split definition. |
| `--model` | all | `data/models/logistic_regression.joblib` | Model artifact to load or save. |
| `--results` | `tune` | `data/results/logistic_regression` | Directory for candidate metrics and selected settings. |
| `--out` | `predict` | `data/predictions/logistic_regression` | Directory for predictions and per-case metrics. |

The shared preprocessing, labels, and split (`data/processed/splits.json`) must remain unchanged for model comparisons. Select configurations using validation patients and reserve test patients for the final evaluation. These settings are reproducible research baselines, not clinically validated recommendations.

## Random forest

The random forest uses the same preprocessed volumes and shared patient-level split as logistic regression, but is trained as a two-stage model as described by Farag et al. (2014). Stage 1 classifies background versus pancreas (pancreas and tumour combined). Stage 2 classifies tumour versus non-tumour inside a dilation of the pancreas region. Stage 2 uses ground-truth pancreas masks while training and predicted Stage 1 masks during validation and test prediction, so validation and test results include Stage 1 errors. This protocol was developed from Farag et al. to better represent the features of the dataset using a hierarchichal approach.

Stage 1 classifies background versus pancreas, where pancreas includes
both the pancreas and tumour labels.

Stage 2 classifies tumour versus non-tumour only inside a dilated
pancreas region. It is trained with dilated ground-truth pancreas masks
and uses dilated Stage 1 predictions during validation and testing.

Install scikit-learn and joblib in the same environment as the preprocessing dependencies, then run:

```bash
python models/random_forest.py train
python models/random_forest.py tune
python models/random_forest.py predict --split val
```

Training saves both forests and their configuration in `data/models/random_forest.joblib`; predictions and mean per-case Dice are written for labelled validation or test cases, using the same Dice convention as logistic regression. Stage 2 is evaluated only in a dilation of the predicted Stage 1 mask, and the final output retains labels 0 (background), 1 (pancreas), and 2 (tumour). Use validation predictions to select settings, then evaluate the test split once after choices are fixed:

```bash
python models/random_forest.py predict --split test
```

Instead of raw 3x3x3 intensity patches, each volume is transformed once into reusable channels: normalized intensity, Gaussian-smoothed intensity at sigma 1, 2, and 4, local mean and standard deviation with window sizes 5 and 9, gradient magnitude, Laplacian of Gaussian at sigma 1 and 2, and three normalized spatial coordinates. This gives both forests local intensity context, texture, edges, and a coarse anatomical position prior without recomputing filters for every voxel batch.

The project baseline sets `n_estimators=200` (per stage), `max_depth=20`, `min_samples_leaf=2`, and `max_features="sqrt"`. Stage 1 samples five background voxels per pancreas voxel and uses no additional class weighting; Stage 2 samples balanced tumour/non-tumour voxels inside dilated ground-truth pancreas regions and uses `class_weight="balanced_subsample"`. Both forests use `n_jobs=-1` and seed 42. The Stage 1 foreground ratio is intentionally less extreme than the full-scan ratio, while exposing the forest to substantially more background than the previous balanced sampler.

Training initializes conservative probability thresholds at 0.5. Run `tune` on the validation split after training to select separate Stage 1 and Stage 2 thresholds. Tuning also uses the largest connected Stage 1 component and stores the selected thresholds in the model artifact. Prediction uses those saved thresholds. The Stage 2 dilation supplies context, but tumour labels are emitted only inside the cleaned Stage 1 mask.

You can change the tree count, depth, minimum leaf size, feature subset, class weights, sample caps, Stage 1 negative ratio, dilation size, minimum component size, and seed with `--n-estimators`, `--max-depth`, `--min-samples-leaf`, `--max-features`, `--stage1-class-weight`, `--stage2-class-weight`, `--samples-per-class`, `--samples-per-class-per-case`, `--stage1-negative-ratio`, `--dilation-iterations`, `--min-component-size`, and `--seed`. `--max-features` accepts `sqrt`, `log2`, or `all` (all 14 filter and position channels); class weights accept `none`, `balanced`, or `balanced_subsample`. For example:

```bash
python models/random_forest.py train --n-estimators 300 --max-depth 24 --min-samples-leaf 3
python models/random_forest.py train --dilation-iterations 4
python models/random_forest.py tune
```

The exact model, feature, sampling, class-weight, dilation, component, and threshold settings are stored in the model artifact. Keep preprocessing and the split unchanged for comparison; tune on validation data only and record selected settings before the single test evaluation. The model remains a research baseline and is not clinically validated.

### Random-forest experiments

The repository includes a reproducible proxy-sweep workflow under `experiments/`. It is currently implemented for the random forest, but its run manifests and long-format metrics are intentionally model-neutral so equivalent logistic-regression and U-Net sweeps can be added later.

First create a fixed proxy/confirmation split from the original validation patients:

```bash
python experiments/create_rf_proxy_split.py --seed 42 --proxy-cases 8
```

The generated `experiments/random_forest_proxy_split.json` keeps the original training patients, places eight complete validation volumes in `val` for proxy screening, and places the remaining validation volumes in `test` for confirmation. The `test` key in this experiment manifest is **not** the project's held-out test split. The real `data/processed/splits.json` must remain unchanged.

Run one proxy sweep phase at a time:

```bash
python experiments/run_random_forest_sweep.py --phase trees
python experiments/run_random_forest_sweep.py --phase depth-leaf
python experiments/run_random_forest_sweep.py --phase max-features
python experiments/run_random_forest_sweep.py --phase class-weight
python experiments/run_random_forest_sweep.py --phase random-state
```

Each configuration trains on all manifest training patients, tunes thresholds on the proxy `val` patients, and evaluates both proxy `val` and confirmation `test` patients. Completed runs are skipped, so an interrupted phase can be resumed. Results and per-run manifests are written under `data/experiments/random_forest/`; the aggregate case-level file is `data/experiments/random_forest/case_metrics.csv`. The sweep currently tests:

| Phase | Values |
|---|---|
| `trees` | 50, 100, 150, 200, 300 estimators |
| `depth-leaf` | depths 10/15/20/25 × leaf sizes 1/2/4/8 |
| `max-features` | `sqrt`, `log2`, `all` |
| `class-weight` | Stage 1/Stage 2 combinations of `none`, `balanced`, and `balanced_subsample` |
| `random-state` | 0, 1, 21, 42, 123, 999 |

Generate tuning figures separately from the final model-comparison figures:

```bash
python experiments/plot_random_forest_sweeps.py
```

Figures are saved to `data/experiments/random_forest/figures/`. `plot_results.py` remains reserved for the final logistic-regression/random-forest/U-Net comparison.

The sweep calls `evaluate.py` with the experiment manifest and records Dice, precision, recall, truth voxels, predicted voxels, and intersection voxels. `evaluate.py` accepts the same custom `--splits`, `--predictions`, and `--out` options for these runs while retaining its normal `data/results/dice_per_case.csv` workflow. Select a configuration using proxy results, confirm it on the remaining validation patients, then retrain/tune the selected configuration using the full validation split before evaluating the real test split once.

## 3D U-Net

The 3D U-Net trains on random patches from the preprocessed volumes and the same patient-level split as the classical baselines. It uses a four-level encoder/decoder with skip connections, GroupNorm, and a combined multiclass cross-entropy plus foreground Dice loss. Training evaluates full validation volumes with sliding-window inference and saves the checkpoint with the best mean foreground per-case Dice. Predictions are also produced with sliding windows and saved as compressed `.npz` files.

Train and predict on the validation split:

```bash
python models/unet3d.py train
python models/unet3d.py predict --split val
```

The default model artifact is `data/models/unet3d.pt`. Once settings are chosen on validation data, run final test evaluation with:

```bash
python models/unet3d.py predict --split test
```

Training supports multiclass background/pancreas/tumour segmentation by default, or tumour-versus-rest with `--target tumour`. For example:

```bash
python models/unet3d.py train --patch-size 64 64 32 --base-channels 16 --epochs 50
```

### Editable U-Net parameters and starting point

The starting configuration uses multiclass labels, a `64 x 64 x 32` voxel patch, 16 base feature channels, 50 epochs, one sampled patch per training case per epoch, batch size 2, and a 75% chance that a patch is centered on a labelled foreground voxel. Foreground patch centers are chosen among the foreground classes present in that case, giving pancreas and tumour equal chances when both are present. Optimization uses AdamW with learning rate `0.001` and weight decay `0.00001`; cross-entropy and soft Dice losses each have weight `1`. Seed 42 is used for reproducibility, validation is run every 5 epochs, and the checkpoint with the best validation mean foreground Dice is retained.

The following training options can be changed from the command line:

| Option | Starting value | Purpose |
|---|---:|---|
| `--target` | `multiclass` | Predict all three labels, or use `tumour` for tumour-versus-rest. |
| `--patch-size` | `64 64 32` | 3D patch dimensions in voxels. |
| `--base-channels` | `16` | Feature channels in the first U-Net level; later levels double each time. |
| `--epochs` | `50` | Maximum training passes through the training cases. |
| `--patches-per-case` | `1` | Random patches sampled from each training case per epoch. |
| `--batch-size` | `2` | Number of patches per optimizer update. |
| `--foreground-probability` | `0.75` | Probability of centering a patch on a labelled foreground voxel rather than a random location. |
| `--learning-rate` | `0.001` | AdamW learning rate. |
| `--weight-decay` | `0.00001` | AdamW weight decay. |
| `--ce-weight` | `1` | Cross-entropy contribution to the loss. |
| `--dice-weight` | `1` | Foreground soft-Dice contribution to the loss. |
| `--seed` | `42` | Random seed for initialization, case order, and patch sampling. |
| `--validation-every` | `5` | Run full-volume validation after this many epochs (and always on the last epoch). |
| `--overlap` | `0.5` | Fractional overlap of sliding windows during validation or prediction. |
| `--inference-batch-size` | `1` | Number of windows evaluated together during training validation. |
| `--device` | `auto` | `auto` selects CUDA, Apple MPS, or CPU; a device can also be selected explicitly. |

`--data`, `--splits`, and `--model` change the data, shared split, and checkpoint paths. Prediction additionally requires `--split val` or `--split test`, and accepts `--batch-size` for inference windows plus `--out` for the output directory. Training and prediction use the same saved patch size and architecture. The initial values are reproducible starting settings, not tuned or clinically validated recommendations. Keep preprocessing and `splits.json` unchanged for comparisons, select settings using validation data, and use test data only for final evaluation. This project remains research-only and is not for clinical decision-making.

The CLI exposes the main training and inference hyperparameters. The current implementation keeps the four-level network topology, two 3D convolutions per block, GroupNorm/LeakyReLU, AdamW, and the cross-entropy/soft-Dice loss formulation fixed; changing those requires editing `models/unet3d.py`. The dataset, preprocessing, and shared split are protocol choices rather than U-Net-specific tuning parameters.

## Comparing model results

Each model can be evaluated on the device where its predictions are stored. Run `evaluate.py` for one model and save its per-case CSV to a separate file:

```bash
python evaluate.py --models logistic_regression --out data/results/logistic_regression_dice_per_case.csv
python evaluate.py --models random_forest --out data/results/random_forest_dice_per_case.csv
python evaluate.py --models unet3d --out data/results/unet3d_dice_per_case.csv
```

`evaluate.py` still needs the matching processed labels and predictions on that device. Copy the three resulting CSV files to the device where you want to make the figures, then run:

```bash
python plot_results.py \
  --logistic-regression-csv data/results/logistic_regression_dice_per_case.csv \
  --random-forest-csv data/results/random_forest_dice_per_case.csv \
  --unet3d-csv data/results/unet3d_dice_per_case.csv
```

The plotter checks that each file contains results for its specified model and combines them in memory. Figures are saved to `data/results/` by default; change this with `--out-dir`.
