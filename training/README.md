# Training and testing protocol 

The benchmark covers two experiments with different tests focusing on the standard observation-based empirical-statistical downscaling (ESD) and RCM downscaling emulation approaches. For each region, data is provided from a single RCM driven by two different GCMs, one used both for training and testing (denoted below as `same GCM`) and the other only used to test transferability (denoted as `different GCM`).

For both experiments, training is based on perfect (upscaled) predictors from the RCM while test experiments explore both perfect and imperfect (from the driving GCM) predictors. Predictands (target for training) correspond to the RCM daily, high-resolution 10 km maximum temperature and total precipitation output.

## Experiments

### Observation-based downscaling (ESD Pseudo-Reality)

A 20-year (1961–1980) training period in present climate conditions, designed to mimic the standard statistical climate downscaling approach and test extrapolation capabilities of the methods.

| Test   | Test Period | Predictor type | Eval |
|----------------|---------------|----------------|------|
| Test 1 : Perfect Cross-Validation | Historical<br>(1981–2000) | Perfect (from RCM),<br>same GCM | Error, Clim |
| Test 2: Imperfect Cross-Validation | Historical<br>(1981–2000) | Imperfect (from GCM),<br>same GCM | Error, Clim |
| Test 3: Perfect Extrapolation | 2041–2060<br>2080–2099 | Perfect (from RCM),<br>same GCM | Change signal for mid/final term |
| Test 4: Imperfect Extrapolation | 2041–2060<br>2080–2099 | Imperfect (from GCM),<br>same GCM | Change signal for mid/final term |
| Test 5: Perfect Extrapolation<br>(GCM Transferability) | 2041–2060<br>2080–2099 | Perfect (from RCM),<br>different GCM | Change signal for mid/final term |


### RCM Emulator (historical + future training)

A 40-year (1961–1980 + 2080–2099) training period combining present and future climates, focused on testing interpolation and transferability of emulators.

| Test   | Test Period | Predictor type | Eval |
|----------------|---------------|----------------|------|
| Test 1: Perfect Cross-Validation | Historical<br>(1981–2000) | Perfect (from RCM),<br>same GCM | Error, Clim |
| Test 2: Imperfect Cross-Validation | Historical<br>(1981–2000) | Imperfect (from GCM),<br>same GCM | Error, Clim |
| Test 3: Perfect Interpolation  | 2041–2060  | Perfect (from RCM),<br>same GCM | Change signal |
| Test 4: Imperfect Interpolation | 2041–2060  | Imperfect (from GCM),<br>same GCM | Change signal |
| Test 5: Perfect Interpolation<br>(GCM Transferability) | 2041–2060  | Perfect (from RCM),<br>different GCM | Change signal |
| Test 6: Imperfect Interpolation<br>(GCM Transferability) | 2041–2060  | Imperfect (from GCM),<br>different GCM | Change signal |

## Model Training and Evaluation

For each experiment, models must be trained for the two required target variables (maximum temperature and precipitation), jointly (multivariate) or individually. If possible, please train the models both with and without model orography as a covariate (this will correspond to two separate submissions; for more details, see [Submit your model](https://WCRP-CORDEX.github.io/ml-benchmark/contributing/submission/)). This will allow us to assess the importance of including such covariates in the models. Some examples of model training can be found in [Train your model](https://WCRP-CORDEX.github.io/ml-benchmark/contributing/training/).

To evaluate models, we use the [ml-evaluation](https://github.com/c3s-cordex-ml/ml-evaluation) library , which includes a comprehensive set of evaluation diagnostics for assessing ML-based downscaling methods. `ml-evaluation` incorporates a specific `benchmark` track that computes the six diagnostic metrics that are used for benchmarking. Guidelines for evaluating your model are in [Evaluate your model](https://WCRP-CORDEX.github.io/ml-benchmark/contributing/evaluation/).

## Training example

This repository  contains an example of how to train a model on the CORDEX ML-Bench data. It uses [DeepESD](https://doi.org/10.5194/gmd-15-6747-2022), a simple convolutional neural network, implemented in PyTorch. The example shows the workflow only; it is not tuned and its results are not meant as a reference.

- [`training.ipynb`](https://github.com/WCRP-CORDEX/ml-benchmark/blob/main/training/training.ipynb): step-by-step tutorial that trains DeepESD for maximum temperature in one domain (SA), from loading and standardising the data to evaluating and plotting the predictions.

- [`training.py`](https://github.com/WCRP-CORDEX/ml-benchmark/blob/main/training/training.py): the same model as a script that loops over all variables (`tasmax`, `pr`), domains (ALPS, NZ, SA) and training experiments, and saves the trained weights to `training/models/`.

### Running the example

1. Download the benchmark data (see [`data_download.ipynb`](https://github.com/WCRP-CORDEX/ml-benchmark/blob/main/data/data_download.ipynb); the code expects it in `data/Bench-data/`.

2. Run the example from the repository folder, using the project environment (`pixi install` creates it the first time):
   - **Notebook**: open it in JupyterLab, which starts in your browser:
     ```bash
     pixi run lab training/training.ipynb
     ```
     Alternatively, open it in your own editor (e.g. VS Code).
   - **Script**: run it from inside the `training` folder, as it uses paths relative to it:
     ```bash
     cd training && pixi run python training.py
     ```

Once your model is trained, see [Submit your model](https://WCRP-CORDEX.github.io/ml-benchmark/contributing/submission/) for the format of the predictions.
