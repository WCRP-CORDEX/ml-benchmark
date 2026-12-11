# CORDEX ML-Bench: A benchmark for Machine Learning-Based Regional Climate Downscaling

<!-- --8<-- [start:home1] -->

CORDEX ML-Bench is the first benchmark developed under the [CORDEX](https://cordex.org) initiative to evaluate machine learning models for regional climate downscaling across multiple regions. It provides standardized training and testing protocols for two classes of methods: observation-based downscaling and regional climate model (RCM) emulation. The benchmark datasets include RCM simulations driven by different global climate models (GCMs). 

More than 40 methods were submitted during the initial blind phase. The experimental design and first results are described in [Rampal et al. (2027)](https://arxiv.org/abs/2606.29172)). The benchmark remains open to new submissions, and all methods are evaluated using the same protocol. The submission dates distinguish methods evaluated during the blind phase (submitted before April 2026) from later contributions, for which the test data were publicly available. 

The latest benchmark results are available through the two links below, which list the submitted models and show how they perform across experiments.

- The table of [contributing models](https://WCRP-CORDEX.github.io/ml-benchmark/results/models) lists the submitted methods and provides links to publications and code repositories where available.
- The [scoreboards](https://WCRP-CORDEX.github.io/ml-benchmark/results/scoreboard/) reports and compares model performance across experiments, including a ranking of best performing methods.

<!-- --8<-- [end:home1] -->

<!-- --8<-- [start:intro1] -->

## Overview of the Benchmark: Datasets and Experiments

The benchmark covers three geographic regions: New Zealand (NZ), Europe (ALPS) and South Africa (SA) with ~10km target resolution. Training and test datasets (NetCDF files, approximately 5 GB per domain) are provided for each region, including common large-scale predictors ($Z$, $U$, $V$, $T$, $Q$ at 850, 700, 500, and 300 $hPa$, at a resolution of 200km), as well as model orography, and predictands (daily maximum temperature and total precipitation). More information in the [dataset page](https://WCRP-CORDEX.github.io/ml-benchmark/contributing/data).

<div align="center">
<img src="images/CORDEX_ML-bench_domains.png" alt="CORDEX ML-Bench domains" width="500"/>
</div>

The benchmark covers two experiments with different tests focusing on the standard observation-based empirical-statistical downscaling (ESD) and RCM downscaling emulation approaches. For each region, data is provided from a single RCM driven by two different GCMs, one used both for training and testing (denoted below as `same GCM`) and the other only used to test transferability (denoted as `different GCM`).

For both experiments, training is based on perfect (upscaled) predictors from the RCM while test experiments explore both perfect and imperfect (from the driving GCM) predictors. Predictands (target for training) correspond to the RCM daily, high-resolution 10 km maximum temperature and total precipitation output. More information in the [training page](https://WCRP-CORDEX.github.io/ml-benchmark/contributing/training).

<!-- --8<-- [end:intro1] -->

<!-- --8<-- [start:contributing] -->

## Contributing to the Benchmark

Contributors are expected to follow the prescribed training and testing protocol and keep the test data separate from model development, tuning and selection and require model registration and uploading the evaluation results for the different experiments. The following pages guide you through the different steps of the process:

* [Dataset overview](https://WCRP-CORDEX.github.io/ml-benchmark/contributing/data/) introduces the dataset: the three domains, the variables used as predictors or predictands, and the file structure.
* [Train your model](https://WCRP-CORDEX.github.io/ml-benchmark/contributing/training/) gives you a possible training workflow.
* [Submit your model](https://WCRP-CORDEX.github.io/ml-benchmark/contributing/submission/) explains how your model output must be organized and how to register your model via [GitHub Issues](https://github.com/WCRP-CORDEX/ml-benchmark/issues/new?template=ml_benchmark_submission.yaml).
* [Evaluate your model](https://WCRP-CORDEX.github.io/ml-benchmark/contributing/evaluation/) teaches how to run the `evaluate` tool within this repository to produce the necessary benchmark metrics.

<!-- --8<-- [end:contributing] -->

<!-- --8<-- [start:intro2] -->

## Requirements

The scripts in this repository, including the evaluation with [`ml-evaluation`](https://github.com/c3s-cordex-ml/ml-evaluation), run in a Python environment that can be created in two ways.

**Option 1: Pixi.** [Pixi](https://pixi.sh) creates the environment inside the repository (in `.pixi/`) from `pixi.toml`, with the exact versions pinned in `pixi.lock`. Install Pixi once (on Windows, see the [installation guide](https://pixi.sh/latest/installation/)), then create the environment from the root of the repository:

```bash
curl -fsSL https://pixi.sh/install.sh | sh   # install Pixi (Linux/macOS), only it isn't already installed
pixi install                                 # create the environment
```

Commands are then run with `pixi run`, e.g. `pixi run evaluate ...`.

**Option 2: Conda.** The [requirements](https://github.com/WCRP-CORDEX/ml-benchmark/tree/main/requirements) directory contains an `environment.yaml` file to create the Conda environment `ml-benchmark`:

```bash
conda env create -f requirements/environment.yaml
conda activate ml-benchmark
```

Alternatively, the basic requirements to run these scripts are:

```
cartopy
matplotlib
ml-evaluation
netcdf4
numpy
os
requests
torch
xarray
zipfile
```
<!-- --8<-- [end:intro2] -->

<!-- --8<-- [start:home2] -->

## Citation

> Rampal, N., González-Abad, J., Addison, H., Baño-Medina, J., Bettolli, M. L., Blasone, V., Booth, B., Coppola, E., Di Gioia, S., Oldham-Dorrington, J., Doury, A., Engelbrecht, F., Fuentes-Franco, R., Gibson, P. B., Glawion, L., Hardy, C., Ivanov, M., Lee, H. K., Legasa, M. N., Olmo, M., Orr, A., Polz, J., Rogers, M. S. J., Schillinger, M., Sharma, S., Soares, P. M. M., Sobolowski, S., Steinkopf, J., Tang, W., Tian, J.-B., Tomé, R., Wang, K.-C., Wang, Y.-C., Watson, P. A. G., Wetherell, T., Widmann, M., & Gutiérrez, J. M. (2026). *CORDEX-ML-Bench: A Benchmark for Data-Driven Regional Climate Downscaling — Experiment Design and Overview*. [arXiv:2606.29172](https://arxiv.org/abs/2606.29172). 

## Contact

Open an [issue](https://github.com/WCRP-CORDEX/ml-benchmark/issues) in this repository.

<!-- --8<-- [end:home2] -->
