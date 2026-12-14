## Requirements

The scripts in this repository run in a Python environment that can be created in two ways.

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
