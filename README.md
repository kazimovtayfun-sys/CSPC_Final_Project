# Predicting lithium-ion battery life from early discharge cycles

How early can we predict when a battery will reach 80% state of health?
This project compares nine forecasting methods on NASA battery discharge data
using the first 20, 30, 40, 50, 60, 70, or 80 observed cycles. The methods include
four empirical fade curves, three Arps decline curves, linear regression, and
random forest. The two machine-learning models use leave-one-battery-out
validation.

The analysis reports end-of-life prediction error in discharge cycles and
measures how often nominal 90% prediction intervals contain the observed
end-of-life cycle.

## Contributors

- [@ayanursamadli-cloud](https://github.com/ayanursamadli-cloud)
- [@ayshasz](https://github.com/ayshasz)
- [@fidangazanfarli](https://github.com/fidangazanfarli)
- [@Maxinator3000](https://github.com/Maxinator3000)

## Data

Download the [NASA Battery Dataset on Kaggle](https://www.kaggle.com/datasets/patrickfleith/nasa-battery-dataset). See [the metadata instructions](data/raw/README.md) for the exact file and checksum.

## Setup

From a terminal with Git and Conda installed, clone the repository and create
the project environment:

```bash
git clone https://github.com/kazimovtayfun-sys/CSPC_Final_Project.git
cd CSPC_Final_Project
conda env create -f environment.yml
conda activate cspc_capstone
```

The workflow reads `data/raw/metadata.csv`. If the file is missing, follow the
[metadata instructions](data/raw/README.md) to obtain it and verify its checksum.

## Run the analysis

From the repository root, with `cspc_capstone` active, run:

```bash
snakemake --cores 1
```

This command can build the analysis from an empty `results/` directory.
Snakemake generates missing outputs and skips work that is already up to date.

## Results

- `results/mae_by_window.csv` reports mean absolute EOL error and its 95%
  bootstrap confidence interval for each method and observation window.
- `results/intervals.csv` contains the 90% prediction bounds and coverage results.
- `results/wilcoxon_by_window.csv` contains paired comparisons of forecast errors.
- `results/fig1.pdf` through `results/fig4.pdf` show capacity fade, extrapolated
  forecasts, error versus observation window, and predicted versus observed EOL.
- `results/table1.tex` through `results/table3.tex` contain the battery dataset
  summary, forecast error comparison, and AIC comparison for the paper.

## Repository layout

| Path | Contents |
| --- | --- |
| `data/raw/` | Input metadata and data-source instructions |
| `src/` | Data preparation, forecasting, uncertainty analysis, and figure and table generation |
| `tests/` | Automated tests for the analysis modules |
| `results/` | Generated CSV files, PDF figures, and LaTeX tables |
| `paper/` | Directory reserved for paper materials |
| `Snakefile` | Workflow rules and dependencies |
| `environment.yml` | Conda environment specification |
