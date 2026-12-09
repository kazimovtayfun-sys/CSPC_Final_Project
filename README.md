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

# CSPC_Final_Project

## Contributors

- [@ayanursamadli-cloud] - Explored the battery data and plotted state of health across cells. Integrated data loading, feature extraction, forecasting, and uncertainty estimation into Snakemake. Tested interval coverage on simulated batteries and documented how to reproduce the analysis. 
- [@ayshasz] - Implemented the state-of-health filter and the leave-one-battery-out machine-learning forecasts. Tested that each held-out battery was excluded from training. Produced the capacity-fade and model-extrapolation plots (Figures 1–2) and the AIC comparison (Table 3). 
- [@fidangazanfarli] - Implemented residual bootstrap and prediction intervals, evaluated interval coverage, and tested parameter recovery for the empirical fade models. Compared forecast errors across observation windows and produced the dataset and forecast-error summaries (Tables 1–2). 
- [@Maxinator3000] - Implemented the empirical fade models, AIC ranking, and extrapolation to the end-of-life threshold. Produced the forecast-error and interval plots (Figures 3–4) and extended Snakemake to regenerate all figures and tables. 
- [@kazimovtayfun-sys] - Set up the repository and documented the data source. Implemented the Arps decline-curve ODE solver and end-of-life forecasts, and tested the solver and observation cutoffs. 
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
