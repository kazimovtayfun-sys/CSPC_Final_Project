

rule all:
    input:
        "results/cycles.csv",
        "results/cycles_filtered.csv",
        "results/features.csv",
        "results/fit_predictions.csv",
        "results/arps_predictions.csv",
        "results/ml_predictions.csv",
        "results/intervals.csv",
        "results/mae_by_window.csv",
        "results/wilcoxon_by_window.csv",
        "results/fig1.pdf",
        "results/fig2.pdf",
        "results/fig3.pdf",
        "results/fig4.pdf",
        "results/table1.tex",
        "results/table2.tex",
        "results/table3.tex"


rule load:
    input:
        "data/raw/metadata.csv"
    output:
        "results/cycles.csv"
    shell:
        "python -m src.load --input {input:q} --output {output:q}"


rule signal:
    input:
        "results/cycles.csv"
    output:
        "results/cycles_filtered.csv"
    run:
        import pandas as pd
        from src.signal import filter_cycles

        cycles = pd.read_csv(input[0])
        filter_cycles(cycles).to_csv(output[0], index=False)


rule features:
    input:
        "results/cycles.csv"
    output:
        "results/features.csv"
    shell:
        "python -m src.features --input {input:q} --output {output:q}"


rule fit:
    input:
        "results/cycles_filtered.csv"
    output:
        "results/fit_predictions.csv"
    shell:
        "python -m src.fit --input {input:q} --output {output:q}"


rule arps:
    input:
        "results/cycles.csv"
    output:
        "results/arps_predictions.csv"
    shell:
        "python -m src.arps_predictions --input {input:q} --output {output:q}"


rule ml:
    input:
        "results/features.csv"
    output:
        "results/ml_predictions.csv"
    shell:
        "python -m src.ml"


rule uncertainty:
    input:
        "results/cycles.csv",
        "results/features.csv",
        "results/fit_predictions.csv",
        "results/arps_predictions.csv",
        "results/ml_predictions.csv"
    output:
        "results/intervals.csv"
    run:
        from pathlib import Path
        from src.uncertainty import build_intervals

        folder = Path(output[0]).parent
        intervals = build_intervals(results_dir=folder, n_bootstrap=200, seed=42)
        intervals.to_csv(output[0], index=False)


rule compare:
    input:
        "results/intervals.csv"
    output:
        "results/mae_by_window.csv",
        "results/wilcoxon_by_window.csv",
        "results/table2.tex"
    shell:
        "python -m src.compare"


rule dataset_table:
    input:
        "results/cycles.csv",
        "results/intervals.csv"
    output:
        "results/table1.tex"
    shell:
        "python -m src.tables"


rule soh_figure:
    input:
        "results/cycles_filtered.csv",
        "results/fit_predictions.csv"
    output:
        "results/fig1.pdf"
    shell:
        "python -m src.plot_soh"


rule fade_forecast_figure:
    input:
        "results/cycles.csv",
        "results/fit_predictions.csv",
        "results/arps_predictions.csv"
    output:
        "results/fig2.pdf"
    shell:
        "python -m src.plot_fade_forecasts"


rule aic_table:
    input:
        "results/fit_predictions.csv"
    output:
        "results/table3.tex"
    shell:
        "python -m src.aic_table"


rule forecast_error_figure:
    input:
        "results/mae_by_window.csv"
    output:
        "results/fig3.pdf"
    shell:
        "python -m src.plot_forecast_error"


rule eol_interval_figure:
    input:
        "results/intervals.csv"
    output:
        "results/fig4.pdf"
    shell:
        "python -m src.plot_eol_intervals"
