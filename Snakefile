rule all:
    input:
        "results/cycles.csv",
        "results/features.csv"

rule load:
    input:
        "data/raw/metadata.csv"
    output:
        "results/cycles.csv"
    shell:
        "python src/load.py --input {input} --output {output}"

rule features:
    input:
        "results/cycles.csv"
    output:
        "results/features.csv"
    shell:
        "python -m src.features --input {input} --output {output}"
