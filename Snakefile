rule all:
    input:
        "results/cycles.csv"

rule load:
    input:
        "data/raw/metadata.csv"
    output:
        "results/cycles.csv"
    shell:
        "python src/load.py --input {input} --output {output}"