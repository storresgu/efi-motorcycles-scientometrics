#!/usr/bin/env bash
# Reproduces every number, table and figure of the article from the Scopus export.
set -e
export PYTHONHASHSEED=0   # fixed hash order so that Louvain communities are identical in every run
python scripts/analysis.py data/raw/scopus.csv
python scripts/tree_of_science.py data/raw/scopus.csv
python scripts/figures.py
