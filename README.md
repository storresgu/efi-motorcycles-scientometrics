# Electronic fuel injection in motorcycles: a scientometric analysis (Scopus, 2016–2025)

Data and code for the article *Electronic fuel injection in motorcycles: a scientometric analysis of
the scientific output (2016–2025) and its gaps for technical diagnostics*.

## Data
- `data/raw/scopus.csv` — Scopus export (CSV, all fields, including cited references), 140 records.
- `data/raw/query.txt` — exact search equation, filters, date of the search and number of records.
- `data/processed/` — tables and networks produced by the scripts (GraphML files open in Gephi or VOSviewer).

Scopus records are © Elsevier; they are shared only for the reproducibility of this study.

## Reproduce
```bash
pip install -r requirements.txt
./run_all.sh
```
Outputs:
- `results/results.json` — every indicator quoted in the article
- `results/tree_of_science.json` — root, trunk, branches and leaves
- `figures/` — the figures of the article at 400 dpi (at least 300 dpi at print size)

## Methods in brief
1. Search in Scopus (TITLE-ABS-KEY), 2016–2025, articles, conference papers and reviews in English.
2. Screening: one off-topic record removed (list and reason in `EXCLUDE`, `scripts/analysis.py`) → 139 documents.
3. Performance: annual output, growth, citations, h- and g-index, Bradford core, Lotka.
4. Science mapping: countries and international collaboration; co-authorship network (Louvain communities,
   degree, betweenness, Burt's effective size and constraint); author + index keyword co-occurrence clusters.
5. Tree of Science (Valencia-Hernández et al., 2020): citation network built from the cited references;
   root, trunk, leaves and three branches.
6. Share of documents on diagnosis, faults or maintenance (pattern `DIAG_PATTERN` in `scripts/analysis.py`).

## Authors
Universidad Nacional de Colombia, Sede La Paz.
