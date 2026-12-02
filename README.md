# SupeRR Algorithm

Player ranking pipeline for **SupeRR Selector Season 2 (Round 1)** that identifies the Top 10 most reliable batters and bowlers in high-pressure T20 match situations.

For full specifications and system design, see [`PRD.md`](./PRD.md) and [`ARCHITECTURE.md`](./ARCHITECTURE.md).

## Directory Layout

```text
superr-algorithm/
├── Data Pack/             # Input match and ball-by-ball CSV files
├── outputs/               # Generated Top 10 tables, validation metrics, and charts
├── src/superr_pressure/   # Pipeline modules (loading, scoring, ranking, reporting)
├── tests/                 # Automated pytest suite
├── run_pipeline.py        # Pipeline entry point
├── pyproject.toml
└── requirements.txt
```

## Setup & Usage

Requires Python 3.11+.

```bash
git clone git@github.com:wwwrryyy/superr-algorithm.git
cd superr-algorithm
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the pipeline (reads from `Data Pack/` and writes results to `outputs/`):

```bash
python run_pipeline.py
```

Run tests:

```bash
pytest
```
