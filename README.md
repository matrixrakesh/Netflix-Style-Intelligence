# Netflix-Style Intelligence

Modular, object-oriented unsupervised learning system for grouping and profiling Movies and TV Shows from a public Netflix catalogue snapshot (`netflix_titles.csv`).

> **Note on the dataset:** The catalogue snapshot covers titles added up to January 2021 (7,787 rows: 5,377 Movies and 2,410 TV Shows). It reflects catalogue availability rather than viewer watch history or internal streaming recommendations. Genre tags (`listed_in`) are never used to form clusters—only afterwards for human interpretation.

---

## Architecture Overview

The package (`src/netflix_intelligence/`) follows SOLID principles and clean OOP separation of concerns:

```text
Netflix-Style-Intelligence/
├── configs/                         # YAML pipeline configurations (Movies & TV Shows)
├── data/                            # Canonical netflix_titles.csv dataset
├── notebooks/                       # Refactored thin notebooks backed by the package
├── src/netflix_intelligence/
│   ├── config/                      # Frozen dataclass configs (YAML loader) & structured logger
│   ├── domain/                      # Enums & immutable domain entities (PreparedDataset, PipelineReport, ...)
│   ├── ingestion/                   # DataLoader(ABC) & CsvCatalogueLoader with schema checks
│   ├── preprocessing/               # FeatureExtractors, BaseCataloguePreprocessor, Movie/TV preprocessors, FeatureScaler
│   ├── clustering/                  # BaseClusterer(ABC), KMeansClusterer, ElbowAnalyzer, WardHierarchicalClusterer, ClusterComparator
│   ├── evaluation/                  # Post-hoc TagProfiler, FactSheetBuilder, ClaimNumberAuditor
│   ├── visualization/               # Headless-safe Matplotlib Visualizer (elbow, dendrogram, cluster sizes)
│   ├── pipelines/                   # ClusteringPipeline orchestrator (dependency injection)
│   └── interfaces/                  # CLI (`netflix-intel`) & FastAPI service (`create_app`)
├── tests/                           # Unit tests & pinned TV Show reference-band integration tests
├── pyproject.toml                   # Package metadata, CLI entrypoint, pytest/ruff/mypy config
└── requirements.txt                 # Runtime dependencies + editable package install
```

Original workshop and project starter materials are preserved in `datasets/`, `project_datasets/`, and `project_problem_statement/`.

---

## Prerequisites

- **Git**
- **Python 3.11+** (tested on Python 3.12.3)

---

## Step-by-Step Local Setup (After Cloning from GitHub)

### Step 1: Clone the Repository
```bash
git clone https://github.com/<your-username>/Netflix-Style-Intelligence.git
cd Netflix-Style-Intelligence
```

### Step 2: Create and Activate a Virtual Environment

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

For **running the CLI, API, and Python package**:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

For **development, testing, linting, type-checking, and Jupyter notebooks** (recommended):
```bash
pip install --upgrade pip
pip install -e ".[dev]"
```

---

## Running the Project

### 1. Run the Verification Suite (Tests, Lint & Type Check)
```bash
# Unit & pinned TV Show reference-band integration tests (with coverage)
pytest --cov=netflix_intelligence --cov-report=term-missing

# Linter & strict static type check
ruff check src tests
mypy src
```

### 2. Run the Command-Line Interface (CLI)

**TV Shows pipeline** ($k=4$, with `n_countries` ablation, saving JSON report and diagnostic PNG charts):
```bash
netflix-intel run \
  --config configs/tv_shows_default.yaml \
  --k 4 \
  --ablate n_countries \
  --output-dir outputs/tv_k4
```

**Movies pipeline** ($k=5$):
```bash
netflix-intel run \
  --config configs/movies_default.yaml \
  --output-dir outputs/movies_k5
```

Optional flags:
- `--k <int>`: override the target number of clusters (e.g., `3`, `4`, `5`, or `6`).
- `--ablate <feature>`: drop one feature and re-run K-Means to compare group sizes.
- `--json-logs`: emit structured JSON log lines to stderr.

### 3. Run & Test the FastAPI Service

Start the API server on port `8001` (Terminal 1):
```bash
uvicorn netflix_intelligence.interfaces.api:create_app --factory --host 127.0.0.1 --port 8001
```
Once running, open the interactive Swagger docs at `http://127.0.0.1:8001/docs`.

Test all endpoints from another terminal (Terminal 2):
```bash
# Health check
curl -s http://127.0.0.1:8001/health | python3 -m json.tool

# Cluster profiles & post-hoc top genre tags
curl -s http://127.0.0.1:8001/clusters/profiles | python3 -m json.tool

# Elbow inertias, K-Means vs. Ward sizes & cross-table
curl -s http://127.0.0.1:8001/clusters/metrics | python3 -m json.tool

# Predict cluster for a new TV show
curl -s -X POST http://127.0.0.1:8001/clusters/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"seasons": 2, "release_year": 2020, "maturity": 3, "n_genres": 2, "n_countries": 1}}' \
  | python3 -m json.tool

# Audit narrative claims against verified pipeline facts
curl -s -X POST http://127.0.0.1:8001/audit/claims \
  -H "Content-Type: application/json" \
  -d '{"sentences": ["We clustered 2,408 TV Show titles into 4 groups.", "Around 999 titles failed."]}' \
  | python3 -m json.tool
```

### 4. Execute the Refactored Notebooks

Launch Jupyter or execute the notebooks top-to-bottom from the terminal:
```bash
# Execute in-place via nbconvert
jupyter nbconvert --to notebook --execute --inplace \
  notebooks/tv_groups_project_refactored.ipynb \
  notebooks/movie_groups_refactored.ipynb

# Or open interactively in Jupyter
jupyter notebook notebooks/
```
