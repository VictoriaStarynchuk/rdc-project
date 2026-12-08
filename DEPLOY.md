# Deploying the Road Infrastructure Damage Criticality Analysis System

This document describes three ways to run the system: a containerized demo,
a local run without containers, and the full cycle from data preparation to
model training. The first option is enough to check that the system works.

---

## 1. Archive contents

| Directory | Purpose |
|---|---|
| `rdc/` | computational core: detection, measurement, normative assessment, segment condition, network analysis, ranking |
| `api/` | FastAPI application, database access, working-state assembly |
| `db/schema.sql` | database schema: seven tables, spatial types, integrity constraints |
| `web/index.html` | web interface: segment list, segment card, map |
| `scripts/` | scripts for data preparation, training, calibration, export, and runs |
| `data/geo/` | road axis and street network graph from OpenStreetMap, network protocol |
| `data/export/` | precomputed defect lists (ground-truth labels and model detections) |
| `runs/train/fine5_b/weights/best.pt` | trained detection model |
| `reports/` | generated reports: metrology, normatives, taxonomy, criteria |

The archive does **not** include: the `.venv` virtual environment, the raw
image datasets in `data/raw`, the intermediate directories `data/interim` and
`data/processed`, or training logs. Image datasets are downloaded separately
(section 4).

---

## 2. Quick demo deployment (containers)

Requires Docker and Docker Compose. Nothing else needs to be installed.

```bash
cd rdc-project
docker compose up --build
```

On first start, a PostgreSQL 16 image with the PostGIS 3.4 extension is
started, the schema from `db/schema.sql` is applied automatically, and then
the API image is built.

Once running, open **http://localhost:8000** — the web interface is served at
the root.

Health check:

```bash
curl http://localhost:8000/api/health
```

The response contains the fields `db` (whether the database is reachable) and
`state_loaded` (whether the working state has been assembled). Both must be
true.

Stopping:

```bash
docker compose down          # keeps database data
docker compose down -v       # also deletes database data
```

### What exactly the demo shows

The API container does not include PyTorch or Ultralytics: an image with them
would weigh several gigabytes for code that is not executed in the demo.
Instead of running the model, a precomputed list of its detections is used —
`data/export/defects_test_model.json`. This file is set in
`docker-compose.yml` via the `RDC_DEFECTS_JSON` variable.

To see the system run on manual ground-truth labels instead of model
detections (the reference task from subsection 4.3):

```bash
RDC_DEFECTS_JSON=data/export/defects_test.json docker compose up
```

The system reports which defect source is used in the current run at
`/api/meta/provenance`, so there is no need to track it manually.

---

## 3. Local run without containers

Requires Python 3.12 and, optionally, PostgreSQL with PostGIS.

```bash
cd rdc-project
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-api.txt
```

The database can be started separately from the same image:

```bash
docker compose up db
```

Starting the API:

```bash
export RDC_DSN=postgresql://rdc:rdc@localhost:5433/rdc
export RDC_DEFECTS_JSON=data/export/defects_test_model.json
export RDC_NETWORK_GEOJSON=data/geo/network_stryiska.geojson
export RDC_NETWORK_PROTOCOL=data/geo/network_protocol.json
uvicorn api.main:app --reload --port 8000
```

---

## 4. Full cycle: from data to training

```bash
pip install -r requirements.txt    # full set, including PyTorch
make selftest                      # self-check before every run
```

Downloading the raw image datasets:

```bash
make data            # list of sources and their status
make data-minimal    # download the required minimum
```

Preparation: label conversion, tiling images into 640×640 tiles, and
splitting into training, validation, and test sets:

```bash
make prepare
```

Training the detection model:

```bash
make smoke DEVICE=0 IMGSZ=640 EPOCHS=30
```

`DEVICE=0` means the first GPU, `DEVICE=cpu` means computing on the CPU, and
`DEVICE=auto` selects automatically.

Calibrating conformal intervals on the trained weights:

```bash
make calibrate W=runs/train/fine5_b/weights/best.pt
```

Exporting model detections to the format accepted by the API:

```bash
python3 scripts/export_defects.py --weights runs/train/fine5_b/weights/best.pt \
    --split test --out data/export/defects_test_model.json
```

Building the street network graph and the protocol with segment importance
and the no-detour penalty:

```bash
python3 scripts/fetch_network_osm.py
python3 scripts/run_network.py
```

End-to-end run and reports:

```bash
make criticality SEGMENTS=50 DRAWS=10000
make reports
```

---
