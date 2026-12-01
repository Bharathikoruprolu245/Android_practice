# BioMedix-AI

**An in silico drug-discovery platform: from a disease name to a hub gene, a druggability score and a CRISPR off-target safety check.**

BioMedix-AI is a B.Tech capstone project (Computer Science & Biosciences, Centurion University of Technology and Management). It combines an Android app, a Kotlin/Spring Boot analysis backend and a reference Python implementation. The app sends a disease name (and optionally a guide RNA) to the backend, which runs the pipeline and returns a structured report with a plain-language verdict.

> **Research use only.** BioMedix-AI is a screening aid. Its outputs are computational estimates that have not been validated in the lab. They are not medical advice. See [Limitations](#limitations).

---

## What it does

```
Disease name ──► Module 1  Target discovery
                   Open Targets (disease genes) → STRING (protein interactions)
                   → network centrality → hub gene
                      │
                      ├──► Module 2  Druggability         RCSB structure → fpocket → random forest score (0–1)
                      │                                     │
                      └──► Module 3  CRISPR safety        NCBI mRNA → PAM / mismatch scan → site risk → safety score (0–1)
                                                            │
                                         Module 4  Verdict  (thresholds: druggability ≥ 0.70, safety ≥ 0.70)
```

Modules 2 and 3 run concurrently once the hub gene is known. If an external service or tool is unavailable, the pipeline degrades gracefully and labels the affected result as a fallback instead of inventing a value.

## Repository layout

```
.
├── app/                 Android app (Kotlin, Jetpack Compose, Room)
│   └── src/main/java/com/example/biomedix/
│       ├── common/               BioMedixApi (REST client), data contracts, Gemini assistant
│       ├── module1_network/      on-device network analysis (offline fallback)
│       ├── module2_structural/   on-device druggability estimate (offline fallback)
│       ├── module3_genomic/      on-device CRISPR estimate (offline fallback)
│       ├── module4_orchestration/ PipelineRunner: calls the backend, falls back locally
│       ├── data/local/           Room database (report history, users)
│       └── ui/                   Compose screens and ViewModel
├── backend/             Kotlin / Spring Boot analysis service (port 8000)
│   ├── src/main/kotlin/com/biomedix/core/   Modules 1–4, plain Kotlin, no framework dependency
│   ├── src/main/kotlin/com/biomedix/api/    REST controller and wiring
│   ├── src/main/resources/random_forest.json  trained druggability model (exported from scikit-learn)
│   └── src/test/                            parity checks against the Python/networkx/scikit-learn outputs
├── python-pipeline/     Reference implementation (FastAPI, scikit-learn, fpocket) – optional
├── frontend/            Next.js + Tailwind web UI (interface only, not yet connected to the backend)
└── docs/                SRS/SDD and implementation report (PDF)
```

## Architecture

```
Android app ──HTTP/JSON──►  Spring Boot backend  ──►  Open Targets · STRING · RCSB · NCBI
 (Compose)                  (Kotlin, port 8000)  ──►  fpocket (local binary, Ubuntu)
     │
     └── backend unreachable? → on-device modules, results marked "offline fallback"
```

The backend is meant to run on **Ubuntu**, because pocket detection needs the `fpocket` command-line tool. The app reaches it over REST. Native Android clients are not subject to CORS.

## Quick start

### 1. Backend

Requirements: JDK 17 or newer, Gradle 8.x (or open the project in IntelliJ / Android Studio), internet access, and `fpocket` for real druggability scoring.

```bash
# Ubuntu: install fpocket so the backend finds it on PATH
sudo apt update && sudo apt install fpocket
which fpocket

# run the backend
./gradlew :backend:bootRun        # or: gradle bootRun inside backend/
```

Check that it is running:

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/api/targets \
     -H "Content-Type: application/json" \
     -d '{"disease_name":"lung cancer"}'
```

Without `fpocket` the backend still starts. Druggability then returns a labelled neutral fallback score (0.3).

### 2. Android app

1. Open the project in Android Studio and let Gradle sync.
2. Copy `.env.example` to `.env` and set `GEMINI_API_KEY` (used only by the AI Assistant chat). **Never commit `.env`.**
3. Run the app on an emulator. It reaches the backend at `http://10.0.2.2:8000`.
4. For a physical phone on the same Wi-Fi, build with your computer's or server's address:
   ```bash
   ./gradlew assembleDebug -PBACKEND_URL=http://<server-ip>:8000
   ```
   and allow that address for cleartext HTTP in `app/src/debug/res/xml/network_security_config.xml`. Release builds allow no cleartext traffic. Use HTTPS for a real deployment.

### 3. Web UI (optional)

```bash
cd frontend
npm install
npm run dev        # http://localhost:3000
```

The web UI currently shows the interface only; it does not call the backend yet.

## REST API

JSON uses `snake_case`. Errors return `{"detail": "..."}` with HTTP 422 (bad input) or 500.

| Method | Path | Body |
|---|---|---|
| GET | `/health` | none |
| POST | `/api/targets` | `{"disease_name", "species", "gene_limit", "centrality_method"}` |
| POST | `/api/druggability` | `{"gene_symbol"}` |
| POST | `/api/crispr` | `{"gene_symbol", "guide_rna", "species", "max_mismatches"}` |
| POST | `/api/analyze` | `{"disease_name", "guide_rna"?, "species", "gene_limit", "centrality_method", "max_mismatches"}` |
| GET | `/api/reports`, `/api/reports/{id}` | history of `/api/analyze` runs (in memory) |

Defaults: `species = "human"`, `gene_limit = 10`, `centrality_method = "degree"`, `max_mismatches = 6`. Supported species include human, mouse, rice, arabidopsis, yeast, zebrafish, fruit fly and E. coli. Centrality methods: `degree`, `betweenness`, `eigenvector`, `closeness`.

### Configuration (environment variables)

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `8000` | backend port |
| `FPOCKET_BINARY` | `fpocket` | path to the fpocket executable if it is not on PATH |
| `NCBI_API_KEY` | empty | optional, raises the NCBI rate limit |
| `RCSB_ORGANISM` | `Homo sapiens` | organism used for the structure search |
| `CORS_ALLOWED_ORIGINS` | `http://localhost:3000,http://localhost:5173` | browser origins allowed to call the API |

## Methods in brief

| Module | Method | Data sources |
|---|---|---|
| 1. Target discovery | Disease → associated genes; weighted protein–protein interaction graph; centrality ranking; the top-scoring gene is the hub | Open Targets Platform, STRING DB |
| 2. Druggability | Best-resolution experimental structure; fpocket finds pockets; the largest pocket's 19 descriptors feed a random-forest regressor (400 trees) | RCSB PDB, fpocket, 113 labelled structures for training |
| 3. CRISPR safety | Forward-strand scan for NGG-PAM sites within the mismatch limit; per-site risk from a mismatch heuristic; safety = ∏(1 − risk) | NCBI RefSeq mRNA |
| 4. Verdict | Transparent threshold rules over the two scores | none |

The Kotlin backend was checked against the Python implementation, scikit-learn and networkx with a set of reference values (`backend/src/test`). Run `gradle test` to repeat the checks.

## Limitations

- **Not validated experimentally.** No result has been confirmed in the lab, and the pipeline has not been benchmarked against known disease targets.
- **The CRISPR risk score is a simple formula** (`0.9 × 0.65^mismatches`), not a trained model, and only the forward strand is scanned. Such results are always reported as using the heuristic.
- **The druggability model is trained on a small dataset** (about 113 structures) and scores only the largest pocket of one structure.
- **Betweenness centrality** uses the STRING confidence score as an edge distance, so stronger interactions count as longer paths. The default method, degree, is not affected.
- **External services** (Open Targets, STRING, RCSB, NCBI) must be reachable. When they are not, the affected step falls back and is labelled.
- Reports are kept in memory on the backend and in the app's local database; there is no multi-user server database.

## Documentation

- `docs/BioMedixAI_SRS_SDD_Merged.pdf`: software requirements and design
- `docs/BioMedixAI_Implementation_Report.pdf`: implementation and testing report

## Security

- Keep API keys in `.env` (ignored by Git). If a key was ever committed or shared, revoke it and create a new one.
- Access codes and secrets must not be stored in plain text.

## Acknowledgements

[Open Targets Platform](https://platform.opentargets.org/), [STRING](https://string-db.org/), [RCSB PDB](https://www.rcsb.org/), [NCBI E-utilities](https://www.ncbi.nlm.nih.gov/books/NBK25501/), [fpocket](https://github.com/Discngine/fpocket), scikit-learn, networkx, Spring Boot, Jetpack Compose.

## Authors and licence

- Author: `<your name>`, B.Tech CSE (Biosciences), Centurion University of Technology and Management
- Guide: `<guide name>`
- Licence: `<choose one, e.g. MIT, and add a LICENSE file>`
