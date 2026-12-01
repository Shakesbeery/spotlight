<div align="center">

# Spotlight (spotlight-nlp)

**High-Throughput Clinical NLP Extraction Library for FDA MAUDE Medical Device Narratives**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](https://opensource.org/licenses/Apache-2.0)
[![Tests](https://img.shields.io/badge/tests-106%20passed-brightgreen.svg)]()
[![Throughput](https://img.shields.io/badge/throughput-%7E150%20rec%2Fsec%2Fcore-orange.svg)]()
[![IMDRF Release](https://img.shields.io/badge/IMDRF-2026%20Harmonized-purple.svg)](https://www.imdrf.org/)

</div>

---

## Overview

The United States FDA **MAUDE** (Manufacturer and User Facility Device Experience) database houses over **26 million** adverse event reports describing medical device malfunctions, patient injuries, and deaths. However, the critical regulatory and clinical intelligence—what went wrong, what physical component broke, which clinical injury occurred, and what emergency surgery was required—is buried within unstructured, noisy free-text narratives contaminated with legal boilerplate and redactions (`(b)(4)`, `(b)(6)`).

**Spotlight** is a production-grade, computationally efficient Python library and CLI engineered to ingest FDA MAUDE narratives and output structured, ground-truth clinical extractions across 5 discrete categories:

1. **Operational Problems**: Device failure modes during active use (*IMDRF Annex A*).
2. **Manufacturing Issues**: Pre-use defects, packaging breaches, and foreign particulate (*IMDRF Annex C*).
3. **Patient Adverse Events**: Physiological injury, tissue damage, hemodynamic collapse, and death (*IMDRF Annex E / MedDRA*).
4. **Clinical Interventions**: Rescue surgeries, bail-out stenting, fragment retrievals, blood transfusions, and prolonged anesthesia (*IMDRF Annex F*).
5. **Other Issues**: Shipping damage, transit delays, off-label usage, and user handling errors.

---

## Key Features

- **Deterministic High-Throughput Engine**:
  - Sub-millisecond preprocessing, boilerplate stripping, greedy non-overlapping span extraction, and negation masking. Average CPU latency of **5–15 ms per record** (~150 records/sec/core).
- **Durable Extraction Store (SQLite)**:
  - Persist, resume, and continually compile extraction findings across millions of records without reprocessing. Supports lossless roundtrip serialization of Pydantic models.
- **Orchestrated Delta Pipeline**:
  - Memory-constant streaming chunk processing with automated SQL anti-joins (`skip_already_extracted`) to query, extract, and save only delta records with zero redundant compute.
- **Granular Regulatory Grounding (IMDRF 2026 & MedDRA)**:
  - Expanded IMDRF Annex A, C, E (100+ health effect terms), and F (30+ clinical intervention terms) registry with exact indexing, fuzzy lexical scoring, and a pure-Python character n-gram TF-IDF cosine semantic fallback (`DenseConceptMatcher`) for paraphrased clinical mentions.
- **Anatomical Component Linkage (IMDRF Annex G)**:
  - Syntactically binds physical device components (e.g. `sheath hub`, `polyaxial tulip collar`, `hemostasis valve junction`) directly to their specific failure predicate.
- **Entity Resolution & Deduplication**:
  - Resolves acronym coreferences (e.g., `coronary artery bypass graft` vs. `CABG`) while preserving multi-aspect physical manifestations that share parent ontology branches.
- **Direct openFDA & Offline MDR Database**:
  - Out-of-the-box support for querying the official openFDA API and syncing historical FDA MDR flat files—including monthly `*Add.zip` and `*Change.zip` follow-up archives—with lossless timestamped edition preservation (`editions/` + `editions_manifest.json`), `D -> E -> N` follow-up narrative ordering, content-hash deduplication, and automatic delta re-extraction when new follow-up narratives arrive.
- **Native Vigipy Integration**:
  - Disproportionality surveillance bridge compiling extractions directly into `vigipy.DataContainer` objects for PRR, ROR, GPS, BCPNN, and multivariable LASSO regressions.
- **Zero Heavyweight Core Dependencies**:
  - Core library runs entirely on pure Python and Pydantic v2—no neural model weights, PyTorch, scikit-learn, or GPU required. Optional ONNX student inference, calibrated ambiguity routing (`HonestRouter`), and distillation/ML utilities are strictly decoupled via lazy imports and optional extras.

---

## Installation

### From Source or Git Repository
```bash
git clone https://github.com/Shakesbeery/spotlight.git
cd spotlight
pip install .
```

### For Development & Testing
```bash
pip install -e ".[dev]"
```

### Optional Extras (Student ONNX Inference, ML Training, Semantic Embeddings, LLM Fallback, Vigipy)
```bash
pip install -e ".[student]"   # Quantized INT8 ONNX student inference (onnxruntime, transformers, numpy)
pip install -e ".[ml]"        # Full distillation, training, and evaluation stack (torch, scikit-learn, ...)
pip install -e ".[semantic]"  # FastEmbed dense vector ontology matching
pip install -e ".[llm]"       # External OpenAI/Ollama SLM fallback client
pip install -e ".[vigipy]"    # Vigipy disproportionality surveillance integration
```

---

## Quickstart (Python API)

### 1. One-Liner Narrative Extraction
```python
import spotlight

narrative = (
    "During laparoscopic colectomy, the surgical stapler misfired across the mesenteric vessels "
    "and demonstrated complete failure to cut. The jammed jaw caused severe tissue laceration and "
    "acute hemorrhage. The surgical team performed an emergent exploratory laparotomy to achieve "
    "hemostasis. The patient received a blood transfusion of 2 units of PRBC and required prolonged anesthesia time."
)

result = spotlight.extract(narrative, brand_name="Articulating Stapler")

# Access structured operational problems
for problem in result.operational_problems:
    print(f"[{problem.id}] {problem.verbatim_span} | Component: {problem.affected_component}")
    for term in problem.normalized_terms:
        print(f"     -> IMDRF Annex A: {term.code} ({term.preferred_term})")

# Access adverse events
for ae in result.adverse_events:
    print(f"[{ae.id}] {ae.verbatim_span}")
    for term in ae.normalized_terms:
        print(f"     -> IMDRF Annex E: {term.code} ({term.preferred_term})")

# Access clinical rescue interventions
for intv in result.clinical_interventions:
    print(f"[{intv.id}] {intv.verbatim_span} (Triggered by: {intv.triggered_by})")
    for term in intv.normalized_terms:
        print(f"     -> IMDRF Annex F: {term.code} ({term.preferred_term})")
```

### 2. Batch Processing with High Throughput
```python
import spotlight

narratives = [
    "Prior to surgery, visible dark particulate matter was identified adhering to the implant.",
    "During PCI, the balloon burst under 14 atm causing acute coronary dissection. Emergency covered stent placed.",
    "Catheter shaft fractured during advancement. Snare catheter retrieval performed to extract fragment.",
    "Routine infusion completed with no patient injury and no adverse events.",
]

# Processes records sequentially or concurrently
results = spotlight.extract_batch(narratives)

for i, res in enumerate(results, 1):
    print(f"Report {i}: Processed in {res.processing_time_ms:.2f} ms via {res.execution_path.value}")
### 3. Disproportionality Surveillance with Vigipy
Spotlight natively bridges into [Vigipy](https://github.com/Shakesbeery/vigipy) (v3.0+) for multi-device signal detection:

```python
import spotlight
from spotlight import to_vigipy_df, to_vigipy_container, run_disproportionality_scan
import vigipy

# 1. Process batch of device records
outputs = spotlight.extract_batch(records)

# 2. Convert to transaction DataFrame or typed DataContainer
df = to_vigipy_df(outputs, product_key="brand_name", target_level="code_term")
container = to_vigipy_container(outputs, product_key="brand_name", margin_threshold=1)

# 3. One-line disproportionality scan across frequentist & Bayesian algorithms
results = run_disproportionality_scan(outputs, methods=["prr", "ror", "bcpnn", "gps"])

print("PRR Signals:", results["prr"].num_signals)
print("ROR Signals:", results["ror"].num_signals)

# 4. Multivariable LASSO Analysis with Sparse Binary Matrices
binary_container = to_vigipy_container(outputs, binary=True, sparse=True)
lasso_res = vigipy.lasso(binary_container, min_events=1, relaxed=True)
print(lasso_res.all_signals[["Product", "Adverse Event", "Count", "aROR", "CI Lower", "CI Upper"]])
```

### 4. Fetching Real-World Data from openFDA
```python
from spotlight import MAUDEDataFetcher, SpotlightExtractor

fetcher = MAUDEDataFetcher(data_dir="data")

# Queries live openFDA Device Event API
records = fetcher.fetch_openfda_records(
    limit=10,
    event_type="Injury",
    query='(mdr_text.text:"perforation" OR mdr_text.text:"dissection")'
)

extractor = SpotlightExtractor()
outputs = extractor.process_batch(records)

print(f"Successfully processed {len(outputs)} real FDA records.")
```

### 5. Managing Direct FDA MAUDE Flat Files Database (`mdr_database`)
If you require the entire historical MDR dataset, follow-up narratives, or large multi-year cohorts beyond the 25k openFDA API ceiling:

```python
import spotlight
from spotlight import MDRDatabase, MDRDownloader, init_mdr_database

# 1. Initialize or sync local database directly from FDA ftparea
# Automatically resolves historical/annual archives PLUS monthly *Add.zip and *Change.zip
# follow-up deltas in chronological order (base -> Add -> Change), and archives every
# downloaded ZIP edition under <download_dir>/editions/<timestamp>/ with editions_manifest.json
# so older FDA editions are never lost when FDA overwrites live files.
db = init_mdr_database(
    db_path="data/maude.db",
    years=[2024, 2025],      # or "recent", or "all"
    sync=True,               # Downloads, archives editions, extracts ZIPs, and ingests
    include_updates=True,    # Includes mdrfoiAdd/Change, deviceAdd/Change, foitextAdd/Change
    preserve_editions=True,  # Saves timestamped ZIP snapshots + SHA-256 manifest
)

# 2. Check database statistics and ingested edition history
stats = db.stats()
print(f"Total Master Reports: {stats['master_reports']:,}")
print(f"Total Device Records: {stats['device_records']:,}")
print(f"Synced Editions:      {len(db.get_sync_history()):,}")

# 3. Inspect individual follow-up narratives & historical revisions for a report
# Ordered chronologically: Description (D) -> Manufacturer Evaluation (E) -> Additional Narrative (N)
narratives = db.get_narratives("12345678", latest_edition_only=False)
for n in narratives:
    print(f"[{n['text_type_code']}] key={n['mdr_text_key']} followup={n['is_followup']} src={n['source_file']} edition={n['edition_date']}")

# 4. Stream millions of joined records in constant memory (<100MB RAM)
# Tip: event_type=None (or "all") returns all event types (Malfunctions, Injuries, Deaths)
for record in db.stream_records(product_code="GAG", event_type=None, limit=1000):
    output = spotlight.extract(record)

# 5. Orchestrate an automated Query -> Extract -> Save delta pipeline
# Automatically anti-joins against previously saved extractions AND detects when a
# previously extracted report receives new follow-up narratives from foitextAdd/foitextChange!
run_stats = db.orchestrate_pipeline(
    product_code="GAG",
    event_type=None,              # Processes all event types
    chunk_size=500,               # Streams & commits in memory-constant 500-record batches
    skip_already_extracted=True,  # Re-extracts only new reports or reports with new follow-ups
)
print(f"Newly Extracted: {run_stats.newly_extracted:,} | Saved: {run_stats.total_findings_saved:,}")

# 6. Compile stored results directly into Vigipy for disproportionality scanning
vdf = db.to_vigipy_df(product_code="GAG", target_level="code_term")
container = db.to_vigipy_container(product_code="GAG", binary=True)
```

### 6. Isolated Multi-Project Workspaces (`SpotlightProject`)
For real-world postmarket research, researchers typically work on multiple clinical studies, indications, or device classes concurrently (e.g. coronary stents vs. surgical staplers). `SpotlightProject` provides isolated project workspaces that share a central, read-only raw MDR database while maintaining completely separate extraction stores, manifests, delta tracking, and exports.

#### Workspace Structure
```
projects/
└── surgical_staplers/
    ├── project.json      # Metadata manifest, config, and audit trail of pipeline runs
    ├── extractions.db    # Isolated durable extraction store (<50MB)
    └── exports/          # Project-specific Parquet/CSV Vigipy datasets
```

#### Python API & Live Session Guardrails
```python
import spotlight
from spotlight import SpotlightProject, ProjectMismatchError, ProjectActiveConflictError

# 1. Initialize or open an isolated project workspace
with SpotlightProject("surgical_staplers", raw_db="data/maude.db", description="Endocutter failure study") as proj:
    print(f"Active Project: {proj.name} ({proj.project_dir})")

    # 2. Run a project-scoped delta pipeline
    # Queries shared raw MDR database and anti-joins strictly against THIS project's extractions
    stats = proj.orchestrate_pipeline(
        product_code="GAG",
        event_type=None,
        skip_already_extracted=True,  # Only processes delta records not yet in this project
    )
    print(f"Newly Extracted: {stats.newly_extracted:,} | Findings Saved: {stats.total_findings_saved:,}")

    # 3. Compile project findings directly to Vigipy
    vdf = proj.to_vigipy_df(target_level="code_term")
    container = proj.to_vigipy_container(binary=True)
    export_path = proj.export_vigipy_dataset("staplers.parquet")

    # 4. Lookup raw MDR metadata on demand from any extracted finding
    meta = proj.get_raw_metadata("12345678")
    print(f"Manufacturer: {meta['manufacturer_name']} | Event: {meta['event_type']}")

# Contamination Guard in live interactive sessions (e.g. Jupyter):
p_balloons = SpotlightProject("balloon_catheters")
p_staplers = SpotlightProject("surgical_staplers")

# Extractions are automatically tagged with the active project:
stapler_findings = spotlight.extract("Stapler misfired during resection.")

# Attempting to save findings tagged for 'surgical_staplers' into 'balloon_catheters' raises:
# ProjectMismatchError: Cross-project contamination prevented! Report belongs to 'surgical_staplers', but active project is 'balloon_catheters'.
try:
    p_balloons.save_extractions([stapler_findings])
except ProjectMismatchError as e:
    print("Contamination prevented!")
```

### 7. Optional Device & Manufacturer Registry Linker (`device_registry`)

#### The Challenge: Why Associating MAUDE Reports to Official Registries is Non-Trivial
Associating raw adverse event reports with an officially registered medical device and legal manufacturer in FDA MAUDE is complicated by the structure of historical postmarket surveillance:
1. **Unstructured Brand Mentions**: In raw MDR files (`DEVICE.txt`), the `BRAND_NAME`, `GENERIC_NAME`, and `MANUFACTURER_D_NAME` columns are free-form text entered by reporters. These frequently contain colloquial abbreviations, misspellings, trade model rebrandings, or omissions.
2. **Voluntary vs. Mandatory Reporting**: MedWatch 3500 voluntary reports (filed by physicians, biomedical engineers, or patients) and 3500A user facility reports (filed by hospitals) rarely contain premarket clearance numbers (`PMA_PMN_NUM`).
3. **Corporate Entity vs. Legal Establishment Disconnect**: The brand-level manufacturer listed on a report often corresponds to a commercial subsidiary, sales distributor, or parent holding corporation rather than the legal firm registered with the FDA under 21 CFR Part 807.

#### The Solution: The 3 Affirmative Regulatory Keys
While text-only brand matching is ambiguous, manufacturer-submitted adverse events (which comprise over 90% of modern MAUDE reports) carry statutory, deterministic identifiers:
- **Affirmative Key 1: UDI-DI (AccessGUDID Barcode DI)**: Under 21 CFR Part 830, devices carry a Global Unique Device Identifier. The Device Identifier (`UDI-DI`) barcode is a 1-to-1 deterministic foreign key into the FDA AccessGUDID database, identifying the exact catalog number, model, version, and legal labeler DUNS / FEI numbers.
- **Affirmative Key 2: Premarket Clearance / Approval Number (`PMA_PMN_NUM`)**: 510(k) (`K######`), PMA (`P######`), De Novo (`DEN######`), or HDE (`H######`) numbers map 1-to-1 to FDA premarket registries, establishing the legal applicant firm and cleared proprietary trade name.
- **Affirmative Key 3: 21 CFR § 803.52 3-Segment Manufacturer Report Number (`REPORT_NUMBER`)**: FDA federal reporting regulations require all manufacturer-submitted reports to adhere to the strict 3-segment format:
  $$\text{REPORT\_NUMBER} = [\text{Registration/FEI Number}] - [\text{4-Digit Year}] - [\text{Sequence Number}]$$
  The 7-to-10 digit prefix is the manufacturer's official FDA Establishment Registration Number / FEI in the FDA Registration and Listing System (RLS).

Spotlight implements a **4-tier waterfall resolution engine** (`DeviceRegistryLinker`) that leverages these affirmative regulatory keys before falling back to constrained heuristics:

```mermaid
flowchart TD
    Start["Raw MDR Report"] --> Step1{"Tier 1: UDI-DI present?"}
    Step1 -- Yes --> GUDID["Tier 1: AccessGUDID Barcode Match<br/>(100% Deterministic: Model + Labeler DUNS/FEI)"]
    Step1 -- No --> Step2{"Tier 2: Premarket Number present?<br/>(K######, P######, DEN######)"}
    
    Step2 -- Yes --> Premarket["Tier 2: FDA 510(k) / PMA Registry<br/>(100% Deterministic: Cleared Applicant + Trade Name)"]
    Step2 -- No --> Step3{"Tier 3: Manufacturer Report Number?<br/>(21 CFR § 803.52 3-segment syntax)"}
    
    Step3 -- Yes --> RegEst["Tier 3: FDA Establishment Registration (RLS)<br/>(100% Deterministic: Firm Name + Address + FEI)"]
    Step3 -- No --> Step4["Tier 4: Product Code Constrained Fallback<br/>(Token similarity against listed devices)"]
    Step4 -- Match >= 0.40 --> ListedDev["Probabilistic Listing Resolution"]
    Step4 -- No Match --> Unres["Unresolved"]
```

#### Waterfall Resolution Tiers

| Tier | Resolution Method | Primary Regulatory Key | Deterministic / Affirmative? | Confidence Score | Entity Resolved |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Tier 1** | AccessGUDID Barcode | `UDI-DI` (GTIN / HIBC) | **Yes** (`True`) | **`1.00`** | Exact Model, Catalog No., Labeler DUNS & FEI |
| **Tier 2** | Premarket Registry | `PMA_PMN_NUM` (`K#`, `P#`, `DEN#`) | **Yes** (`True`) | **`1.00`** | Cleared Trade Name, Applicant Firm & Decision Date |
| **Tier 3** | Establishment RLS | `REPORT_NUMBER` (§ 803.52 Prefix) | **Yes** (`True`) | **`1.00`** | Registered Manufacturing Facility, FEI & Address |
| **Tier 4** | Listing Heuristic | `product_code` + Word Tokens | No (`False`) | `0.40` – `0.95` | Closest FDA Listed Proprietary Name & Firm |
| **Unresolved** | No Match Found | None | No (`False`) | `0.00` | Safely returned without hallucinated entities |

#### Completely Optional & Zero Forced Overhead
- **Pure Standard Library + Pydantic**: No heavy external dependencies or external web requests are required.
- **Embedded & Persistent Modes**: Runs fully in-memory (`DeviceRegistryLinker()`) or against a persistent local SQLite file (`DeviceRegistryLinker("data/registry.db")`).
- **Instant Offline Evaluation**: Call `linker.seed_mock_registry()` to instantly pre-seed major FDA registrations across interventional cardiology, surgical devices, and orthopedics for fast local prototyping and testing without downloading gigabytes of FDA bulk tables.
- **Official FDA Master Ingestion**: For full offline coverage, ingest official FDA FOIA flat files via:
  - `linker.ingest_establishment_file("foirl/establishment.txt")`
  - `linker.ingest_pmn_file("pmn96cur.txt")`
  - `linker.ingest_pma_file("pma.txt")`
  - `linker.ingest_gudid_file("device.txt")`
- **Non-Destructive Database Linking**: `linker.link_mdr_database(mdr_db)` writes resolution results into a separate `report_registry_links` table in your MDR database, keeping raw FDA flat file tables completely untouched.

#### Python Usage
```python
from spotlight import DeviceRegistryLinker, MatchTier, MDRDatabase

# 1. Initialize linker (runs in-memory or on persistent SQLite)
linker = DeviceRegistryLinker()
linker.seed_mock_registry()  # Or ingest official FDA flat files

# 2. Resolve a report carrying a UDI-DI (Tier 1: Deterministic)
res1 = linker.resolve_report(
    mdr_report_key="R-100",
    udi_di="00884521034812",
    brand_name="Endocutter 60",
)
print(res1.match_tier)          # MatchTier.TIER_1_UDI
print(res1.is_affirmative)      # True
print(res1.confidence_score)    # 1.0
print(res1.manufacturer.name)   # "Ethicon Endo-Surgery, LLC"
print(res1.device.listing_number) # "D201452"

# 3. Resolve a report carrying a 510(k) or PMA clearance number (Tier 2: Deterministic)
res2 = linker.resolve_report(
    mdr_report_key="R-200",
    pma_pmn_num="P160002",
    brand_name="Coronary Stent",
)
print(res2.match_tier)          # MatchTier.TIER_2_PREMARKET
print(res2.is_affirmative)      # True
print(res2.manufacturer.name)   # "Medtronic Vascular"
print(res2.device.proprietary_name) # "Resolute Onyx Zotarolimus-Eluting Coronary Stent System"

# 4. Resolve a report via 21 CFR § 803.52 Report Number (Tier 3: Deterministic)
res3 = linker.resolve_report(
    mdr_report_key="R-300",
    report_number="2183427-2024-00192",  # 2183427 is Medtronic Vascular FEI/Registration No.
)
print(res3.match_tier)          # MatchTier.TIER_3_REPORT_NUMBER
print(res3.is_affirmative)      # True
print(res3.manufacturer.name)   # "Medtronic Vascular"
print(res3.notes)               # "Affirmatively matched FDA Establishment Registration Number 2183427..."

# 5. Resolve on demand from a raw metadata dictionary
meta = db.get_metadata("R-100")
res = linker.resolve_from_metadata(meta)

# 6. Non-destructively batch link an entire MDR database
# Annotates the database by populating the 'report_registry_links' table
stats = linker.link_mdr_database(db, verbose=True)
print(f"Affirmative matches: {stats['affirmative_matches']:,} / {stats['total_records_analyzed']:,}")
```

---

## Command-Line Interface (CLI)

Spotlight includes a complete CLI:

### Analyze a Single Narrative
```bash
spotlight extract "During catheterization, the balloon burst under pressure causing arterial dissection."
```

### Output JSON to stdout or file
```bash
spotlight extract "Balloon burst under pressure." --json
```

### Batch Ingest a File of Records
```bash
spotlight batch input_records.json -o extracted_findings.json
```

### Fetch Live FDA Reports from openFDA API
```bash
spotlight fetch --limit 20 --event-type Malfunction -o live_malfunctions.json
```

### Manage Offline FDA MDR Flat Files Database & Durable Pipeline
```bash
# Download and ingest recent years + monthly Add/Change follow-up deltas into SQLite
# (Automatically preserves timestamped ZIP editions under data/mdr_downloads/editions/)
spotlight mdr sync --years 2024,2025 --db data/maude.db

# List all archived FDA ZIP editions on disk and ingested edition history with SHA-256 hashes
spotlight mdr editions --db data/maude.db --download-dir data/mdr_downloads

# Inspect database contents and durable extraction store statistics
spotlight mdr stats --db data/maude.db

# Query records directly (with optional delta filter; includes reports with new follow-ups)
spotlight mdr query --product-code GAG --limit 10 --db data/maude.db
spotlight mdr query --product-code GAG --unextracted-only --db data/maude.db

# Orchestrate streaming extraction & save to durable store (automatically re-extracts new follow-ups)
spotlight mdr extract --product-code GAG --event-type all --db data/maude.db
```

### Manage Isolated Project Workspaces (`spotlight project`)
```bash
# 1. Create a new study project workspace (links to shared raw database)
spotlight project create surgical_staplers --raw-db data/maude.db --desc "Endocutter safety study"

# 2. List all active project workspaces on disk
spotlight project list

# 3. Run streaming extraction pipeline strictly scoped to the project
# Queries data/maude.db and anti-joins against projects/surgical_staplers/extractions.db
spotlight project extract surgical_staplers --product-code GAG

# 4. View project statistics and extracted finding breakdown
spotlight project stats surgical_staplers

# 5. Export compiled project findings to CSV or Parquet for Vigipy
spotlight project export surgical_staplers -o staplers_vigipy.csv
```

### Resolve Device & Manufacturer Registrations (`spotlight registry`)
```bash
# 1. View registered reference statistics (in-memory or SQLite)
spotlight registry stats --seed

# 2. Test waterfall resolution for a specific report or clearance number
spotlight registry resolve --seed --udi-di 00884521034812 --brand "Endocutter 60"
spotlight registry resolve --seed --pma-pmn P160002 --json
spotlight registry resolve --seed --report-num "2183427-2024-00192"

# 3. Non-destructively annotate an MDR database with official registration matches
spotlight registry link --db data/maude.db --seed
```

### Check Installed Version
```bash
spotlight version
```

---

## Architecture

```
                  ┌──────────────────────────────────────────────┐
                  │          Raw FDA MAUDE Narrative             │
                  └──────────────────────┬───────────────────────┘
                                         │
                                         ▼
                  ┌──────────────────────────────────────────────┐
                  │          Stage 1: Preprocessor               │
                  │  • Strip CFR 803 & manufacturer disclaimers  │
                  │  • Remove (b)(4) & (b)(6) redaction tokens   │
                  │  • Segment clauses & tag temporal timing     │
                  │  • Filter negated clinical contexts          │
                  └──────────────────────┬───────────────────────┘
                                         │
                                         ▼
                  ┌──────────────────────────────────────────────┐
                  │    Stage 2: Deterministic Span Triage        │
                  │  • Greedy longest-match span extraction      │
                  │  • Sub-millisecond CPU execution (~10ms)     │
                  │  • Classify failure & event candidate spans  │
                  └──────────────────────┬───────────────────────┘
                                         │
                                         ▼
                  ┌──────────────────────────────────────────────┐
                  │    Stage 3: IMDRF & MedDRA Grounding         │
                  │  • Annex A (Device Operational Problems)     │
                  │  • Annex C (Pre-Use / Manufacturing Issues)  │
                  │  • Annex E (Patient Adverse Events)          │
                  │  • Annex F (Clinical Rescue Interventions)   │
                  └──────────────────────┬───────────────────────┘
                                         │
                                         ▼
                  ┌──────────────────────────────────────────────┐
                  │    Stage 4: Component Linker & Deduplication │
                  │  • Syntactically bind physical components    │
                  │  • Resolve acronym coreferences (CABG)       │
                  │  • Attribute interventions to adverse events │
                  └──────────────────────┬───────────────────────┘
                                         │
                                         ▼
                  ┌──────────────────────────────────────────────┐
                  │   Stage 5: Output & Persistence Layer        │
                  │  • Typed Pydantic MAUDEExtractionOutput      │
                  │  • Durable Extraction Store (SQLite WAL)     │
                  │  • Direct Vigipy Disproportionality Bridge   │
                  └──────────────────────────────────────────────┘
```

---

## Regulatory Ontology Grounding Reference

Spotlight maps free-text clinical and engineering mentions directly into the latest **2026 IMDRF Harmonized Adverse Event Terminology**:

| Category | Example Mentions | IMDRF Code | Preferred Term |
| :--- | :--- | :--- | :--- |
| **Operational Problem** | `"hub was fractured"`, `"collar broke"` | **`A040101`** | Fracture |
| **Operational Problem** | `"hub cracked"`, `"hairline crack"` | **`A0404`** | Crack |
| **Operational Problem** | `"balloon burst under pressure"` | **`A0414`** | Material Split, Cut or Torn |
| **Operational Problem** | `"detached into epidural space"` | **`A0501`** | Detachment of Device or Device Component |
| **Operational Problem** | `"stent dislodged from balloon"` | **`A051201`** | Device Dislodged or Dislocated |
| **Operational Problem** | `"misfired across vessels"` | **`A050502`** | Misfire |
| **Operational Problem** | `"failure to cut"` | **`A050702`** | Failure to Cut |
| **Operational Problem** | `"stapler jammed"` | **`A0506`** | Mechanical Jam |
| **Manufacturing Issue** | `"visible dark particulate matter"` | **`C1901`** | Foreign Material / Particulate |
| **Manufacturing Issue** | `"crack in inner sterile barrier tray"` | **`C0202`** | Seal Integrity / Sterile Barrier Compromised |
| **Manufacturing Issue** | `"sealing cap was loose"` | **`C0102`** | Loose / Disassembled Component |
| **Adverse Event** | `"mesenteric tissue laceration"` | **`E2101`** | Tissue Laceration |
| **Adverse Event** | `"unintended dural tear"` | **`E2103`** | Tissue / Dural Tear |
| **Adverse Event** | `"vessel perforation"` | **`E2114`** | Perforation |
| **Adverse Event** | `"acute hemorrhage"`, `"severe bleeding"` | **`E0506`** | Hemorrhage / Bleeding |
| **Adverse Event** | `"sudden hemodynamic instability"` | **`E0401`** | Hypotension / Shock / Hemodynamic Instability |
| **Adverse Event** | `"acute coronary dissection"` | **`E2401`** | Vascular Dissection |
| **Clinical Intervention**| `"snare catheter retrieval of fragment"`| **`F1903`** | Device Explantation / Fragment Retrieval |
| **Clinical Intervention**| `"coronary artery bypass graft (CABG)"` | **`F1901`** | Surgical Revision / Revascularization |
| **Clinical Intervention**| `"emergency exploratory laparotomy"` | **`F19`** | Surgical Intervention |
| **Clinical Intervention**| `"emergency covered stent"` | **`F1905`** | Rescue / Bailout Percutaneous Stenting |
| **Clinical Intervention**| `"transfusion of 2 units of PRBC"` | **`F2302`** | Blood Product Transfusion |
| **Clinical Intervention**| `"prolonged anesthesia time"` | **`F1908`** | Prolonged Surgery / Extended Procedure |
| **Clinical Intervention**| `"fluid resuscitation & vasopressors"` | **`F2301`** | Pharmacological / Medical Support |

---

## Verification & Benchmarks

The entire test suite can be run via `pytest`:

```bash
pytest tests/ -v
```

### Benchmark Summary (Single CPU Core)
- **Fast-Path Latency**: **5.8 ms – 19.4 ms** per narrative.
- **Throughput**: **100 – 150 records / second / core**.
- **Memory Overhead**: < 150 MB peak resident set size.
- **Test Suite**: **101 passing tests** (plus 1 optional local-ONNX integration test) covering preprocessing, token triage, component linkage, acronym reconciliation, expanded IMDRF ontology and subword semantic grounding, calibrated narrative pooling, `HonestRouter` safety gates, mocked student ONNX routing, hierarchical attention architecture, openFDA fetching, MDR database delta ingestion, durable extraction store, metadata lookups, project workspace isolation, device registry waterfall resolution, Vigipy bridge, and CLI commands.

---

## Experimental & Research Modules (Distilled Student Models, Routing & Teacher Distillation)

> [!NOTE]
> The core Spotlight extraction pipeline is 100% deterministic and runs locally on CPU with zero neural model weights or cloud API calls. The modules below are optional extensions loaded lazily under `spotlight.experimental` and `scripts/distillation/`.

### 1. Optional Distilled INT8 ONNX Student Inference & Calibrated Routing
`MAUDEExtractionPipeline` optionally accepts a locally exported quantized INT8 ONNX sequence classifier (`DeBERTa-v3 Small`, `DistilBERT`, or `PubMedBERT`) paired with `HonestRouter` three-zone ambiguity routing:

```python
from spotlight import MAUDEExtractionPipeline

pipeline = MAUDEExtractionPipeline(
    student_model_path="path/to/deberta_int8.onnx",
    student_tokenizer_name="microsoft/deberta-v3-small",
    gemma4_endpoint="http://127.0.0.1:11434/api/chat",
    use_mock_slm=False,
)
output = pipeline.process_narrative("During PCI, the catheter fractured causing acute arterial hemorrhage.")
```

- **Three-Zone Routing (`spotlight.experimental.honest_router.HonestRouter`)**: High-confidence predictions and clear benign narratives resolve autonomously on CPU (~11–13 ms), while borderline adverse-event probabilities (`0.35 <= P(AE) < 0.85`), tight class margins, or ungrounded clinical risk sentinels escalate to the SLM fallback.
- **Calibrated Narrative Pooling (`spotlight.experimental.production_evaluator.CalibratedNarrativePooler`)**: Aggregates clause probability distributions into report-level alerts via single-clause high-confidence rules, margin discrimination, multi-clause consensus, and explicit negation boilerplate guards.

### 2. Distilled Student Benchmark Summary (34K Gold Ground Truth, 6,747 Held-Out Narratives)
Evaluated on 4 CPU threads (dynamic INT8 ONNX) trained for 10 epochs with class-balanced focal loss against local Gemma 4 12B ground truth:

| Metric | DeBERTa-v3 Small (INT8) | DistilBERT (INT8) |
| :--- | :---: | :---: |
| **Raw Narrative AE Recall** | **89.70%** (1,446 / 1,612) | 85.98% (1,386 / 1,612) |
| **Narrative Problem Recall** | **91.11%** (3,145 / 3,452) | 89.48% (3,089 / 3,452) |
| **Calibrated Pooling AE Recall** | **81.20%** | 74.57% |
| **Calibrated Pooling AE Precision** | 77.18% | **80.29%** |
| **Calibrated False Escalation Rate** | 7.54% | **5.74%** |
| **IMDRF Annex Concordance** | 83.14% | **85.00%** |
| **CPU P50 / P95 Latency (4 Threads)** | 12.70 ms / 14.03 ms | **11.34 ms / 12.35 ms** |
| **INT8 ONNX Footprint** | 258.87 MB | **185.75 MB** |

### 3. Additional Experimental Modules & Scripts
- **Hierarchical Cross-Clause Attention (`spotlight.experimental.hierarchical_transformer`)**: Two-tier clause encoder + document-level `TransformerEncoder` with learned attention pooling for whole-narrative negation scope modeling.
- **GLiNER2 Multi-Task Extraction (`spotlight.experimental.gliner2_solution`)**: Optional zero-shot and LoRA fine-tuned span extraction + classification wrapper.
- **Dense Embedding Matcher (`spotlight.experimental.semantic_matcher`)**: Optional FastEmbed vector index over IMDRF Annexes A, C, E, and F.
- **Distillation & Audit Scripts (`scripts/distillation/`)**:
  - `expand_and_retrain_34k.py`: End-to-end openFDA stratified harvesting, Gemma 4 12B distillation via Ollama, 10-epoch student retraining, INT8 ONNX export, and held-out benchmarking.
  - `distill_ground_truth_12b.py` & `mine_hard_negatives.py`: Standalone ground-truth distillation and hard-negative disclaimer mining.
  - `run_production_evaluation.py`: Standalone ONNX report-level vigilance scorecard evaluator.
  - `train_gliner2_benchmark.py`: GLiNER2 zero-shot and LoRA fine-tuning benchmark.
  - `audit_medgemma_vs_gemma4.py`: Head-to-head teacher audit comparing Gemma 4 and MedGemma models across complex adverse events, pure mechanical failures, and negated disclaimers.

### 4. Edge SLM Fallback Interface (`spotlight.llm_fallback.Gemma4FallbackEngine`)
- Interfaces with an external OpenAI-compatible or Ollama inference endpoint hosting open-weight models (such as Gemma 4 or MedGemma).
- If no endpoint URL is specified, this engine uses a deterministic testing mock and never makes network requests or downloads weights.

---

## Open Source License & Compliance Review

- **Library License**: Distributed under the permissive **Apache License, Version 2.0** (`LICENSE`). Free for both commercial and academic integration.
- **Dependencies**: All core dependencies (`pydantic`, `pytest`, `pluggy`, etc.) use permissive OSI-approved licenses (MIT, BSD-3, PSF). There are **zero GPL / AGPL copyleft dependencies**.
- **Public Domain Data**:
  - FDA MAUDE data and openFDA APIs are works of the United States Government under 17 U.S.C. § 105 and reside in the public domain.
  - IMDRF adverse event terminologies are harmonized international regulatory standards published freely for post-market surveillance.

---

## Contributing

Contributions are welcome! Please feel free to open an issue or submit a pull request on GitHub.

```bash
git checkout -b feature/my-feature
pytest tests/ -v
git commit -m "Add feature"
```
