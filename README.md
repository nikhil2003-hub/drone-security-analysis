# Drone Security Analyst Agent

An intelligent AI-powered security monitoring system that analyzes drone video feeds in real time (or from recorded footage) to detect threats, identify objects, and generate actionable security alerts. The system uses **Qwen2-VL-2B-Instruct** for scene understanding, hybrid spatial-temporal memory (**SQLite + ChromaDB**), pure-Python **BM25 + vector RRF** retrieval, and **Qwen2.5-1.5B-Instruct** (with deterministic retrieval and embedding-similarity fallbacks) for contextual threat validation and natural-language Q&A.

> [!IMPORTANT]
> **Project Deliverables:**
> - 📄 **[Detailed Project Report (PDF)](assets/Project%20Report1.pdf)**: Detailed report covering design decisions, model selections, database schemas, prompt engineering, and verified results.
> - 📂 **All diagrams and screenshots** are available under the [`assets/`](assets) directory.

---

## System Overview

Below are the detailed system architecture and frame processing pipeline diagrams.

### System Architecture
<img src="assets/diagrams/System%20Architecture%20Diagram.png" width="800" alt="System Architecture Diagram">

### Frame Processing Pipeline
<img src="assets/diagrams/Frame%20Processing%20Pipeline%20Flowchart.png" width="800" alt="Frame Processing Pipeline Flowchart">

---

## Key Features

- **Real-Time Frame Processing**: Thread-safe OpenCV video streaming and frame extraction with MPEG-aware full-decode sampling and garbage-frame filtering (`_is_valid_frame`).
- **Intelligent Scene Description**: Generates semantic descriptions, object category tags, and activity classifications using `Qwen/Qwen2-VL-2B-Instruct` with automatic low-light LAB CLAHE enhancement.
- **Hybrid Alerting System**: Supports LLM-driven scene evaluation (`Qwen/Qwen2.5-1.5B-Instruct` when loaded) with `all-MiniLM-L6-v2` embedding-similarity fallback (`cosine similarity > 0.50`) plus contextual checks for repeat vehicle/person visits and sustained dwell time.
- **Spatial-Temporal Memory**: Stores structured frame and alert metadata in SQLite for temporal/location/object queries and semantic embeddings in ChromaDB (`all-MiniLM-L6-v2`).
- **Natural Language Q&A**: Ask the custom Python `SecurityAnalystAgent` questions such as *"How many vehicles detected?"* or *"What about the blue truck?"* and receive answers backed by Hybrid BM25 + ChromaDB vector search (Reciprocal Rank Fusion, `k=60`), with automatic retrieval-based synthesis when the Q&A LLM is unavailable.
- **Interactive Dashboard**: A 6-tab Streamlit UI (**Dashboard**, **Frames**, **Alerts**, **Query**, **Q&A**, **Summary Report**) providing metrics, alert timelines with JPEG frame proof, SQLite filtering, cited Q&A, and shift summary exports.
- **CPU & Offline Resilience**: Automatically falls back from CUDA to CPU when no GPU is present (`vlm_processor.py` and `agent.py`), and runs completely offline via `HF_HUB_OFFLINE=1` once models are cached.

---

## Architecture

### Component Map

| Component | File | Responsibility |
| :--- | :--- | :--- |
| Video Reader | [`src/video_stream.py`](src/video_stream.py) | Thread-safe OpenCV stream (`VideoStreamProcessor`, `LocalVideoProcessor`, `RTSPStreamProcessor`); MPEG-aware full-decode sampling |
| VLM Processor | [`src/vlm_processor.py`](src/vlm_processor.py) | `Qwen2-VL-2B-Instruct`; structured JSON output; low-light LAB CLAHE image enhancement |
| Frame Description | [`src/frame_description.py`](src/frame_description.py) | Bridge from raw OpenCV frames to `FrameDescription` via VLM |
| Frame Indexer | [`src/frame_indexer.py`](src/frame_indexer.py) | SQLite + ChromaDB (`all-MiniLM-L6-v2`) persistence and query layer |
| Alert Engine | [`src/alert_engine.py`](src/alert_engine.py) | LLM-primary + embedding-similarity fallback (`> 0.50`) + contextual `repeat_visit` / `long_dwell` checks |
| BM25 Searcher | [`src/bm25.py`](src/bm25.py) | Pure-Python BM25 keyword scorer over indexed frame metadata |
| Security Agent | [`src/agent.py`](src/agent.py) | Custom Python orchestrator (`SecurityAnalystAgent`); BM25 + ChromaDB RRF hybrid search; Q&A and shift reports |
| Live Pipeline | [`src/live_pipeline.py`](src/live_pipeline.py) | End-to-end video-to-JSON orchestrator with JPEG frame proof export and `--append` merging |
| Dashboard | [`src/dashboard.py`](src/dashboard.py) | 6-tab Streamlit UI: Dashboard, Frames, Alerts, Query, Q&A, Summary Report |
| Config | [`src/config.py`](src/config.py) | All tuneable parameters as frozen dataclasses |
| Prompts | [`prompts/`](prompts) | Centralized prompt templates (`vlm_analysis.py`, `alert_decision.py`, `alert_enrichment.py`, `agent_qa.py`) |

### Database Schema

```sql
-- Frames table: one row per analyzed video frame
CREATE TABLE frames (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_id      INTEGER UNIQUE NOT NULL,
    timestamp     TEXT NOT NULL,         -- ISO-8601
    location      TEXT NOT NULL,
    description   TEXT NOT NULL,         -- VLM-generated
    objects       TEXT NOT NULL,         -- JSON array
    activity_type TEXT NOT NULL,         -- vehicle | person | vehicle+person | empty
    threat_score  INTEGER DEFAULT 0,
    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    telemetry     TEXT                   -- JSON: source, total_frames, source_frame_pos, frames_per_step
);

-- Alerts table: one or more alerts per triggering frame
CREATE TABLE alerts (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_id     INTEGER NOT NULL,
    alert_type   TEXT NOT NULL,
    severity     TEXT NOT NULL,          -- LOW | MEDIUM | HIGH | CRITICAL
    threat_score INTEGER NOT NULL,       -- 1-10
    message      TEXT NOT NULL,
    created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (frame_id) REFERENCES frames(frame_id)
);
```

### Alert Engine Logic

```
Frame arrives
    |
    +-- [LLM loaded on agent?] -yes-> Qwen2.5 evaluates scene (ALERT_DECISION_PROMPT)
    |                                 Returns JSON: {alert, alert_type, severity, threat_score, message}
    |
    +-- [LLM not loaded] -----------> SentenceTransformer (all-MiniLM-L6-v2) cosine similarity
                                      vs. threat phrases (threshold > 0.50, time-gated)

Contextual checks (always run):
    - Repeat vehicle/person visits across frame history (repeat_visit)
    - Sustained dwell time at a single location (long_dwell)

Optional enrichment (when LLM is loaded and alerts fired):
    - Qwen2.5 rewrites alert message via ALERT_ENRICHMENT_PROMPT
```

> **Note:** During `src/live_pipeline.py` runs, `SecurityAnalystAgent.llm` is lazy-loaded (`None` until `query_llm()` or `answer_question()` is invoked), so the pipeline uses the embedding-similarity path + contextual checks unless `agent._initialize_llm()` is explicitly called beforehand.

<img src="assets/diagrams/Alert%20Engine%20Logic%20Flowchart.png" width="600" alt="Alert Engine Logic Flowchart">

### Q&A Retrieval (Hybrid Search)

```
User question
    |
    +-- BM25 keyword search (src/bm25.py) over all frame descriptions/objects/locations
    +-- ChromaDB semantic embedding search (all-MiniLM-L6-v2)
    |
    Reciprocal Rank Fusion (RRF, k=60) merges both ranked lists
    |
    Top-10 enriched frames passed as context to Qwen2.5-1.5B-Instruct
    (falls back to structured retrieval synthesis if Qwen2.5 weights are unavailable)
```

<img src="assets/diagrams/Q&A%20Retrieval%20and%20Hybrid%20Search%20Flowchart.png" width="600" alt="Q&A Retrieval and Hybrid Search Flowchart">

---

## Installation & Setup

### 1. Set Up Environment

Python 3.9+ (tested on Python 3.11) is required. Initialize a virtual environment and install dependencies:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

*(Alternatively, with `uv`: `uv venv .venv && uv pip install -r requirements.txt --python .venv/Scripts/python.exe`)*

### 2. Verify PyTorch & GPU Access

Verify PyTorch and check whether CUDA is available (both CPU and CUDA are supported):

```bash
python -c "import torch; print(f'GPU Available: {torch.cuda.is_available()}'); print(f'Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')"
```

### 3. Pre-download Models

To avoid timeouts or repeated Hub checks during execution, pre-download all three models:

**VLM (`Qwen/Qwen2-VL-2B-Instruct`):**
```bash
python -c "from transformers import AutoProcessor, Qwen2VLForConditionalGeneration; AutoProcessor.from_pretrained('Qwen/Qwen2-VL-2B-Instruct'); Qwen2VLForConditionalGeneration.from_pretrained('Qwen/Qwen2-VL-2B-Instruct'); print('VLM model OK')"
```

**LLM (`Qwen/Qwen2.5-1.5B-Instruct`):**
```bash
python -c "from transformers import AutoTokenizer, AutoModelForCausalLM; AutoTokenizer.from_pretrained('Qwen/Qwen2.5-1.5B-Instruct'); AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-1.5B-Instruct'); print('LLM model OK')"
```

**Embeddings (`sentence-transformers/all-MiniLM-L6-v2`):**
```bash
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2'); print('Embedder OK')"
```

Once cached, you can run completely offline by setting `HF_HUB_OFFLINE=1` (PowerShell: `$env:HF_HUB_OFFLINE="1"`).

---

## Quick Commands Reference

| Task | Command |
| :--- | :--- |
| Process included demo video | `python src/live_pipeline.py --video sample_data/demo_drone_feed.mp4 --fps 0.5 --export results.json` |
| Process custom video file | `python src/live_pipeline.py --video <path> --fps 0.5 --export results.json` |
| Start dashboard (default port 8501) | `streamlit run src/dashboard.py` |
| Start dashboard (alternate port) | `streamlit run src/dashboard.py --server.port 8502` |

---

## Usage Patterns

### Pattern 1: One-Shot Video Analysis

Process the included 8-scene synthetic test video (`sample_data/demo_drone_feed.mp4`) across simulated night-shift timestamps (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`, `NORMAL`) and export findings to JSON:

```bash
python src/live_pipeline.py \
  --video sample_data/demo_drone_feed.mp4 \
  --fps 0.5 \
  --start-time 2026-12-02T22:30:00 \
  --step-minutes 45 \
  --export results.json
```

> **Note:** `PipelineConfig.video_source` in `src/config.py` defaults to `sample_data/09172008flight1tape1_5.mpg` (external test footage referenced in the project report, not bundled in the repository). Pass `--video sample_data/demo_drone_feed.mp4` or provide your own `.mpg`/`.mp4` file.

To loop continuously (live feed simulation):

```bash
python src/live_pipeline.py \
  --video sample_data/demo_drone_feed.mp4 \
  --fps 0.5 \
  --loop \
  --export results.json
```

### Pattern 2: Live RTSP Stream

Configure the system to read from a drone RTSP transmitter:

```bash
python src/live_pipeline.py \
  --video rtsp://192.168.1.100:554/live \
  --fps 1.0 \
  --loop \
  --export live_results.json
```

### Pattern 3: Append Multiple Videos

Accumulate results from several video segments into one JSON file:

```bash
python src/live_pipeline.py --video part1.mpg --fps 0.5 --export results.json
python src/live_pipeline.py --video part2.mpg --fps 0.5 --export results.json --append
```

### Pattern 4: Programmatic Database Querying

```python
from src.frame_indexer import FrameIndexer

db = FrameIndexer("data/frames.db")

# Query by detected object keyword
vehicles = db.query_by_object("vehicle")
print(f"Found {len(vehicles)} vehicle incidents.")

# Query by location
gate_frames = db.query_by_location("Main Gate")
print(f"Found {len(gate_frames)} frames at Main Gate.")

db.close()
```

### Pattern 5: Programmatic Natural Language Q&A

```python
from src.agent import SecurityAnalystAgent

agent = SecurityAnalystAgent(db_path="data/frames_live.db")
response = agent.answer_question("How many vehicles detected?")
print(response)
print(agent.get_shift_summary())
agent.close()
```

### Pattern 6: Interactive Dashboard

```bash
streamlit run src/dashboard.py
# Opens at http://localhost:8501 (use --server.port 8502 if 8501 is busy)
```

Use the sidebar to load a `results.json` exported by the pipeline, then explore:
- **Dashboard** tab: key metrics, alerts by severity chart (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`), recent alerts, and alert timeline
- **Frames** tab: indexed frame metadata table with per-frame `Classification` filter (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`, `NORMAL`) and thumbnail gallery of saved JPEG images
- **Alerts** tab: severity-filtered alerts with expandable frame image proof
- **Query** tab: structured SQLite queries by activity type, location, time range, or object keyword
- **Q&A** tab: natural-language questions with cited source frames and thumbnails
- **Summary Report** tab: formatted shift summary report and `.txt` export

#### Dashboard Screenshots Gallery

<details>
<summary>📸 Click to view Dashboard & Frame Index Screenshots</summary>

| Screenshot | Screenshot |
|---|---|
| <img src="assets/application_screenshots/image.png" width="450" alt="Dashboard Overview"> | <img src="assets/application_screenshots/image%20copy.png" width="450" alt="Alert Timeline"> |
| <img src="assets/application_screenshots/image%20copy%202.png" width="450" alt="Frame Index & Classification Filter"> | <img src="assets/application_screenshots/image%20copy%203.png" width="450" alt="Saved Frame Gallery 1-6"> |
| <img src="assets/application_screenshots/image%20copy%204.png" width="450" alt="Saved Frame Gallery 4-8"> | |

</details>

<details>
<summary>📸 Click to view Alerts (LOW / MEDIUM / HIGH / CRITICAL) & Query Screenshots</summary>

| Screenshot | Screenshot |
|---|---|
| <img src="assets/application_screenshots/image%20copy%205.png" width="450" alt="Alerts LOW"> | <img src="assets/application_screenshots/image%20copy%206.png" width="450" alt="Alerts MEDIUM"> |
| <img src="assets/application_screenshots/image%20copy%207.png" width="450" alt="Alerts HIGH"> | <img src="assets/application_screenshots/image%20copy%208.png" width="450" alt="Alerts CRITICAL"> |
| <img src="assets/application_screenshots/image%20copy%209.png" width="450" alt="Query Frames"> | |

</details>

<details>
<summary>📸 Click to view Q&A Citations & Summary Report Screenshots</summary>

| Screenshot | Screenshot |
|---|---|
| <img src="assets/application_screenshots/image%20copy%2010.png" width="450" alt="Q&A Question & Answer"> | <img src="assets/application_screenshots/image%20copy%2011.png" width="450" alt="Q&A Full Answer"> |
| <img src="assets/application_screenshots/image%20copy%2012.png" width="450" alt="Q&A Citation Frame 2"> | <img src="assets/application_screenshots/image%20copy%2013.png" width="450" alt="Q&A Citation Frame 3"> |
| <img src="assets/application_screenshots/image%20copy%2014.png" width="450" alt="Q&A Citation Frame 6 CRITICAL"> | <img src="assets/application_screenshots/image%20copy%2015.png" width="450" alt="Shift Summary Report"> |

</details>

---

## Configuration Guide

All configuration defaults live in [`src/config.py`](src/config.py) as frozen dataclasses.

### Stream & Pipeline Config (`StreamConfig`, `PipelineConfig`, `DatabaseConfig`)

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `StreamConfig.fps_limit` | `0.5` | Analysis sampling rate in FPS (0.5 = 1 frame every 2s) |
| `StreamConfig.loop` | `False` | Loop input video continuously |
| `StreamConfig.queue_size` | `4` | Buffered frame queue capacity |
| `PipelineConfig.video_source` | `sample_data/09172008flight1tape1_5.mpg` | Default video input path |
| `PipelineConfig.db_path` | `data/frames_live.db` | SQLite DB used by `live_pipeline.py` |
| `PipelineConfig.frames_dir` | `data/frames` | Output directory for saved JPEG frame proofs |
| `PipelineConfig.frame_save_interval` | `1` | Save every Nth non-alert frame (`1` = save all sampled frames) |
| `DatabaseConfig.db_path` | `data/frames.db` | Default SQLite DB used by `FrameIndexer` and `dashboard.py` |

### Alert Rule Config (`AlertRuleConfig`)

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `critical_hours` | `(22, 23, 0, 1, 2, 3, 4, 5)` | Off-hours window for critical vehicle+person intrusion alerts |
| `loitering_hours` | `(23, 0, 1, 2)` | Hours that trigger loitering alerts |
| `night_vehicle_hours` | `(23, 0, 1, 2, 3, 4, 5, 6)` | Off-hours for night vehicle alerts |
| `critical_threat_score` | `10` | Threat score for critical intrusion (`CRITICAL`, 1-10) |
| `loitering_threat_score` | `8` | Threat score for loitering (`HIGH`, 1-10) |
| `perimeter_threat_score` | `6` | Threat score for perimeter breach (`MEDIUM`, 1-10) |
| `dwell_time_min_frames` | `3` | Minimum frames to trigger dwell alert |
| `dwell_time_min_minutes` | `240` | Minimum dwell duration (minutes) |

### VLM & LLM Config (`VLMConfig`, `LLMConfig`)

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `VLMConfig.model_repo` | `Qwen/Qwen2-VL-2B-Instruct` | HuggingFace VLM repository |
| `VLMConfig.max_new_tokens` | `256` | Maximum tokens for VLM output |
| `LLMConfig.enabled` | `True` | Enable Qwen2.5 LLM loading for Q&A / alert evaluation |
| `LLMConfig.model_repo` | `Qwen/Qwen2.5-1.5B-Instruct` | HuggingFace LLM repository |
| `LLMConfig.device` | `cuda` | Target device (`cuda`, `cpu`, or `auto`; auto-falls back to `cpu` if CUDA is unavailable) |
| `LLMConfig.max_new_tokens` | `256` | Maximum tokens for LLM output |
| `LLMConfig.temperature` | `0.1` | Sampling temperature |

### CLI Overrides (`src/live_pipeline.py`)

| Flag | Description |
| :--- | :--- |
| `--video <path>` | Source video file or RTSP stream URL |
| `--fps <float>` | Processing rate (e.g. `0.5` = 1 frame every 2s) |
| `--db <path>` | Path to SQLite database |
| `--export [path]` | JSON export location (defaults to `results.json` when flag has no value) |
| `--loop` / `--no-loop` | Loop the video continuously until interrupted |
| `--append` / `--no-append` | Merge with existing export file instead of overwriting |
| `--start-time <iso>` | Optional ISO-8601 base timestamp for simulated shift playback |
| `--step-minutes <float>` | Minutes to advance per processed frame when `--start-time` is set |

---

## Sanity Verification

```bash
# Component sanity checks (set HF_HUB_OFFLINE=1 if models are already cached)
python -c "from src.frame_indexer import FrameIndexer; db = FrameIndexer('data/test.db'); print('Indexer OK'); db.close()"
python -c "from src.alert_engine import AlertEngine; engine = AlertEngine(); print('Alert Engine OK')"
python -c "from src.agent import SecurityAnalystAgent; agent = SecurityAnalystAgent(); print('Agent OK'); agent.close()"
```

---

## Project Structure

```
Drone-Security-Analyst-Agent-master/
|-- README.md                       # Project documentation
|-- requirements.txt                # Python dependencies
|-- .gitignore
|-- results.json                    # Sample exported pipeline output
|
|-- assets/
|   |-- Project Report1.pdf         # Detailed project report
|   |-- diagrams/                   # Architecture and pipeline flowcharts
|   `-- application_screenshots/    # Streamlit dashboard screenshots
|
|-- prompts/                        # Centralized prompt templates package
|   |-- __init__.py                 # Exposes all prompts
|   |-- vlm_analysis.py             # Prompt for VLM frame analysis
|   |-- agent_qa.py                 # Prompt for agent-based Q&A
|   |-- alert_enrichment.py         # Prompt for alert description enrichment
|   `-- alert_decision.py           # Prompt for LLM-based alert decisions
|
|-- src/                            # Core source code
|   |-- __init__.py
|   |-- config.py                   # Centralized configuration (frozen dataclasses)
|   |-- video_stream.py             # Thread-safe OpenCV stream reader (MPEG-aware)
|   |-- vlm_processor.py            # Qwen2-VL image analysis; CLAHE enhancement
|   |-- frame_description.py        # Frame-to-description bridge via VLM
|   |-- frame_indexer.py            # SQLite + ChromaDB persistence layer
|   |-- alert_engine.py             # LLM-primary + embedding-similarity alert engine
|   |-- bm25.py                     # Pure-Python BM25 keyword scorer
|   |-- agent.py                    # SecurityAnalystAgent; BM25 + vector RRF hybrid search
|   |-- live_pipeline.py            # End-to-end video processing pipeline
|   `-- dashboard.py                # 6-tab Streamlit monitoring dashboard
|
|-- data/                           # Runtime databases and generated artifacts
|   |-- frames.db                   # Pre-populated SQLite scenario store
|   |-- frames_live.db              # Live pipeline SQLite store
|   |-- chroma_db/                  # Persistent ChromaDB vector store
|   `-- frames/                     # Saved JPEG frame images (alert + sampled)
|
`-- sample_data/
    `-- demo_drone_feed.mp4         # Synthetic multi-scene test video
```

### Scaling Recommendations

- **Database**: Migrate SQLite to PostgreSQL + TimescaleDB for multi-tenant or multi-drone deployments.
- **VLM inference**: Deploy Qwen2-VL on a dedicated inference server (e.g., vLLM, NVIDIA Triton) to handle concurrent streams.
- **Frame streaming**: Use Kafka for buffered multi-camera frame ingestion.
- **Caching**: Add Redis for caching frequent Q&A queries.

---

## Troubleshooting

### GPU / CUDA Issues

**Symptom**: `GPU Available: False` or slow inference.

**Details**: Both `VLMProcessor` and `SecurityAnalystAgent` automatically fall back to `cpu` when CUDA is unavailable. To enable GPU acceleration on an NVIDIA system, ensure PyTorch is installed with a matching CUDA build:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Out of Memory (OOM)

**Symptom**: Pipeline crashes with `CUDA out of memory`.

**Fix**: Reduce the VLM resolution budget (`min_pixels` / `max_pixels` in `src/vlm_processor.py._initialize_model()`) or force CPU processing:
```bash
# Linux/macOS:
export CUDA_VISIBLE_DEVICES=""
# Windows PowerShell:
$env:CUDA_VISIBLE_DEVICES=""

python src/live_pipeline.py --video sample_data/demo_drone_feed.mp4 --fps 0.5 --export results.json
```

### Offline / Slow Hub Startup

**Symptom**: Long startup pauses while `huggingface_hub` retries metadata checks.

**Fix**: After models are cached locally, set `HF_HUB_OFFLINE=1` (PowerShell: `$env:HF_HUB_OFFLINE="1"`).

### Database Lock Issues

**Symptom**: SQLite logs show `database is locked`.

**Fix**: Do not run multiple pipeline instances pointing to the same DB concurrently. To reset:
```bash
rm data/frames.db data/frames_live.db
```

### Streamlit Port Conflict

**Symptom**: Streamlit fails to start because port 8501 is busy.

**Fix**:
```bash
streamlit run src/dashboard.py --server.port 8502
```

### Black or Static Frames

**Symptom**: MPEG video produces all-black or rainbow-static frames in the output.

**Fix**: `VideoStreamProcessor` automatically detects MPEG sources (`.mpg`, `.mpeg`, `.m2v`, `.vob`, `.ts`) and uses full-decode frame sampling instead of `grab()` skipping, which corrupts MPEG inter-frame state. Frames failing `_is_valid_frame()` (`mean < 3` or `std > 80 and mean > 100`) are automatically skipped.

---

## Design Rationale

### Why Hybrid Indexing (SQLite + ChromaDB)?

Pure vector databases are excellent for semantic similarity but lack fast structured filters (time range, location, activity type). Pure relational databases cannot do semantic search. Combining SQLite and ChromaDB (`all-MiniLM-L6-v2`) with pure-Python BM25 and Reciprocal Rank Fusion (`k=60`) balances exact keyword/metadata recall with semantic matching.

### Why LLM-Primary Alert Engine with Embedding & Heuristic Fallbacks?

Hard-coded keyword rules generate false positives on diverse aerial footage. When `Qwen2.5-1.5B-Instruct` is loaded, it evaluates the full scene description conservatively via `ALERT_DECISION_PROMPT`. When the LLM is not loaded (for example, during lightweight `live_pipeline.py` runs or without LLM weights), the engine falls back to `all-MiniLM-L6-v2` cosine similarity (`> 0.50`) plus deterministic `repeat_visit` and `long_dwell` context checks.

### Why Full-Decode for MPEG Sources?

MPEG-1/2 uses inter-frame compression (P/B frames). Skipping frames with `grab()` without decoding corrupts the decoder state, causing subsequent `read()` calls to return black frames. Full decoding every frame and discarding non-sampled frames is the reliable approach for `.mpg`/`.mpeg` files.

---

## Use Cases

**Daily Security Monitoring**: The pipeline processes drone video, logs all vehicles and people, saves JPEG frame evidence, and flags unusual activity.

**Incident Investigation**: Query `"How many vehicles detected?"` or `"Show all frames with people"` and inspect matching frames with timestamps, object labels, activity type, location, and alert context.

**Pattern Detection**: The alert engine detects repeat vehicle/person visits and prolonged dwell time across frame history.

**Shift Summary**: Use `agent.get_shift_summary()` or the dashboard's **Summary Report** tab to generate an end-of-day report with vehicle counts, incidents, and recommendations.
