## Neural Time Machine

It takes time-based data (synthetic production logs), finds **when reality changed**, and explains **what caused the change**.

### What you get

- **Synthetic logs generator**: request-level events with `timestamp`, `latency_ms`, `status_code`, `region`, `device`, `endpoint`, plus a hidden incident injected mid-stream.
- **Change-point detection**: `ruptures` + a simple drift score to flag breakpoints in latency / error-rate.
- **Root-cause engine**: before/after windowing, segment shifts (endpoint/region/device), LightGBM classifier + SHAP feature importance.
- **Streamlit dashboard**: interactive timeline, breakpoint picker, incident report, and plots.
- **Gemini-powered narrative**: optional natural-language explanation of the incident, driven by the numeric diagnostics.

### Project layout

- `src/utils/data_prep.py` – synthetic data + window aggregation
- `src/detect/change_point.py` – change-point + drift scoring
- `src/explain/root_cause.py` – root-cause report & SHAP
- `src/explain/gemini_client.py` – Gemini incident summaries
- `app/dashboard.py` – Streamlit UI
- `env.example` – template for Gemini env vars
- `Dockerfile`, `docker-compose.yml` – containerized demo

### Local setup (no Docker)

1. **Create and activate a virtual env** (recommended).
2. **Install deps**:

```bash
pip install -r requirements.txt
```

3. **Configure Gemini (optional but recommended)**:

- Copy `env.example` to `.env` and fill in your key:

```bash
copy env.example .env   # Windows
cp env.example .env     # macOS / Linux
```

- Set `GEMINI_API_KEY` to your key. `GEMINI_MODEL_NAME` defaults to `gemini-1.5-pro` in code if not set.

4. **Run the dashboard**:

```bash
streamlit run app/dashboard.py
```

Then open `http://localhost:8501` in your browser.

### Docker + Docker Compose

1. Make sure Docker is installed and running.
2. Create a `.env` file next to `docker-compose.yml` (or export env vars in your shell):

```bash
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL_NAME=gemini-2.5-flash
```

3. Build and start the app:

```bash
docker compose up --build
```

4. Open `http://localhost:8501` – you should see the Neural Time Machine dashboard.

### How to demo it live

- Use the sidebar to tweak **random seed**, **history length**, and **traffic volume**.
- Watch the **timeline chart**: green line is the injected hidden incident; red dashed lines are detected breakpoints.
- Pick a breakpoint → the app shows:
  - Before/after latency and error-rate.
  - Top affected segments (endpoint / region / device and combos).
  - SHAP-based drivers from a BEFORE vs AFTER classifier.
- With Gemini configured, scroll to the **narrative incident report** to get a polished, human-readable summary for your audience.

## Neural Time Machine ⏱️

**What it does:**  
Takes synthetic time-based logs, automatically finds when reality changed, and explains **what** changed and **why** (with an LLM-backed narrative).

### Architecture

- **Synthetic data**: request-level logs with fields `timestamp`, `latency_ms`, `status_code`, `region`, `device`, `endpoint`, plus a *hidden injected incident*.
- **Detection (`src/detect`)**: change-point detection via `ruptures` + drift score over time.
- **Root cause (`src/explain`)**:
  - before/after windows around each detected break,
  - segment shifts for endpoint / region / device combinations,
  - LightGBM classifier (BEFORE vs AFTER) + SHAP feature importance.
- **Dashboard (`app_main.py`)**: Streamlit app with:
  - timeline chart and detected breakpoints,
  - incident report for a selected breakpoint,
  - top affected segments table,
  - SHAP importance chart,
  - optional Gemini explanation.

### 1. Setup (no Vite or JS stack needed)

This project is pure Python + Streamlit; you **do not** need Vite/React to run the demo.

```bash
python -m venv .venv
.venv\Scripts\activate  # on Windows
pip install -r requirements.txt
```

### 2. (Optional) Configure Gemini

Copy the example env file and add your Gemini API key:

```bash
copy env.example .env  # or rename manually on Windows
```

Edit `.env`:

```text
GEMINI_API_KEY=your_real_key_here
GEMINI_MODEL_NAME=gemini-1.5-pro
```

If `GEMINI_API_KEY` is not set, the app still runs; you just won’t get the LLM-written narrative.

### 3. Run the demo

From the project root:

```bash
streamlit run app_main.py
```

Then open the URL Streamlit prints (usually `http://localhost:8501`).

### 4. Demo flow (what to show)

1. **Explain the setup**: synthetic logs with a hidden incident (e.g., `/login` + `android` + `IN-South` suddenly slower and more errors).
2. **Show the timeline**: pick a metric (avg latency / p95 / error rate) and point out the detected breakpoints vs ground-truth time.
3. **Open an incident**:
   - select a breakpoint,
   - walk through before/after metrics,
   - highlight the top affected segments table.
4. **Hit “Generate explanation with Gemini”**:
   - let Gemini narrate what changed and likely root causes,
   - position it as a mini research system for production incidents.

