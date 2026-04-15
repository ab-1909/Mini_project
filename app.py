"""
Privacy-First Interactive Data Analyst Agent — Flask Backend
=============================================================
Refactored into a 4-Agent pipeline (all local, no external APIs):

  Agent 1  DataEngineer    → CSV ingestion, cleaning, schema
  Agent 2  DataAnalyst     → NL query interpretation, stats
  Agent 3  DataVisualizer  → Chart generation (dark-mode Matplotlib)
  Agent 4  QCCoordinator   → Final JSON response formatting

The Flask routes (/upload, /ask, /charts) remain identical so the
existing frontend works without any changes.
"""

import logging
import os
import traceback
from pathlib import Path

from flask import Flask, render_template, request, jsonify

# ── Agent imports ───────────────────────────────────────────────
from agents import DataEngineer, DataAnalyst, DataVisualizer, QCCoordinator
from agents.data_analyst import TextResult, ChartRequest

# ── Logging setup ──────────────────────────────────────────────
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("DataShield")

# ── Flask setup ─────────────────────────────────────────────────
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024   # 50 MB

BASE_DIR   = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
CHART_DIR  = BASE_DIR / "static" / "charts"
UPLOAD_DIR.mkdir(exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)

# ── Instantiate agents ─────────────────────────────────────────
agent1_engineer   = DataEngineer(upload_dir=UPLOAD_DIR)
agent2_analyst    = DataAnalyst()
agent3_visualizer = DataVisualizer(chart_dir=CHART_DIR)
agent4_qc         = QCCoordinator()

# Global state
df = None


# ═══════════════════════════════════════════════════════════════
#  ROUTES
# ═══════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    """
    Pipeline:  Request → Agent 1 (ingest + schema) → Response
    """
    global df
    try:
        if "file" not in request.files:
            log.warning("Upload attempt with no file part")
            return jsonify({"error": "No file part in request"}), 400

        file = request.files["file"]
        log.info(f"Upload received: {file.filename}")

        # ── Agent 1: Ingest & build schema ──────────────────────
        schema = agent1_engineer.ingest(file)
        df = agent1_engineer.df

        log.info(
            f"Agent 1 ✅ Ingested '{schema['filename']}' — "
            f"{schema['rows']} rows × {schema['columns']} cols — "
            f"df memory address: {id(df)}"
        )

        return jsonify({"status": "ok", "schema": schema})

    except ValueError as ve:
        log.error(f"Upload validation error: {ve}")
        return jsonify({"error": str(ve)}), 400
    except Exception as exc:
        traceback.print_exc()
        log.error(f"Upload crashed: {exc}")
        return jsonify({"error": f"Upload failed: {exc}"}), 500


@app.route("/ask", methods=["POST"])
def ask():
    """
    Full 4-agent pipeline:

      1. Agent 1 (DataEngineer)   — provides clean dataframe
      2. Agent 2 (DataAnalyst)    — interprets the question
         ├─ TextResult  → jump to step 4
         └─ ChartRequest → continue to step 3
      3. Agent 3 (DataVisualizer) — renders & saves chart
      4. Agent 4 (QCCoordinator)  — formats the final JSON
    """
    try:
        # ── Pre-check: do we have data? ─────────────────────────
        global df
        if df is None:
            log.warning("Ask attempt but no dataset loaded (df is None)")
            return jsonify({"error": "No dataset loaded. Please upload a CSV first."}), 400

        body = request.get_json(silent=True) or {}
        question = body.get("question", "").strip()
        if not question:
            return jsonify({"error": "Empty question"}), 400

        log.info(f"Question received: '{question}'")

        # ── Agent 1: Clean data ─────────────────────────────────
        agent1_engineer.df = df # Sync agent1 with global df
        clean_df = agent1_engineer.get_clean_df()
        log.debug(
            f"Agent 1 ✅ Clean DF — shape={clean_df.shape}, "
            f"dtypes={dict(clean_df.dtypes)}"
        )

        # ── Agent 2: Interpret question ─────────────────────────
        decision = agent2_analyst.interpret(
            question=question,
            df=clean_df,
            filename=agent1_engineer.filename,
        )
        log.info(f"Agent 2 ✅ Decision type: {type(decision).__name__}")

        # ── Branch: Text path vs. Chart path ───────────────────
        if isinstance(decision, TextResult):
            log.debug(f"Agent 2 → TextResult (len={len(decision.content)})")
            # Agent 4: format text response
            payload = agent4_qc.format_text(decision)
            log.info(f"Agent 4 ✅ Text response formatted")
            return jsonify(payload)

        if isinstance(decision, ChartRequest):
            log.info(
                f"Agent 2 → ChartRequest: type={decision.chart_type}, "
                f"num={decision.target_num}, cat={decision.target_cat}"
            )

            # Validation gate
            if not decision.target_num:
                payload = agent4_qc.format_error(
                    "No numeric columns available for charting."
                )
                return jsonify(payload)

            try:
                # Agent 3: generate chart
                chart_result = agent3_visualizer.render(
                    req=decision,
                    df=clean_df,
                )
                log.info(f"Agent 3 ✅ Chart saved: {chart_result.filename}")

                # Agent 4: format chart response
                payload = agent4_qc.format_chart(
                    chart_result=chart_result,
                    answer_text=f"Here is your {decision.chart_type} chart "
                                f"of **{decision.target_num}**"
                                + (f" by **{decision.target_cat}**"
                                   if decision.target_cat else "")
                                + ":",
                )
                log.info(f"Agent 4 ✅ Chart response formatted")
                return jsonify(payload)

            except ValueError as chart_err:
                log.error(f"Agent 3 chart error: {chart_err}")
                payload = agent4_qc.format_error(str(chart_err))
                return jsonify(payload)

        # Should never reach here
        return jsonify(agent4_qc.format_error("Unknown analysis result type."))

    except Exception as exc:
        traceback.print_exc()
        log.error(f"Ask pipeline crashed: {exc}")
        return jsonify({"error": f"Analysis failed: {exc}"}), 500


@app.route("/charts")
def list_charts():
    """
    Return a list of all generated chart URLs for the gallery.
    Scans /static/charts/ and returns them sorted newest-first.
    """
    try:
        chart_files = sorted(
            CHART_DIR.glob("*.png"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        chart_urls = [f"/static/charts/{f.name}" for f in chart_files]
        return jsonify({"charts": chart_urls})
    except Exception:
        return jsonify({"charts": []})


# ═══════════════════════════════════════════════════════════════
#  BOOT
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n🚀 Privacy-First Data Analyst Agent running at http://127.0.0.1:{port}")
    print(f"   4-Agent Pipeline: DataEngineer → DataAnalyst → DataVisualizer → QCCoordinator")
    print(f"   All processing is strictly local — no external APIs.\n")
    # use_reloader=False prevents the debug reloader from restarting
    # the process (which would wipe the in-memory DataFrame).
    app.run(debug=True, host="0.0.0.0", port=port, use_reloader=False)