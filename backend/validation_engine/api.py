"""
FastAPI server for SAP Migration Validation Engine.
Endpoints:
  POST /validate          — upload rule file + preload, run validation, return job_id
  GET  /status/{job_id}  — poll job status + summary + live log
  GET  /report/{job_id}  — download Excel report
  GET  /health
"""

import os
import sys
import uuid
import tempfile
import threading
import traceback
from pathlib import Path
from typing import Optional, List
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

import pandas as pd
from ingestion import load_all
from rule_parser import parse_rules
from check_generator import generate_checks
from executor import run_all_checks
from report_builder import build_report

app = FastAPI(title="SAP Migration Validation Engine", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

JOBS: dict = {}
REPORTS_DIR = Path(tempfile.gettempdir()) / "sap_validation_reports"
REPORTS_DIR.mkdir(exist_ok=True)


class JobStatus(BaseModel):
    job_id: str
    status: str
    created_at: str
    finished_at: Optional[str] = None
    rule_file_name: str
    preload_name: str
    total_rows: Optional[int] = None
    total_rules: Optional[int] = None
    total_checks: Optional[int] = None
    checks_done: Optional[int] = None
    pass_count: Optional[int] = None
    fail_count: Optional[int] = None
    skip_count: Optional[int] = None
    total_errors: Optional[int] = None
    failures: Optional[list] = None
    error_message: Optional[str] = None
    report_ready: bool = False
    log: Optional[List[str]] = None


def _run_validation(job_id: str, rule_path: str, preload_path: str):
    job = JOBS[job_id]
    job["status"] = "running"
    job["log"] = []
    job["checks_done"] = 0

    def log(msg: str):
        safe = msg.encode("utf-8", errors="replace").decode("utf-8")
        try:
            print(safe, flush=True)
        except UnicodeEncodeError:
            print(safe.encode("ascii", errors="replace").decode("ascii"), flush=True)
        job["log"].append(safe)

    try:
        log(f"=== Job {job_id[:8]} started ===")

        # Step 1 — load data
        log("Step 1/4  Loading preload data and lookup tables...")
        conn, meta = load_all(rule_path, preload_path)
        job["total_rows"] = meta["total_rows"]
        log(f"          Loaded {meta['total_rows']} rows | "
            f"{len(meta.get('xref_tables', []))} XREF tables | "
            f"{len(meta.get('enr_tables', []))} ENR tables")

        # Step 2 — parse rules
        log("Step 2/4  Parsing rule file...")
        rules = parse_rules(rule_path)
        job["total_rules"] = len(rules)
        log(f"          Parsed {len(rules)} rules")

        # Step 3 — generate SQL checks
        log("Step 3/4  Generating validation checks...")
        checks = generate_checks(rules, meta)
        job["total_checks"] = len(checks)
        log(f"          Generated {len(checks)} checks")

        # Step 4 — run checks
        log(f"Step 4/4  Running {len(checks)} checks against {meta['total_rows']} rows...")
        xl = pd.ExcelFile(preload_path)
        df_preload = pd.read_excel(xl, sheet_name=xl.sheet_names[0], dtype=str)
        df_preload.columns = [c.upper().strip().replace(" ", "_") for c in df_preload.columns]

        completed = [0]
        original_log = log

        def per_check_log(msg: str):
            original_log(msg)
            if msg.strip().startswith("["):
                completed[0] += 1
                job["checks_done"] = completed[0]

        results = run_all_checks(conn, checks, meta, df_preload, log=per_check_log)

        # Summarise
        pass_n  = sum(1 for r in results if r.status == "PASS")
        fail_n  = sum(1 for r in results if r.status == "FAIL")
        skip_n  = sum(1 for r in results if r.status == "SKIP")
        total_e = sum(r.error_count for r in results)
        failures = [
            {"rule_id": r.rule_id, "rule_type": r.rule_type, "field": r.field,
             "error_count": r.error_count, "error_rate": r.error_rate, "remarks": r.remarks}
            for r in results if r.status == "FAIL"
        ]

        job["pass_count"]   = pass_n
        job["fail_count"]   = fail_n
        job["skip_count"]   = skip_n
        job["total_errors"] = total_e
        job["failures"]     = failures
        job["checks_done"]  = len(checks)

        log(f"\n=== RESULTS: {pass_n} PASS | {fail_n} FAIL | {skip_n} SKIP | {total_e} total errors ===")

        # Build Excel report
        log("Building Excel report...")
        report_path = str(REPORTS_DIR / f"{job_id}.xlsx")
        build_report(results, report_path, meta["total_rows"])
        job["report_path"]  = report_path
        job["report_ready"] = True
        job["status"]       = "done"
        job["finished_at"]  = datetime.utcnow().isoformat()
        log("Report ready. Done!")

    except Exception as e:
        tb = traceback.format_exc()
        print(tb, flush=True)
        job["status"] = "error"
        job["error_message"] = tb
        job["finished_at"] = datetime.utcnow().isoformat()
        if "log" in job:
            job["log"].append(f"ERROR: {e}")
    finally:
        for p in [rule_path, preload_path]:
            try:
                os.remove(p)
            except Exception:
                pass


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/validate", response_model=JobStatus)
async def validate(
    rule_file: UploadFile = File(...),
    preload_file: UploadFile = File(...),
):
    job_id = str(uuid.uuid4())
    now = datetime.utcnow().isoformat()

    rule_suffix    = Path(rule_file.filename).suffix
    preload_suffix = Path(preload_file.filename).suffix

    rule_tmp    = tempfile.NamedTemporaryFile(delete=False, suffix=rule_suffix)
    preload_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=preload_suffix)
    rule_tmp.write(await rule_file.read());    rule_tmp.close()
    preload_tmp.write(await preload_file.read()); preload_tmp.close()

    JOBS[job_id] = {
        "job_id": job_id,
        "status": "pending",
        "created_at": now,
        "finished_at": None,
        "rule_file_name": rule_file.filename,
        "preload_name": preload_file.filename,
        "report_ready": False,
        "log": ["Queued — starting shortly..."],
        "checks_done": 0,
    }

    threading.Thread(
        target=_run_validation,
        args=(job_id, rule_tmp.name, preload_tmp.name),
        daemon=True,
    ).start()

    return JobStatus(**{k: JOBS[job_id].get(k) for k in JobStatus.model_fields})


@app.get("/status/{job_id}", response_model=JobStatus)
def get_status(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatus(**{k: JOBS[job_id].get(k) for k in JobStatus.model_fields})


@app.get("/report/{job_id}")
def download_report(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    job = JOBS[job_id]
    if job["status"] != "done" or not job.get("report_ready"):
        raise HTTPException(status_code=400, detail="Report not ready yet")
    report_path = job.get("report_path")
    if not report_path or not Path(report_path).exists():
        raise HTTPException(status_code=404, detail="Report file not found")
    filename = f"validation_{Path(job['rule_file_name']).stem}_{Path(job['preload_name']).stem}.xlsx"
    return FileResponse(
        report_path,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename=filename,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
