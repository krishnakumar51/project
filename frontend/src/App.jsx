import { useState, useRef, useCallback, useEffect } from "react";
import axios from "axios";
import {
  Upload, FileSpreadsheet, FileText, CheckCircle2, XCircle,
  AlertCircle, Download, RefreshCw, Loader2, ChevronRight,
  BarChart3, Shield, Zap, Terminal
} from "lucide-react";
import "./App.css";

const API = "http://localhost:8000";
const POLL_MS = 1500;

function DropZone({ label, accept, icon: Icon, file, onFile }) {
  const ref = useRef();
  const [dragging, setDragging] = useState(false);
  const handleDrop = useCallback((e) => {
    e.preventDefault(); setDragging(false);
    const f = e.dataTransfer.files[0]; if (f) onFile(f);
  }, [onFile]);
  return (
    <div
      className={`dropzone ${dragging ? "dragging" : ""} ${file ? "has-file" : ""}`}
      onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
      onClick={() => ref.current.click()}
    >
      <input ref={ref} type="file" accept={accept} style={{ display: "none" }}
        onChange={(e) => e.target.files[0] && onFile(e.target.files[0])} />
      {file ? (
        <div className="file-selected">
          <Icon size={22} className="icon-green" />
          <span className="file-name">{file.name}</span>
          <span className="file-size">{(file.size / 1024).toFixed(1)} KB</span>
        </div>
      ) : (
        <div className="file-prompt">
          <Upload size={24} className="icon-muted" />
          <span className="drop-label">{label}</span>
          <span className="drop-hint">Click or drag &amp; drop</span>
        </div>
      )}
    </div>
  );
}

function StatCard({ label, value, color }) {
  return (
    <div className={`stat-card stat-${color}`}>
      <div className="stat-value">{value ?? "—"}</div>
      <div className="stat-label">{label}</div>
    </div>
  );
}

function StatusBadge({ status }) {
  const map = {
    PASS: { cls: "badge-pass", icon: <CheckCircle2 size={13} /> },
    FAIL: { cls: "badge-fail", icon: <XCircle size={13} /> },
    SKIP: { cls: "badge-skip", icon: <AlertCircle size={13} /> },
  };
  const { cls, icon } = map[status] || { cls: "badge-skip", icon: null };
  return <span className={`badge ${cls}`}>{icon} {status}</span>;
}

function LiveLog({ lines = [] }) {
  const ref = useRef();
  useEffect(() => {
    if (ref.current) ref.current.scrollTop = ref.current.scrollHeight;
  }, [lines]);
  return (
    <div className="live-log" ref={ref}>
      {lines.map((l, i) => {
        const isResult = l.includes("->") && (l.includes("PASS") || l.includes("FAIL") || l.includes("SKIP"));
        const isHeader = l.startsWith("===") || l.startsWith("Step");
        const isError  = l.startsWith("ERROR");
        return (
          <div key={i} className={`log-line ${isResult && l.includes("FAIL") ? "log-fail" : ""} ${isResult && l.includes("PASS") ? "log-pass" : ""} ${isHeader ? "log-header" : ""} ${isError ? "log-error" : ""}`}>
            {l}
          </div>
        );
      })}
      {lines.length === 0 && <div className="log-line log-muted">Waiting for server…</div>}
    </div>
  );
}

function ProgressBar({ done, total }) {
  if (!total) return null;
  const pct = Math.min(100, Math.round((done / total) * 100));
  return (
    <div className="progress-wrap">
      <div className="progress-track">
        <div className="progress-fill" style={{ width: `${pct}%` }} />
      </div>
      <span className="progress-label">{done}/{total} checks ({pct}%)</span>
    </div>
  );
}

export default function App() {
  const [ruleFile, setRuleFile]   = useState(null);
  const [preloadFile, setPreloadFile] = useState(null);
  const [job, setJob]             = useState(null);
  const [loading, setLoading]     = useState(false);
  const [error, setError]         = useState(null);
  const [showLog, setShowLog]     = useState(true);
  const pollRef = useRef(null);

  const stopPoll = () => { if (pollRef.current) clearInterval(pollRef.current); };

  const poll = (jobId) => {
    pollRef.current = setInterval(async () => {
      try {
        const { data } = await axios.get(`${API}/status/${jobId}`);
        setJob(data);
        if (data.status === "done" || data.status === "error") stopPoll();
      } catch { stopPoll(); }
    }, POLL_MS);
  };

  const handleSubmit = async () => {
    if (!ruleFile || !preloadFile) return;
    setLoading(true); setError(null); setJob(null); stopPoll();
    const form = new FormData();
    form.append("rule_file", ruleFile);
    form.append("preload_file", preloadFile);
    try {
      const { data } = await axios.post(`${API}/validate`, form);
      setJob(data); poll(data.job_id);
    } catch (e) {
      setError(e.response?.data?.detail || "Upload failed. Is the server running?");
    } finally { setLoading(false); }
  };

  const handleDownload = () => {
    if (!job?.job_id) return;
    const a = document.createElement("a");
    a.href = `${API}/report/${job.job_id}`;
    a.download = "validation_report.xlsx";
    a.click();
  };

  const handleReset = () => {
    stopPoll(); setRuleFile(null); setPreloadFile(null); setJob(null); setError(null);
  };

  const isRunning = job?.status === "pending" || job?.status === "running";
  const isDone    = job?.status === "done";
  const isError   = job?.status === "error";

  return (
    <div className="app">
      <header className="header">
        <div className="header-inner">
          <div className="logo"><Shield size={22} /><span>SAP Migration Validator</span></div>
          <div className="header-sub">ECC → S/4 HANA · Data Quality Engine</div>
        </div>
      </header>

      <main className="main">
        {/* Upload */}
        <section className="card">
          <h2 className="card-title"><Zap size={17} /> New Validation Run</h2>
          <div className="dropzone-row">
            <div className="dropzone-col">
              <label className="dz-label"><FileText size={14} /> Rule File<span className="dz-format">.xlsx · .docx</span></label>
              <DropZone label="Rule File" accept=".xlsx,.xls,.docx" icon={FileText} file={ruleFile} onFile={setRuleFile} />
            </div>
            <ChevronRight size={20} className="arrow" />
            <div className="dropzone-col">
              <label className="dz-label"><FileSpreadsheet size={14} /> Preload File<span className="dz-format">.xlsx</span></label>
              <DropZone label="Preload / Migration File" accept=".xlsx,.xls" icon={FileSpreadsheet} file={preloadFile} onFile={setPreloadFile} />
            </div>
          </div>
          {error && <div className="error-banner"><XCircle size={15} /> {error}</div>}
          <div className="action-row">
            {(job || error) && (
              <button className="btn btn-ghost" onClick={handleReset}><RefreshCw size={15} /> New Run</button>
            )}
            <button className="btn btn-primary" disabled={!ruleFile || !preloadFile || loading || isRunning} onClick={handleSubmit}>
              {loading || isRunning ? <><Loader2 size={15} className="spin" /> Running…</> : <><BarChart3 size={15} /> Run Validation</>}
            </button>
          </div>
        </section>

        {/* Results */}
        {job && (
          <section className="card">
            <div className="job-meta">
              <span className="job-id">Job {job.job_id.slice(0, 8)}…</span>
              <span className={`status-pill status-${job.status}`}>
                {isRunning && <Loader2 size={12} className="spin" />}
                {job.status.toUpperCase()}
              </span>
              <button className="btn-log-toggle" onClick={() => setShowLog(v => !v)}>
                <Terminal size={13} /> {showLog ? "Hide" : "Show"} Log
              </button>
            </div>

            {/* Live progress bar while running */}
            {isRunning && job.total_checks > 0 && (
              <ProgressBar done={job.checks_done ?? 0} total={job.total_checks} />
            )}
            {isRunning && !job.total_checks && (
              <div className="running-hint">
                <Loader2 size={15} className="spin" />
                {job.total_rows ? `Processing ${job.total_rows.toLocaleString()} rows…` : "Starting up…"}
              </div>
            )}

            {/* Live log */}
            {showLog && <LiveLog lines={job.log ?? []} />}

            {isError && (
              <div className="error-banner" style={{ marginTop: 16 }}>
                <XCircle size={15} /> Validation failed:
                <pre className="error-pre">{job.error_message}</pre>
              </div>
            )}

            {isDone && (
              <>
                <div className="stats-row" style={{ marginTop: 20 }}>
                  <StatCard label="Total Rows"   value={job.total_rows?.toLocaleString()}   color="blue" />
                  <StatCard label="Rules"        value={job.total_rules}                    color="blue" />
                  <StatCard label="Checks Run"   value={job.total_checks}                   color="blue" />
                  <StatCard label="PASS"         value={job.pass_count}                     color="green" />
                  <StatCard label="FAIL"         value={job.fail_count}                     color="red" />
                  <StatCard label="SKIP"         value={job.skip_count}                     color="amber" />
                  <StatCard label="Total Errors" value={job.total_errors?.toLocaleString()} color="red" />
                </div>

                {job.failures?.length > 0 ? (
                  <div className="failures-section">
                    <h3 className="section-title"><XCircle size={15} /> Failed Checks</h3>
                    <div className="table-wrap">
                      <table className="results-table">
                        <thead>
                          <tr>
                            <th>Check ID</th><th>Type</th><th>Field</th>
                            <th>Errors</th><th>Error Rate</th><th>Status</th>
                          </tr>
                        </thead>
                        <tbody>
                          {job.failures.map((f) => (
                            <tr key={f.rule_id}>
                              <td className="mono">{f.rule_id}</td>
                              <td><span className="type-tag">{f.rule_type}</span></td>
                              <td className="mono field-col">{f.field}</td>
                              <td className="num">{f.error_count.toLocaleString()}</td>
                              <td>
                                <div className="rate-bar-wrap">
                                  <div className="rate-bar" style={{ width: `${Math.min(f.error_rate, 100)}%` }} />
                                  <span className="rate-label">{f.error_rate.toFixed(1)}%</span>
                                </div>
                              </td>
                              <td><StatusBadge status="FAIL" /></td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                ) : (
                  <div className="all-pass">
                    <CheckCircle2 size={20} className="icon-green" />
                    All checks passed — data is clean!
                  </div>
                )}

                <div className="download-row">
                  <button className="btn btn-download" onClick={handleDownload}>
                    <Download size={15} /> Download Full Report (.xlsx)
                  </button>
                </div>
              </>
            )}
          </section>
        )}
      </main>
    </div>
  );
}
