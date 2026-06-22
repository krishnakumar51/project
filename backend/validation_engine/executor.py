import duckdb
import pandas as pd
from models import CheckResult
from typing import List, Dict, Any
from custom_rule_agent import generate_custom_check

ERROR_CAP = 1000


def run_all_checks(
    conn: duckdb.DuckDBPyConnection,
    checks: List[Dict[str, Any]],
    meta: dict,
    df_preload: pd.DataFrame,
    log=None,          # optional callback: log(msg) appended to job progress
) -> List[CheckResult]:

    def _log(msg: str):
        print(msg)
        if log:
            log(msg)

    results = []
    table = meta["first_table"]
    table_cols = list(df_preload.columns)
    total_checks = len(checks)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS validation_errors (
            rule_id VARCHAR, rule_type VARCHAR, field VARCHAR,
            row_id VARCHAR, legacy_value VARCHAR, target_value VARCHAR,
            expected_value VARCHAR, reason VARCHAR
        )
    """)

    for idx, check in enumerate(checks, 1):
        rule_id = check["rule_id"]
        _log(f"[{idx}/{total_checks}] {check['rule_type']:8s} | {rule_id}")

        # --- CUST: generate Python function via Claude ---
        if check["check_type"] == "cust":
            fn = generate_custom_check(
                check.get("rule_description", ""),
                check.get("legacy_col", ""),
                check.get("target_col", ""),
                table_cols,
            )
            if fn is None:
                results.append(CheckResult(
                    rule_id=rule_id, rule_type="CUST", field=check["field"],
                    total_checked=len(df_preload), error_count=0, error_rate=0.0,
                    status="SKIP", errors=[], remarks="Custom rule generation failed after 3 retries"
                ))
                continue

            try:
                mask = ~df_preload.apply(fn, axis=1)
                error_rows = df_preload[mask]
                pk = meta["primary_key"]
                tc = check["target_col"]
                errors = error_rows.head(ERROR_CAP).apply(
                    lambda r: {
                        "row_id": str(r.get(pk, "") if isinstance(r, dict) else r[pk] if pk in r.index else ""),
                        "target_value": str(r.get(tc, "") if isinstance(r, dict) else r[tc] if tc in r.index else ""),
                        "reason": check["error_message"]
                    }, axis=1
                ).tolist()
                n = len(error_rows)
                results.append(CheckResult(
                    rule_id=rule_id, rule_type="CUST", field=check["field"],
                    total_checked=len(df_preload), error_count=n,
                    error_rate=round(n / len(df_preload) * 100, 2),
                    status="FAIL" if n > 0 else "PASS",
                    errors=errors,
                    remarks=f"{n} rows failed custom rule. {'Showing first 1000.' if n > ERROR_CAP else ''}"
                ))
            except Exception as e:
                results.append(CheckResult(
                    rule_id=rule_id, rule_type="CUST", field=check["field"],
                    total_checked=0, error_count=0, error_rate=0.0,
                    status="SKIP", errors=[], remarks=f"Execution error: {e}"
                ))
            continue

        # --- SQL checks ---
        if not check.get("query"):
            continue

        try:
            rows = conn.execute(check["query"]).fetchdf()
            n = len(rows)
            errors = rows.head(ERROR_CAP).to_dict("records")

            if n > 0:
                for row in errors:
                    conn.execute("""
                        INSERT INTO validation_errors VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """, [
                        rule_id, check["rule_type"], check["field"],
                        str(row.get("row_id", "")),
                        str(row.get("legacy_value", row.get("target_value", ""))),
                        str(row.get("target_value", "")),
                        str(row.get("expected_value", "")),
                        str(row.get("reason", check["error_message"])),
                    ])

            total = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            status = "FAIL" if n > 0 else "PASS"
            rate = round(n / total * 100, 2) if total > 0 else 0.0
            _log(f"         -> {status}  {n} errors / {total} rows ({rate:.1f}%)")
            results.append(CheckResult(
                rule_id=rule_id, rule_type=check["rule_type"], field=check["field"],
                total_checked=total, error_count=n,
                error_rate=rate,
                status=status,
                errors=errors,
                remarks=f"{n} errors found. {'Showing first 1000.' if n > ERROR_CAP else 'All shown.'}"
            ))

        except Exception as e:
            _log(f"         -> SKIP  Query error: {e}")
            results.append(CheckResult(
                rule_id=rule_id, rule_type=check["rule_type"], field=check["field"],
                total_checked=0, error_count=0, error_rate=0.0,
                status="SKIP", errors=[], remarks=f"Query error: {e}"
            ))

    return results
