"""
For each Rule, generate SQL or CUST checks.
Column names are resolved dynamically via meta['col_map'] — nothing is hardcoded.
"""

import re
from models import Rule
from ingestion import resolve_col
from typing import List, Dict, Any


def _p(msg: str):
    """Print safely — replace any character the terminal can't encode (e.g. ⚠ on Windows)."""
    safe = msg.encode("ascii", errors="replace").decode("ascii")
    try:
        print(safe, flush=True)
    except Exception:
        pass


def generate_checks(rules: List[Rule], meta: dict) -> List[Dict[str, Any]]:
    table = meta["first_table"]
    pk = meta["primary_key"]
    col_map = meta["col_map"]
    checks = []
    resolved_map = {}   # rule_col -> actual_col (for logging)
    missing_cols = set()

    for rule in rules:
        # Skip rows explicitly marked for review or with no valid column pairing
        if rule.rule_type and rule.rule_type.upper() in ("NEEDS_REVIEW", "REVIEW", "TBD", "N/A"):
            _p(f"  [SKIP] NEEDS_REVIEW: {rule.legacy_col} -> {rule.target_col}")
            continue

        # Skip rows where target col contains non-ASCII markers (e.g. ⚠ NO DS4 PAIR FOUND)
        raw_tc = str(rule.target_col or "")
        raw_lc = str(rule.legacy_col or "")
        if any(ord(c) > 127 for c in raw_tc) or raw_tc.startswith("(") or raw_tc == "nan":
            _p(f"  [SKIP] Invalid TARGET_COL (non-ASCII or placeholder): {raw_lc!r}")
            continue
        if raw_lc.startswith("(") or raw_lc.lower().startswith("none"):
            _p(f"  [SKIP] New S4 field (no ECC source): {raw_tc!r}")
            continue

        # Resolve actual column names in the preload
        lc = resolve_col(rule.legacy_col, col_map)
        tc = resolve_col(rule.target_col, col_map)

        # Track resolutions
        all_vals = set(v for k, v in col_map.items() if k != "__fuzzy_index__")
        if rule.legacy_col != lc:
            resolved_map[rule.legacy_col] = lc
        if rule.target_col != tc:
            resolved_map[rule.target_col] = tc
        if lc not in all_vals:
            missing_cols.add(rule.legacy_col)
        if tc not in all_vals:
            missing_cols.add(rule.target_col)

        # ── MANDATORY / NULL CHECK ────────────────────────────────────────────
        if rule.mandatory:
            checks.append({
                "rule_id": f"{tc}_NULL",
                "rule_type": "NULL",
                "field": tc,
                "check_type": "sql",
                "query": f"""
                    SELECT {pk} AS row_id, '{lc}' AS legacy_col, '{tc}' AS target_col,
                           {tc} AS target_value,
                           'NULL or missing - mandatory field' AS reason
                    FROM {table}
                    WHERE {tc} IS NULL OR TRIM(CAST({tc} AS VARCHAR)) = ''
                """,
                "error_message": f"{tc} is mandatory but null/blank",
            })

        # ── UNIQUE CHECK ──────────────────────────────────────────────────────
        if rule.unique:
            checks.append({
                "rule_id": f"{tc}_UNIQUE",
                "rule_type": "UNIQUE",
                "field": tc,
                "check_type": "sql",
                "query": f"""
                    SELECT {pk} AS row_id, '{tc}' AS target_col,
                           {tc} AS target_value,
                           COUNT(*) AS duplicate_count,
                           'Duplicate value - must be unique' AS reason
                    FROM {table}
                    WHERE {tc} IS NOT NULL
                    GROUP BY {pk}, {tc}
                    HAVING COUNT(*) > 1
                """,
                "error_message": f"{tc} has duplicate values",
            })

        # ── LENGTH CHECK ──────────────────────────────────────────────────────
        if rule.max_len:
            checks.append({
                "rule_id": f"{tc}_LEN",
                "rule_type": "LENGTH",
                "field": tc,
                "check_type": "sql",
                "query": f"""
                    SELECT {pk} AS row_id, '{tc}' AS target_col,
                           {tc} AS target_value,
                           LENGTH(TRIM(CAST({tc} AS VARCHAR))) AS actual_len,
                           'Exceeds max length {rule.max_len}' AS reason
                    FROM {table}
                    WHERE {tc} IS NOT NULL
                    AND LENGTH(TRIM(CAST({tc} AS VARCHAR))) > {rule.max_len}
                """,
                "error_message": f"{tc} exceeds max length {rule.max_len}",
            })

        # ── DTYPE: DATS (must be YYYYMMDD, 8 digits) ─────────────────────────
        if rule.dtype == "DATS":
            checks.append({
                "rule_id": f"{tc}_DATS",
                "rule_type": "DTYPE",
                "field": tc,
                "check_type": "sql",
                "query": f"""
                    SELECT {pk} AS row_id, '{tc}' AS target_col,
                           {tc} AS target_value,
                           'Must be YYYYMMDD (8 numeric chars)' AS reason
                    FROM {table}
                    WHERE {tc} IS NOT NULL
                    AND TRIM(CAST({tc} AS VARCHAR)) != ''
                    AND (
                        LENGTH(TRIM(CAST({tc} AS VARCHAR))) != 8
                        OR TRY_CAST(TRIM(CAST({tc} AS VARCHAR)) AS BIGINT) IS NULL
                    )
                """,
                "error_message": f"{tc} must be YYYYMMDD format",
            })

        # ── DOMAIN CHECK ──────────────────────────────────────────────────────
        if rule.domain:
            domain_list = ", ".join(f"'{v}'" for v in rule.domain)
            domain_desc = ", ".join(rule.domain)
            checks.append({
                "rule_id": f"{tc}_DOMAIN",
                "rule_type": "DOMAIN",
                "field": tc,
                "check_type": "sql",
                "query": f"""
                    SELECT {pk} AS row_id, '{tc}' AS target_col,
                           {tc} AS target_value,
                           'Not in allowed domain: {domain_desc}' AS reason
                    FROM {table}
                    WHERE {tc} IS NOT NULL
                    AND TRIM(CAST({tc} AS VARCHAR)) NOT IN ({domain_list})
                """,
                "error_message": f"{tc} must be one of: {domain_desc}",
            })

        # ── OTO CHECK ─────────────────────────────────────────────────────────
        if rule.rule_type == "OTO":
            checks.append({
                "rule_id": f"{tc}_OTO",
                "rule_type": "OTO",
                "field": tc,
                "check_type": "sql",
                "query": f"""
                    SELECT {pk} AS row_id, '{lc}' AS legacy_col, '{tc}' AS target_col,
                           {lc} AS legacy_value,
                           {tc} AS target_value,
                           'One-to-one mismatch: legacy and target differ' AS reason
                    FROM {table}
                    WHERE {lc} IS NOT NULL AND {tc} IS NOT NULL
                    AND TRIM(CAST({lc} AS VARCHAR)) != TRIM(CAST({tc} AS VARCHAR))
                """,
                "error_message": f"{lc} -> {tc}: values do not match",
            })

        # ── DEF CHECK ─────────────────────────────────────────────────────────
        elif rule.rule_type == "DEF":
            expected = extract_default_value(rule.rule_description)
            if expected:
                checks.append({
                    "rule_id": f"{tc}_DEF",
                    "rule_type": "DEF",
                    "field": tc,
                    "check_type": "sql",
                    "query": f"""
                        SELECT {pk} AS row_id, '{tc}' AS target_col,
                               {tc} AS target_value,
                               'Should be default value: {expected}' AS reason
                        FROM {table}
                        WHERE TRIM(CAST({tc} AS VARCHAR)) != '{expected}'
                        OR {tc} IS NULL
                    """,
                    "error_message": f"{tc} should always be '{expected}'",
                })

        # ── XREF CHECK ────────────────────────────────────────────────────────
        elif rule.rule_type == "XREF" and rule.xref_table:
            xref_key = rule.xref_table.upper()
            xref_suffix = xref_key[5:] if xref_key.startswith("XREF_") else xref_key
            xref_tname = _resolve_lookup_tname(
                f"xref_{clean_sql_name(xref_suffix)}",
                meta.get("xref_name_map", {}),
                prefix="xref_"
            )
            # Check 1: values that ARE in the XREF table but mapped to wrong DS4 value
            checks.append({
                "rule_id": f"{tc}_XREF",
                "rule_type": "XREF",
                "field": tc,
                "check_type": "sql",
                "query": f"""
                    SELECT p.{pk} AS row_id, '{lc}' AS legacy_col, '{tc}' AS target_col,
                           p.{lc} AS legacy_value,
                           p.{tc} AS target_value,
                           x.NEW_VALUE AS expected_value,
                           'XREF mapping mismatch: ECC value is in mapping table but DS4 value does not match expected' AS reason
                    FROM {table} p
                    INNER JOIN {xref_tname} x
                        ON TRIM(CAST(p.{lc} AS VARCHAR)) = TRIM(CAST(x.LEGACY_VALUE AS VARCHAR))
                    WHERE p.{lc} IS NOT NULL AND p.{tc} IS NOT NULL
                    AND TRIM(CAST(p.{tc} AS VARCHAR)) != TRIM(CAST(x.NEW_VALUE AS VARCHAR))
                """,
                "error_message": f"{lc} XREF transformation to {tc} is wrong",
            })
            # Check 2: ECC values not present in the XREF table at all (unmapped)
            checks.append({
                "rule_id": f"{tc}_XREF_UNMAPPED",
                "rule_type": "XREF",
                "field": tc,
                "check_type": "sql",
                "query": f"""
                    SELECT p.{pk} AS row_id, '{lc}' AS legacy_col, '{tc}' AS target_col,
                           p.{lc} AS legacy_value,
                           p.{tc} AS target_value,
                           NULL AS expected_value,
                           'XREF unmapped: ECC value has no entry in the mapping table' AS reason
                    FROM {table} p
                    LEFT JOIN {xref_tname} x
                        ON TRIM(CAST(p.{lc} AS VARCHAR)) = TRIM(CAST(x.LEGACY_VALUE AS VARCHAR))
                    WHERE p.{lc} IS NOT NULL
                    AND x.LEGACY_VALUE IS NULL
                """,
                "error_message": f"{lc} has values not covered in {rule.xref_table}",
            })

        # ── ENR CHECK ─────────────────────────────────────────────────────────
        elif rule.rule_type == "ENR" and rule.enr_table:
            enr_key = rule.enr_table.upper()
            enr_suffix = enr_key[4:] if enr_key.startswith("ENR_") else enr_key
            enr_tname = _resolve_lookup_tname(
                f"enr_{clean_sql_name(enr_suffix)}",
                meta.get("enr_name_map", {}),
                prefix="enr_"
            )
            # Check 1: key found in ENR table but DS4 value doesn't match enriched value
            checks.append({
                "rule_id": f"{tc}_ENR",
                "rule_type": "ENR",
                "field": tc,
                "check_type": "sql",
                "query": f"""
                    SELECT p.{pk} AS row_id, '{tc}' AS target_col,
                           p.{tc} AS target_value,
                           e.NEW_VALUE AS expected_value,
                           'Enrichment mismatch: key found in ENR table but DS4 value does not match' AS reason
                    FROM {table} p
                    INNER JOIN {enr_tname} e
                        ON TRIM(CAST(p.{pk} AS VARCHAR)) = TRIM(CAST(e.MASTER_KEY AS VARCHAR))
                    WHERE p.{pk} IS NOT NULL
                    AND TRIM(CAST(p.{tc} AS VARCHAR)) != TRIM(CAST(e.NEW_VALUE AS VARCHAR))
                """,
                "error_message": f"{tc} enrichment value does not match ENR table",
            })
            # Check 2: record key not present in ENR table at all
            checks.append({
                "rule_id": f"{tc}_ENR_MISSING",
                "rule_type": "ENR",
                "field": tc,
                "check_type": "sql",
                "query": f"""
                    SELECT p.{pk} AS row_id, '{tc}' AS target_col,
                           p.{tc} AS target_value,
                           NULL AS expected_value,
                           'ENR missing: record key not found in enrichment table' AS reason
                    FROM {table} p
                    LEFT JOIN {enr_tname} e
                        ON TRIM(CAST(p.{pk} AS VARCHAR)) = TRIM(CAST(e.MASTER_KEY AS VARCHAR))
                    WHERE p.{pk} IS NOT NULL
                    AND e.MASTER_KEY IS NULL
                """,
                "error_message": f"{pk} has records not covered in {rule.enr_table}",
            })

        # ── CUST: deferred to Claude ──────────────────────────────────────────
        elif rule.rule_type == "CUST":
            checks.append({
                "rule_id": f"{tc}_CUST",
                "rule_type": "CUST",
                "field": tc,
                "check_type": "cust",
                "query": None,
                "fn": None,
                "rule_description": rule.rule_description,
                "legacy_col": lc,
                "target_col": tc,
                "table": table,
                "pk": pk,
                "error_message": f"{tc} custom rule violation",
            })

    if resolved_map:
        _p(f"  [COL RESOLVED] Auto-matched {len(resolved_map)} abbreviated column names:")
        for orig, actual in sorted(resolved_map.items()):
            _p(f"    {orig} -> {actual}")
    if missing_cols:
        _p(f"  [WARN] Columns not found in preload (checks will SKIP): {missing_cols}")

    return checks


def clean_sql_name(s: str) -> str:
    return re.sub(r"[^a-z0-9_]", "_", s.lower()).strip("_")


def _resolve_lookup_tname(desired: str, name_map: dict, prefix: str) -> str:
    """
    Resolve a DuckDB lookup table name, handling Excel 31-char sheet name truncation.
    desired  = what we want, e.g. "xref_distribution_chain_specific_material_status"
    name_map = {clean_suffix: actual_tname} built from what was actually registered
    Returns the best matching registered table name, or desired (will SKIP at query time).
    """
    if not name_map:
        return desired

    suffix_desired = desired[len(prefix):]  # strip prefix

    # 1. Exact match
    if suffix_desired in name_map:
        return name_map[suffix_desired]

    # 2. Registered name is a prefix of desired (truncation case)
    for registered_suffix, tname in name_map.items():
        if suffix_desired.startswith(registered_suffix) or registered_suffix.startswith(suffix_desired[:20]):
            return tname

    # 3. Fuzzy: highest token overlap
    from difflib import SequenceMatcher
    best, best_score = desired, 0.0
    for registered_suffix, tname in name_map.items():
        score = SequenceMatcher(None, suffix_desired, registered_suffix).ratio()
        if score > best_score:
            best_score = score
            best = tname
    return best if best_score > 0.5 else desired


def extract_default_value(description: str) -> str:
    """Extract expected default value from rule description."""
    if not description:
        return None
    patterns = [
        r"always\s+set\s+to\s+['\"]([^'\"]+)['\"]",
        r"=\s*['\"]([^'\"]+)['\"]",
        r"always\s+['\"]?([A-Z0-9]{1,10})['\"]?",
        r"default\s+(?:value\s+|to\s+)['\"]?([A-Z0-9]{1,10})['\"]?",
    ]
    for pat in patterns:
        m = re.search(pat, description, re.IGNORECASE)
        if m:
            return m.group(1).strip()
    return None
