"""
Load rule file (xlsx or docx) and preload (xlsx) into DuckDB.
- Multi-sheet preloads: each sheet becomes a separate DuckDB table.
- Auto-detect primary key column.
- Strip whitespace from all string columns.
- Replace empty strings with None.
- Register XREF and ENR lookup tables from rule file.
- Build a column map to normalize _S4 → _DS4 (or whatever target suffix the preload uses).
"""

import duckdb
import pandas as pd
import re
from pathlib import Path
from typing import Tuple


def load_all(rule_file_path: str, preload_path: str) -> Tuple[duckdb.DuckDBPyConnection, dict]:
    conn = duckdb.connect(":memory:")

    # ── Load preload sheets ───────────────────────────────────────────────────
    xl_preload = pd.ExcelFile(preload_path)
    preload_tables = {}
    all_col_sets = []
    dfs = {}

    for sheet in xl_preload.sheet_names:
        df = pd.read_excel(xl_preload, sheet_name=sheet, dtype=str)
        df.columns = [clean_col(c) for c in df.columns]
        df = df.apply(lambda col: col.map(lambda x: x.strip() if isinstance(x, str) else x))
        df.replace("", None, inplace=True)
        tname = f"preload_{clean_col(sheet)}"
        conn.register(tname, df)
        preload_tables[sheet] = tname
        all_col_sets.append(set(df.columns))
        dfs[tname] = df

    if len(all_col_sets) > 1:
        common = all_col_sets[0].intersection(*all_col_sets[1:])
    else:
        common = all_col_sets[0]

    primary_key = detect_primary_key(common)
    first_table = list(preload_tables.values())[0]
    first_df = dfs[first_table]

    # Build column normalizer: maps rule-file col names → actual preload col names
    col_map = build_col_map(first_df.columns.tolist())

    # ── Load XREF and ENR from rule file ─────────────────────────────────────
    xref_tables, enr_tables = load_lookup_tables(rule_file_path, conn)

    if primary_key:
        try:
            conn.execute(f"CREATE INDEX idx_pk ON {first_table}({primary_key})")
        except Exception:
            pass

    total_rows = conn.execute(f"SELECT COUNT(*) FROM {first_table}").fetchone()[0]

    xref_name_map = getattr(load_lookup_tables, "_last_xref_name_map", {})
    enr_name_map  = getattr(load_lookup_tables, "_last_enr_name_map", {})

    return conn, {
        "preload_tables": preload_tables,
        "xref_tables": xref_tables,
        "enr_tables": enr_tables,
        "xref_name_map": xref_name_map,
        "enr_name_map": enr_name_map,
        "primary_key": primary_key,
        "total_rows": total_rows,
        "first_table": first_table,
        "col_map": col_map,
        "dfs": dfs,
    }


def load_lookup_tables(rule_file_path: str, conn: duckdb.DuckDBPyConnection) -> tuple:
    """Load XREF and ENR tables from either .xlsx or .docx rule file."""
    ext = Path(rule_file_path).suffix.lower()
    xref_tables = {}
    enr_tables = {}

    if ext in (".xlsx", ".xls"):
        xl = pd.ExcelFile(rule_file_path)
        for sheet in xl.sheet_names:
            su = sheet.upper()
            if su.startswith("XREF_") or su.startswith("ENR_"):
                # Detect title row: if row 0 col 0 is the sheet name itself, headers are on row 1
                probe = pd.read_excel(xl, sheet_name=sheet, header=None, nrows=2, dtype=str)
                r0_val = str(probe.iloc[0, 0]).strip().upper() if len(probe) > 0 else ""
                has_title = r0_val in (su, sheet.upper()) or r0_val.startswith("XREF_") or r0_val.startswith("ENR_")
                hdr = 1 if has_title else 0

                df = pd.read_excel(xl, sheet_name=sheet, header=hdr, dtype=str)
                df = df.apply(lambda col: col.map(lambda x: x.strip() if isinstance(x, str) else x))
                df.replace("", None, inplace=True)

                if su.startswith("XREF_"):
                    df.columns = ["LEGACY_VALUE", "NEW_VALUE"] + list(df.columns[2:])
                    df = df.dropna(subset=["LEGACY_VALUE"])
                    # Register under the sheet's clean name
                    suffix = su[5:]  # strip XREF_
                    tname = f"xref_{clean_col(suffix).lower()}"
                    conn.register(tname, df)
                    xref_tables[su] = {"df": df, "tname": tname}
                    # Also register any truncated-name alias (Excel caps sheet names at 31 chars)
                    # The rule file may reference the full long name — register that too
                    # (handled dynamically in check_generator via xref_name_map)

                elif su.startswith("ENR_"):
                    df.columns = ["MASTER_KEY", "NEW_VALUE"] + list(df.columns[2:])
                    df = df.dropna(subset=["MASTER_KEY"])
                    suffix = su[4:]  # strip ENR_
                    tname = f"enr_{clean_col(suffix).lower()}"
                    conn.register(tname, df)
                    enr_tables[su] = {"df": df, "tname": tname}

        # Build a lookup: clean_col(xref_suffix) -> actual tname  (for truncated name matching)
        xref_name_map = {}
        for k, v in xref_tables.items():
            clean = clean_col(k[5:]).lower()  # e.g. xref_distribution_chain_s -> distribution_chain_s
            xref_name_map[clean] = v["tname"]
        enr_name_map = {}
        for k, v in enr_tables.items():
            clean = clean_col(k[4:]).lower()
            enr_name_map[clean] = v["tname"]

        # Flatten to {sheet_key: df} for backward compat
        xref_tables = {k: v["df"] for k, v in xref_tables.items()}
        enr_tables  = {k: v["df"] for k, v in enr_tables.items()}

        # Store name maps on a simple wrapper so load_all can pick them up
        load_lookup_tables._last_xref_name_map = xref_name_map
        load_lookup_tables._last_enr_name_map  = enr_name_map

    elif ext == ".docx":
        from docx import Document
        from docx.oxml.ns import qn

        doc = Document(rule_file_path)
        body = doc.element.body
        table_idx = 0
        pending_label = None

        for child in body:
            tag = child.tag.split("}")[-1]
            if tag == "p":
                parts = [r.text for r in child.iter(qn("w:t")) if r.text]
                text = "".join(parts).strip()
                # Look for "Sheet: XREF_FOO" or "Sheet: ENR_FOO" patterns
                m = re.search(r"(XREF_\w+|ENR_\w+)", text, re.IGNORECASE)
                if m:
                    pending_label = m.group(1).upper()
            elif tag == "tbl":
                if table_idx > 0 and pending_label:  # skip table 0 (Rule_File)
                    rows = []
                    tbl_obj = doc.tables[table_idx]
                    for r in tbl_obj.rows:
                        rows.append([c.text.strip() for c in r.cells])

                    if rows:
                        headers = rows[0]
                        data = rows[1:]
                        df = pd.DataFrame(data, columns=headers)
                        df.replace("", None, inplace=True)
                        df = df.dropna(how="all")

                        if pending_label.startswith("XREF_"):
                            # Normalize to two cols: LEGACY_VALUE, NEW_VALUE
                            df.columns = ["LEGACY_VALUE", "NEW_VALUE"]
                            df = df.dropna(subset=["LEGACY_VALUE"])
                            df = df.apply(lambda col: col.map(lambda x: x.strip() if isinstance(x, str) else x))
                            tname = f"xref_{clean_col(pending_label[5:]).lower()}"
                            conn.register(tname, df)
                            xref_tables[pending_label] = df

                        elif pending_label.startswith("ENR_"):
                            # First col is MASTER_KEY (may have extra text like "MASTER_KEY (MATNR)")
                            df.columns = ["MASTER_KEY", "NEW_VALUE"]
                            df = df.dropna(subset=["MASTER_KEY"])
                            df = df.apply(lambda col: col.map(lambda x: x.strip() if isinstance(x, str) else x))
                            tname = f"enr_{clean_col(pending_label[4:]).lower()}"
                            conn.register(tname, df)
                            enr_tables[pending_label] = df

                    pending_label = None
                table_idx += 1

    return xref_tables, enr_tables


def build_col_map(preload_cols: list) -> dict:
    """
    Build a mapping from any variant of a column name to its actual name in the preload.

    Strategy (in priority order):
    1. Exact match
    2. _S4 <-> _DS4 suffix swap
    3. Fuzzy base-name match within same suffix group
       e.g. BASE_UOM_ECC -> BASE_UNIT_OF_MEASURE_ECC
    Returns {lookup_key: actual_preload_col}
    """
    col_map = {}

    # Split preload cols by suffix group
    suffix_groups = {}  # suffix -> [(base, full_col)]
    for col in preload_cols:
        col_map[col] = col  # exact match always wins
        base, suffix = _split_suffix(col)
        suffix_groups.setdefault(suffix, []).append((base, col))

    # Add _S4 <-> _DS4 swaps
    for col in preload_cols:
        base, suffix = _split_suffix(col)
        if suffix == "_DS4":
            col_map[base + "_S4"] = col
        elif suffix == "_S4":
            col_map[base + "_DS4"] = col

    # Build fuzzy lookup index per suffix
    # For any unknown col, strip suffix, fuzzy-match against same-suffix preload bases
    _fuzzy_index = {}  # suffix -> [(base, full_col)]
    for suffix, entries in suffix_groups.items():
        _fuzzy_index[suffix] = entries

    col_map["__fuzzy_index__"] = _fuzzy_index
    return col_map


def _split_suffix(col: str):
    """Split column into (base, suffix) where suffix is _ECC, _DS4, _S4, _STATUS, etc."""
    for suffix in ("_STATUS", "_ECC", "_DS4", "_S4"):
        if col.upper().endswith(suffix):
            return col[: -len(suffix)], suffix
    return col, ""


# SAP common abbreviations -> expanded tokens for fuzzy matching
_SAP_ABBREVS = {
    "UOM":     ["UNIT", "OF", "MEASURE"],
    "XPLANT":  ["CROSS", "PLANT"],
    "NO":      ["NUMBER"],
    "NUM":     ["NUMBER"],
    "DESC":    ["DESCRIPTION"],
    "GRP":     ["GROUP"],
    "GR":      ["GROUP"],
    "ORG":     ["ORGANIZATION"],
    "MATL":    ["MATERIAL"],
    "MAT":     ["MATERIAL"],
    "LANG":    ["LANGUAGE"],
    "QTY":     ["QUANTITY"],
    "WGT":     ["WEIGHT"],
    "VOL":     ["VOLUME"],
    "BOM":     ["BILL", "OF", "MATERIALS"],
    "DISTR":   ["DISTRIBUTION"],
    "PUR":     ["PURCHASE", "PURCHASING"],
    "IND":     ["INDUSTRY", "INDICATOR"],
    "STAT":    ["STATUS"],
    "VAL":     ["VALUE", "VALID"],
    "FROM":    ["FROM"],
    "DT":      ["DATE"],
    "UNT":     ["UNIT"],
    "MFR":     ["MANUFACTURER"],
    "PKG":     ["PACKAGING"],
    "TRANS":   ["TRANSPORTATION"],
    "TEMP":    ["TEMPERATURE"],
    "MIN":     ["MINIMUM"],
    "MAX":     ["MAXIMUM"],
    "STG":     ["STORAGE"],
    "COND":    ["CONDITIONS"],
    "SHF":     ["SHELF"],
    "PERC":    ["PERCENTAGE"],
    "PCT":     ["PERCENTAGE"],
    "REF":     ["REFERENCE"],
    "CAT":     ["CATEGORY"],
    "CATEG":   ["CATEGORY"],
    "INTL":    ["INTERNATIONAL"],
    "MGMT":    ["MANAGEMENT"],
    "MGMNT":   ["MANAGEMENT"],
    "CHN":     ["CHAIN"],
    "BATC":    ["BATCH"],
    "BTCH":    ["BATCH"],
    "CTRL":    ["CONTROL"],
    "CTR":     ["CENTER"],
    "CTL":     ["CONTROL"],
    "PROD":    ["PRODUCT"],
    "HIER":    ["HIERARCHY"],
    "SER":     ["SERIAL"],
    "REQ":     ["REQUIREMENT"],
    "REQMT":   ["REQUIREMENT"],
    "REQMNT":  ["REQUIREMENT"],
    "CALC":    ["CALCULATION"],
    "HLTH":    ["HEALTH"],
    "HLTH":    ["HEALTH"],
    "PROC":    ["PROCUREMENT", "PROCESS"],
    "PURCH":   ["PURCHASE", "PURCHASING"],
    "OBJ":     ["OBJECT"],
    "SCHED":   ["SCHEDULE"],
    "ITM":     ["ITEM"],
    "ITEM":    ["ITEM"],
    "GEN":     ["GENERAL"],
    "GENL":    ["GENERAL"],
    "CATGP":   ["CATEGORY", "GROUP"],
}


def _expand_tokens(tokens: list) -> list:
    """Expand SAP abbreviation tokens to their full words."""
    expanded = []
    for t in tokens:
        expanded.extend(_SAP_ABBREVS.get(t, [t]))
    return expanded


def _fuzzy_score(query: str, candidate: str) -> float:
    """
    Score how well query abbreviates candidate.
    E.g. BASE_UOM vs BASE_UNIT_OF_MEASURE -> high score
    Uses: token overlap with SAP abbreviation expansion + sequence similarity.
    """
    from difflib import SequenceMatcher

    q_tokens_raw = query.upper().split("_")
    c_tokens_raw = candidate.upper().split("_")

    # Expand abbreviations
    q_tokens = _expand_tokens(q_tokens_raw)
    c_tokens = _expand_tokens(c_tokens_raw)

    # Token overlap: how many query tokens appear in candidate tokens
    c_set = set(c_tokens)
    q_set = set(q_tokens)
    overlap = len(q_set & c_set)
    token_score = overlap / max(len(q_set), len(c_set), 1)

    # Prefix match: query tokens that are prefixes of candidate tokens
    prefix_matched = 0
    for qt in q_tokens:
        for ct in c_tokens:
            if ct.startswith(qt) or qt == ct:
                prefix_matched += 1
                break
    prefix_score = prefix_matched / max(len(q_tokens), 1)

    # Sequence similarity on raw strings (no underscores)
    q_str = "".join(q_tokens)
    c_str = "".join(c_tokens)
    seq_score = SequenceMatcher(None, q_str, c_str).ratio()

    # Combined score — token overlap is most reliable
    return 0.5 * token_score + 0.3 * prefix_score + 0.2 * seq_score


def resolve_col(col_name: str, col_map: dict) -> str:
    """
    Resolve a rule-file column name to its actual preload column name.
    Falls back to fuzzy matching if no exact/swap match found.
    Returns (resolved_col, was_fuzzy_match).
    """
    # 1. Exact match
    if col_name in col_map and col_name != "__fuzzy_index__":
        return col_map[col_name]

    # 2. Case-insensitive exact
    upper = col_name.upper()
    for k, v in col_map.items():
        if k != "__fuzzy_index__" and k.upper() == upper:
            return v

    # 3. Fuzzy: find best preload col with same suffix
    fuzzy_index = col_map.get("__fuzzy_index__", {})
    base, suffix = _split_suffix(col_name)

    # Try exact suffix first, then swap _S4/_DS4
    candidate_suffixes = [suffix]
    if suffix == "_S4":
        candidate_suffixes.append("_DS4")
    elif suffix == "_DS4":
        candidate_suffixes.append("_S4")

    best_col = None
    best_score = 0.0

    for sfx in candidate_suffixes:
        entries = fuzzy_index.get(sfx, [])
        for cand_base, cand_full in entries:
            score = _fuzzy_score(base, cand_base)
            if score > best_score:
                best_score = score
                best_col = cand_full

    FUZZY_THRESHOLD = 0.40
    if best_col and best_score >= FUZZY_THRESHOLD:
        return best_col

    return col_name  # unresolvable — will SKIP at query time


def clean_col(c: str) -> str:
    return re.sub(r"[^A-Z0-9_]", "_", str(c).upper().strip()).strip("_")


def detect_primary_key(common_cols: set) -> str:
    from constants import PK_PATTERNS
    # Prefer _ECC suffix, then _DS4, then anything
    for pat in PK_PATTERNS:
        for suffix in ("_ECC", "_DS4", "_S4", ""):
            for col in sorted(common_cols):
                if pat in col and col.endswith(suffix) and "STATUS" not in col:
                    return col
    # Fallback: first non-status col
    non_status = sorted(c for c in common_cols if "STATUS" not in c)
    return non_status[0] if non_status else sorted(common_cols)[0]
