"""
Parse Rule_File from either .xlsx (sheet: Rule_File) or .docx (first table).
Returns list of Rule objects. Column names are read from the file — never hardcoded.
"""

import pandas as pd
from pathlib import Path
from models import Rule
from typing import List


def parse_rules(rule_file_path: str) -> List[Rule]:
    ext = Path(rule_file_path).suffix.lower()

    if ext in (".xlsx", ".xls"):
        # Row 0 may be a title row — detect by checking if row 1 has the expected headers
        df_probe = pd.read_excel(rule_file_path, sheet_name="Rule_File", header=None, nrows=2, dtype=str)
        row0_vals = [str(v).strip().upper() for v in df_probe.iloc[0].tolist() if pd.notna(v)]
        row1_vals = [str(v).strip().upper() for v in df_probe.iloc[1].tolist() if pd.notna(v)]
        has_title_row = "LEGACY_COL" not in row0_vals and "LEGACY_COL" in row1_vals
        header_row = 1 if has_title_row else 0
        df = pd.read_excel(rule_file_path, sheet_name="Rule_File", header=header_row, dtype=str)
    elif ext == ".docx":
        df = _parse_docx_rule_table(rule_file_path)
    else:
        raise ValueError(f"Unsupported rule file format: {ext}. Use .xlsx or .docx")

    df.columns = [c.strip().upper().replace(" ", "_") for c in df.columns]
    df = df.dropna(subset=["LEGACY_COL", "RULE_TYPE"])
    df = df[df["LEGACY_COL"].str.strip() != ""]
    df = df[df["RULE_TYPE"].str.strip() != ""]

    rules = []
    for _, row in df.iterrows():
        domain = None
        raw_domain = row.get("DOMAIN", "")
        if pd.notna(raw_domain) and str(raw_domain).strip():
            domain = [v.strip() for v in str(raw_domain).split(",") if v.strip()]

        def _int(val):
            try:
                v = str(val).strip()
                return int(float(v)) if v and v.lower() not in ("nan", "") else None
            except Exception:
                return None

        def _str(val):
            v = str(val).strip() if pd.notna(val) else None
            return v if v and v.lower() != "nan" else None

        def _bool_yes(val):
            return str(val).strip().upper() == "YES" if pd.notna(val) else False

        rules.append(Rule(
            legacy_col=str(row["LEGACY_COL"]).strip(),
            target_col=str(row["TARGET_COL"]).strip(),
            rule_type=str(row["RULE_TYPE"]).strip().upper(),
            mandatory=_bool_yes(row.get("MANDATORY")),
            max_len=_int(row.get("MAX_LEN")),
            dtype=_str(row.get("DTYPE")),
            domain=domain,
            unique=_bool_yes(row.get("UNIQUE")),
            decimal=_int(row.get("DECIMAL")),
            xref_table=_str(row.get("XREF_TABLE")),
            enr_table=_str(row.get("ENR_TABLE")),
            rule_description=_str(row.get("RULE_DESCRIPTION")),
        ))
    return rules


def _parse_docx_rule_table(path: str) -> pd.DataFrame:
    """Extract the first table from a docx as a DataFrame (that's the Rule_File table)."""
    from docx import Document

    doc = Document(path)
    if not doc.tables:
        raise ValueError("No tables found in docx rule file")

    tbl = doc.tables[0]
    rows = [[cell.text.strip() for cell in row.cells] for row in tbl.rows]
    if not rows:
        raise ValueError("Rule_File table is empty in docx")

    headers = rows[0]
    data = rows[1:]
    df = pd.DataFrame(data, columns=headers)
    df.replace("", None, inplace=True)
    return df
