"""
CLI entry point.
Usage: python main.py --rule-file rule_file.xlsx --preload preload.xlsx --output report.xlsx
"""

import argparse
import sys
import os

# Ensure local imports work when run from any directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from ingestion import load_all
from rule_parser import parse_rules
from check_generator import generate_checks
from executor import run_all_checks
from report_builder import build_report


def run(rule_file: str, preload: str, output: str):
    print("=" * 60)
    print("SAP Migration Validation Engine")
    print("=" * 60)

    # Step 1: Ingest
    print("\n[1/4] Loading files into DuckDB...")
    conn, meta = load_all(rule_file, preload)
    print(f"  Preload: {meta['total_rows']} rows | Primary key: {meta['primary_key']}")
    print(f"  XREF tables: {list(meta['xref_tables'].keys())}")
    print(f"  ENR tables:  {list(meta['enr_tables'].keys())}")

    # Step 2: Parse rules
    print("\n[2/4] Parsing rule file...")
    rules = parse_rules(rule_file)
    print(f"  {len(rules)} rules loaded")
    for rt in ["OTO", "DEF", "XREF", "ENR", "CUST"]:
        n = sum(1 for r in rules if r.rule_type == rt)
        if n:
            print(f"    {rt}: {n}")

    # Step 3: Generate checks
    print("\n[3/4] Generating validation checks...")
    checks = generate_checks(rules, meta)
    print(f"  {len(checks)} checks generated (including null, length, dtype, domain)")
    cust_count = sum(1 for c in checks if c["check_type"] == "cust")
    if cust_count:
        print(f"  {cust_count} CUST checks will call Claude API")

    # Step 4: Execute
    print("\n[4/4] Running validation...")
    xl = pd.ExcelFile(preload)
    df_preload = pd.read_excel(xl, sheet_name=xl.sheet_names[0])
    df_preload.columns = [c.upper().strip().replace(" ", "_") for c in df_preload.columns]

    results = run_all_checks(conn, checks, meta, df_preload)

    # Print summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    pass_n = sum(1 for r in results if r.status == "PASS")
    fail_n = sum(1 for r in results if r.status == "FAIL")
    skip_n = sum(1 for r in results if r.status == "SKIP")
    total_errors = sum(r.error_count for r in results)
    print(f"  PASS:         {pass_n}")
    print(f"  FAIL:         {fail_n}")
    print(f"  SKIP:         {skip_n}")
    print(f"  Total errors: {total_errors}")

    for r in results:
        if r.status == "FAIL":
            print(f"  FAIL {r.rule_id}: {r.error_count} errors ({r.error_rate:.1f}%)")

    # Build report
    build_report(results, output, meta["total_rows"])
    print(f"\nDone. Report: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SAP Migration Validation Engine")
    parser.add_argument("--rule-file", required=True, help="Path to rule file Excel")
    parser.add_argument("--preload", required=True, help="Path to preload Excel")
    parser.add_argument("--output", default="validation_report.xlsx", help="Output report path")
    args = parser.parse_args()
    run(args.rule_file, args.preload, args.output)
