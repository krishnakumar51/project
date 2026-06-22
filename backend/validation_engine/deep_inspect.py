import pandas as pd
import sys
sys.stdout.reconfigure(encoding='utf-8')

for i in ['2', '3', '4']:
    rf_path = f'../sample_data/Rule_File_example_{i}.xlsx'
    xl = pd.ExcelFile(rf_path)

    print(f'\n{"="*70}')
    print(f'Rule_File_example_{i}.xlsx — RAW FIRST 5 ROWS (no header assumed)')
    print(f'{"="*70}')
    df_raw = pd.read_excel(xl, sheet_name='Rule_File', header=None, nrows=5, dtype=str)
    for idx, row in df_raw.iterrows():
        print(f'  Row {idx}: {row.tolist()}')

    print(f'\n--- Trying header=1 ---')
    df_h1 = pd.read_excel(xl, sheet_name='Rule_File', header=1, dtype=str)
    df_h1.columns = [c.strip().upper().replace(' ', '_') for c in df_h1.columns]
    # Drop rows where LEGACY_COL is NaN
    if 'LEGACY_COL' in df_h1.columns:
        df_h1 = df_h1.dropna(subset=['LEGACY_COL'])
        print(f'  Columns: {list(df_h1.columns)}')
        print(f'  Data rows after drop: {len(df_h1)}')
        print(f'  Rule types: {df_h1["RULE_TYPE"].dropna().unique().tolist() if "RULE_TYPE" in df_h1.columns else "NO RULE_TYPE COL"}')
        print(f'  First 3 rows:')
        for _, row in df_h1.head(3).iterrows():
            print(f'    LEGACY={row.get("LEGACY_COL","")} | TARGET={row.get("TARGET_COL","")} | TYPE={row.get("RULE_TYPE","")} | MAND={row.get("MANDATORY","")} | XREF={row.get("XREF_TABLE","")}')
    else:
        print(f'  LEGACY_COL not found. Columns: {list(df_h1.columns[:6])}')

    print(f'\n--- XREF sheets structure (first 3 rows raw) ---')
    for sheet in xl.sheet_names:
        if sheet.startswith('XREF_') or sheet.startswith('ENR_'):
            df_xraw = pd.read_excel(xl, sheet_name=sheet, header=None, nrows=3, dtype=str)
            print(f'  Sheet "{sheet}":')
            for idx, row in df_xraw.iterrows():
                print(f'    Row {idx}: {row.tolist()}')
