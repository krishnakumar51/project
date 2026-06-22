import pandas as pd
import sys
sys.stdout.reconfigure(encoding='utf-8')

for i in ['2', '3', '4']:
    rf_path = f'../sample_data/Rule_File_example_{i}.xlsx'
    pl_path = f'../sample_data/example_{i}.xlsx'

    print(f'{"="*60}')
    print(f'RULE FILE: Rule_File_example_{i}.xlsx')
    xl_rf = pd.ExcelFile(rf_path)
    print(f'  Sheets: {xl_rf.sheet_names}')
    df_rules = pd.read_excel(xl_rf, sheet_name='Rule_File', dtype=str)
    df_rules.columns = [c.strip().upper().replace(' ', '_') for c in df_rules.columns]
    print(f'  Rule columns: {list(df_rules.columns)}')
    print(f'  Rule rows: {len(df_rules)}')
    rt_col = [c for c in df_rules.columns if 'RULE_TYPE' in c or 'RULE' in c][0]
    print(f'  Rule types present: {df_rules[rt_col].dropna().unique().tolist()}')
    for sheet in xl_rf.sheet_names:
        if sheet != 'Rule_File':
            dfx = pd.read_excel(xl_rf, sheet_name=sheet, dtype=str)
            print(f'  Lookup sheet "{sheet}": {len(dfx)} rows, cols={list(dfx.columns)}')

    print()
    print(f'PRELOAD: example_{i}.xlsx')
    xl_pl = pd.ExcelFile(pl_path)
    print(f'  Sheets: {xl_pl.sheet_names}')
    for sheet in xl_pl.sheet_names:
        df_pl = pd.read_excel(xl_pl, sheet_name=sheet, nrows=2, dtype=str)
        cols = list(df_pl.columns)
        print(f'  Sheet "{sheet}": {len(pd.read_excel(xl_pl, sheet_name=sheet, dtype=str))} rows, {len(cols)} cols')
        print(f'    First few cols: {cols[:8]}')
        print(f'    Last few cols:  {cols[-4:]}')
    print()
