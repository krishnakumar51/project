import sys, pandas as pd
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.path.insert(0, '.')
from ingestion import load_all
from rule_parser import parse_rules
from check_generator import generate_checks
import duckdb

reports = [
    ('ex2_FIXED', r'D:\Downloads\Rule_File_example_2_FIXED.xlsx', '../sample_data/example_2.xlsx',
     r'D:\Downloads\validation_Rule_File_example_2_FIXED_example_2.xlsx'),
    ('ex3_FIXED', r'D:\Downloads\Rule_File_example_3_FIXED.xlsx', '../sample_data/example_3.xlsx',
     r'D:\Downloads\validation_Rule_File_example_3_FIXED_example_3.xlsx'),
    ('ex4_FIXED', r'D:\Downloads\Rule_File_example_4_FIXED.xlsx', '../sample_data/example_4.xlsx',
     r'D:\Downloads\validation_Rule_File_example_4_FIXED_example_4.xlsx'),
]

for name, rule_f, data_f, report_f in reports:
    xl = pd.ExcelFile(report_f)
    df = pd.read_excel(xl, sheet_name='Summary', header=None, dtype=str)
    for i, row in df.iterrows():
        if 'Check ID' in str(row.values):
            header_row = i
            break
    df = pd.read_excel(xl, sheet_name='Summary', header=header_row, dtype=str)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(subset=['Check ID'])
    df = df[df['Check ID'].str.strip() != '']
    df['Errors'] = pd.to_numeric(df['Errors'], errors='coerce').fillna(0).astype(int)
    rate_col = [c for c in df.columns if 'Rate' in c][0]
    df['rate'] = pd.to_numeric(df[rate_col].str.replace('%','').str.strip(), errors='coerce').fillna(0)
    total_rows = int(df['Total Checked'].dropna().iloc[0]) if 'Total Checked' in df.columns else 0

    fails = df[df['Status'] == 'FAIL'].copy()
    print(f'\n{"="*70}')
    print(f'{name}  |  total_rows={total_rows}  |  PASS={len(df[df.Status=="PASS"])}  FAIL={len(fails)}  SKIP={len(df[df.Status=="SKIP"])}')
    print(f'{"="*70}')

    # Categorize failures
    cats = {
        'DEF (100%)':    fails[(fails['Rule Type']=='DEF')  & (fails['rate']>=99)],
        'NULL (100%)':   fails[(fails['Rule Type']=='NULL') & (fails['rate']>=99)],
        'XREF mismatch': fails[(fails['Rule Type']=='XREF') & (~fails['Check ID'].str.contains('UNMAPPED'))],
        'XREF unmapped': fails[(fails['Rule Type']=='XREF') & (fails['Check ID'].str.contains('UNMAPPED'))],
        'OTO mismatch':  fails[fails['Rule Type']=='OTO'],
        'LENGTH':        fails[fails['Rule Type']=='LENGTH'],
        'ENR':           fails[fails['Rule Type']=='ENR'],
        'UNIQUE':        fails[fails['Rule Type']=='UNIQUE'],
    }

    for cat, rows in cats.items():
        if len(rows) == 0:
            continue
        print(f'\n  [{cat}] — {len(rows)} check(s):')
        for _, r in rows.sort_values('Errors', ascending=False).iterrows():
            field = str(r['Check ID']).replace('_DS4','').replace('_ECC','').replace('_XREF','').replace('_UNMAPPED','').replace('_DEF','').replace('_NULL','').replace('_OTO','').replace('_LEN','')
            print(f'    {int(r["Errors"]):4d}/{total_rows} ({r["rate"]:5.1f}%)  {str(r["Check ID"])[:60]}')

    # For DEF 100% failures — show what value the DEF expects vs what's in preload
    def_100 = fails[(fails['Rule Type']=='DEF') & (fails['rate']>=99)]
    if len(def_100) > 0:
        print(f'\n  DIAGNOSING DEF 100% failures:')
        conn, meta = load_all(rule_f, data_f)
        rules = parse_rules(rule_f)
        checks = generate_checks(rules, meta)
        for _, r in def_100.iterrows():
            cid = str(r['Check ID'])
            match = [c for c in checks if c['rule_id'] == cid]
            if match:
                q = match[0]['query']
                try:
                    sample = conn.execute(q + ' LIMIT 5').fetchdf()
                    print(f'    {cid}:')
                    print(f'      Expected: {sample["expected_value"].iloc[0]!r}')
                    print(f'      Actual values in preload: {sample["target_value"].unique().tolist()[:5]}')
                except Exception as e:
                    print(f'    {cid}: query error - {e}')

    # For LENGTH 100% failures — show max_len vs actual data
    len_100 = fails[(fails['Rule Type']=='LENGTH') & (fails['rate']>=99)]
    if len_100.any().any():
        print(f'\n  DIAGNOSING LENGTH 100% failures:')
        conn2, meta2 = load_all(rule_f, data_f)
        checks2 = generate_checks(parse_rules(rule_f), meta2)
        xl_data = pd.ExcelFile(data_f)
        df_data = pd.read_excel(xl_data, sheet_name=xl_data.sheet_names[0], dtype=str)
        df_data.columns = [c.upper().strip().replace(' ','_') for c in df_data.columns]
        for _, r in len_100.iterrows():
            cid = str(r['Check ID'])
            match = [c for c in checks2 if c['rule_id'] == cid]
            if match:
                q = match[0]['query']
                # extract field name from check id
                field = cid.replace('_LEN','').replace('_DS4','')
                # find actual column
                candidates = [c for c in df_data.columns if field in c]
                if candidates:
                    col = candidates[0]
                    lengths = df_data[col].dropna().str.len()
                    print(f'    {cid}:')
                    try:
                        sample = conn2.execute(q + ' LIMIT 3').fetchdf()
                        print(f'      Rule MAX_LEN: {sample["expected_value"].iloc[0]!r}')
                    except:
                        pass
                    print(f'      Actual data max_len={lengths.max()}  mean={lengths.mean():.1f}  sample={df_data[col].dropna().iloc[:3].tolist()}')
