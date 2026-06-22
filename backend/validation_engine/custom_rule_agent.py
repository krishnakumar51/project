import anthropic
import pandas as pd
from typing import Optional, Callable

client = anthropic.Anthropic()

SYSTEM_PROMPT = """You are a SAP data migration validation expert.
Given a business rule description and column names, generate a Python validation function.

The function MUST:
1. Be named exactly `validate`
2. Accept a single argument: `row` (a pandas Series representing one preload row)
3. Return True if the row PASSES the rule (no error), False if it FAILS (error found)
4. Handle None/NaN values safely - use pd.isna() checks
5. Be simple, readable, and correct

Return ONLY the Python function code. No explanation. No markdown. No imports.
"""


def generate_custom_check(rule_description: str, legacy_col: str, target_col: str, table_cols: list) -> Optional[Callable]:
    prompt = f"""Rule description: {rule_description}
Legacy column: {legacy_col}
Target column: {target_col}
Available columns: {', '.join(table_cols[:30])}

Write the validate function."""

    for attempt in range(3):
        try:
            response = client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=500,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}]
            )
            code = response.content[0].text.strip()
            code = code.replace("```python", "").replace("```", "").strip()

            namespace = {"pd": pd}
            exec(code, namespace)
            fn = namespace.get("validate")
            if fn and callable(fn):
                return fn

        except Exception as e:
            print(f"  [CUST] Attempt {attempt+1}/3 failed: {e}")

    return None
