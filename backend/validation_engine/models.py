from pydantic import BaseModel
from typing import Optional, List


class Rule(BaseModel):
    legacy_col: str
    target_col: str
    rule_type: str          # OTO | DEF | XREF | ENR | CUST
    mandatory: bool
    max_len: Optional[int]
    dtype: Optional[str]    # CHAR | DATS | NUMC | QUAN | UNIT
    domain: Optional[List[str]]
    unique: bool
    decimal: Optional[int]
    xref_table: Optional[str]
    enr_table: Optional[str]
    rule_description: Optional[str]


class CheckResult(BaseModel):
    rule_id: str            # e.g. "MATERIAL_TYPE_XREF"
    rule_type: str
    field: str
    total_checked: int
    error_count: int
    error_rate: float
    status: str             # PASS | FAIL | SKIP
    errors: List[dict]      # list of {row_id, legacy_value, target_value, reason}
    remarks: str
