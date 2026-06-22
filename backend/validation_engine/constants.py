SAP_TYPE_CONSTRAINTS = {
    "DATS": {"max_len": 8, "format": r"^\d{8}$", "format_desc": "YYYYMMDD"},
    "NUMC": {"numeric_only": True},
    "CHAR": {},
    "QUAN": {"numeric": True},
    "UNIT": {"max_len": 3},
}

RULE_TYPES = ["OTO", "DEF", "XREF", "ENR", "CUST"]

# Ordered by priority — first match wins.
# Patterns are substring-matched against column names (case-insensitive).
# Columns containing STATUS are always excluded.
PK_PATTERNS = [
    "MATERIAL_NUMBER",
    "MATNR",
    "CUSTOMER_NUMBER",
    "KUNNR",
    "VENDOR_NUMBER",
    "LIFNR",
    "MATERIAL_NO",
    "MAT_NO",
    "PLANT",
    "WERKS",
    "SALES_ORG",
    "VKORG",
    "RECORD_ID",
    "ID",
]
