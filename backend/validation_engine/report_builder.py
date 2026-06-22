import openpyxl
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from models import CheckResult
from typing import List
from datetime import datetime

RED_FILL   = PatternFill("solid", fgColor="FADBD8")
GREEN_FILL = PatternFill("solid", fgColor="D5F5E3")
AMBER_FILL = PatternFill("solid", fgColor="FEF9E7")
DARK_FILL  = PatternFill("solid", fgColor="1A1A2E")
MID_FILL   = PatternFill("solid", fgColor="2C3E50")
GREY_FILL  = PatternFill("solid", fgColor="F2F3F4")

HDR_FONT   = Font(bold=True, color="FFFFFF", name="Arial", size=10)
BODY_FONT  = Font(name="Arial", size=9)
TITLE_FONT = Font(bold=True, name="Arial", size=12, color="1A1A2E")

thin = Side(style="thin", color="CCCCCC")
BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)


def build_report(results: List[CheckResult], output_path: str, total_rows: int):
    wb = openpyxl.Workbook()
    ws_summary = wb.active
    ws_summary.title = "Summary"

    ws_summary.merge_cells("A1:H1")
    ws_summary["A1"] = f"SAP Migration Validation Report - {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    ws_summary["A1"].font = TITLE_FONT
    ws_summary["A1"].fill = PatternFill("solid", fgColor="EBF5FB")

    ws_summary["A2"] = f"Total records: {total_rows}"
    ws_summary["A2"].font = Font(name="Arial", size=9, italic=True, color="555555")

    headers = ["Check ID", "Rule Type", "Field", "Total Checked", "Errors", "Error Rate %", "Status", "Remarks"]
    for col, h in enumerate(headers, 1):
        c = ws_summary.cell(row=4, column=col, value=h)
        c.fill = MID_FILL
        c.font = HDR_FONT
        c.alignment = Alignment(horizontal="center")
        c.border = BORDER

    pass_count = fail_count = skip_count = 0

    for row_idx, result in enumerate(results, 5):
        vals = [result.rule_id, result.rule_type, result.field,
                result.total_checked, result.error_count,
                f"{result.error_rate:.2f}%", result.status, result.remarks]

        fill = GREEN_FILL if result.status == "PASS" else (RED_FILL if result.status == "FAIL" else AMBER_FILL)
        if result.status == "PASS":
            pass_count += 1
        elif result.status == "FAIL":
            fail_count += 1
        else:
            skip_count += 1

        for col, val in enumerate(vals, 1):
            c = ws_summary.cell(row=row_idx, column=col, value=val)
            c.font = BODY_FONT
            c.border = BORDER
            if col == 7:
                c.fill = fill
            elif row_idx % 2 == 0:
                c.fill = GREY_FILL

    last = 5 + len(results) + 1
    stat_cell = ws_summary.cell(row=last, column=1, value=f"PASS: {pass_count}  |  FAIL: {fail_count}  |  SKIP: {skip_count}")
    stat_cell.font = Font(bold=True, name="Arial", size=9)

    widths = [28, 10, 25, 14, 10, 12, 10, 50]
    for i, w in enumerate(widths, 1):
        ws_summary.column_dimensions[get_column_letter(i)].width = w

    # --- Detail sheets per failed check ---
    for result in results:
        if result.status != "FAIL" or not result.errors:
            continue

        sheet_name = result.rule_id[:31]
        ws = wb.create_sheet(title=sheet_name)

        ws["A1"] = f"{result.rule_id} - {result.error_count} errors"
        ws["A1"].font = TITLE_FONT

        err_headers = list(result.errors[0].keys())
        for col, h in enumerate(err_headers, 1):
            c = ws.cell(row=3, column=col, value=h.upper())
            c.fill = MID_FILL
            c.font = HDR_FONT
            c.border = BORDER

        for row_idx, err in enumerate(result.errors, 4):
            for col, key in enumerate(err_headers, 1):
                c = ws.cell(row=row_idx, column=col, value=str(err.get(key, "")))
                c.font = BODY_FONT
                c.fill = RED_FILL if row_idx % 2 == 0 else AMBER_FILL
                c.border = BORDER

        for col in range(1, len(err_headers) + 1):
            ws.column_dimensions[get_column_letter(col)].width = 25

    wb.save(output_path)
    print(f"Report saved: {output_path}")
