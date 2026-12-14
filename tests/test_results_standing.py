"""docs/RESULTS.md opens with one table of the standing of each claim (WORK-3134).

The table is written by hand, so these tests keep it in step with the sections: a section
with no row, a row that names no section, or a verdict outside the five values fails.
"""
import re
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "docs" / "RESULTS.md"
TABLE_HEADING = "Standing of each claim"
COLUMNS = ["section", "claim", "test", "date", "verdict", "key number", "limit"]
VERDICTS = ("supported", "refuted", "inconclusive", "untested", "unclear in the log")


def section_key(heading):
    """`## 11. Correction ...` -> `§11`; any other heading -> its text before the first `:` or ` (`."""
    title = heading.lstrip("#").strip()
    numbered = re.match(r"(\d+)\.\s", title)
    if numbered:
        return f"§{numbered.group(1)}"
    return re.split(r":| \(", title, maxsplit=1)[0].strip()


def parse(text):
    """Return (first section heading, table header cells, table rows, keys of the other sections)."""
    lines = text.splitlines()
    headings = [(i, line) for i, line in enumerate(lines) if re.match(r"#{2,3} ", line)]
    first = headings[0][1].lstrip("#").strip() if headings else ""
    end = headings[1][0] if len(headings) > 1 else len(lines)
    table = [line for line in lines[headings[0][0]:end] if line.startswith("|")] if headings else []
    cells = [[c.strip() for c in line.strip().strip("|").split("|")] for line in table]
    header, rows = (cells[0], cells[2:]) if len(cells) > 2 else ([], [])
    return first, header, rows, [section_key(line) for _, line in headings[1:]]


def problems(text):
    first, header, rows, keys = parse(text)
    found = []
    if first != TABLE_HEADING:
        found.append(f"the first section is {first!r}, not {TABLE_HEADING!r}")
    if header != COLUMNS:
        found.append(f"the table columns are {header}, not {COLUMNS}")
    for key in sorted({k for k in keys if keys.count(k) > 1}):
        found.append(f"two sections have the key {key!r}")
    cited = set()
    for n, row in enumerate(rows, 1):
        if len(row) != len(COLUMNS) or not all(row):
            found.append(f"row {n} does not have {len(COLUMNS)} filled cells")
            continue
        cited.update(k.strip() for k in row[0].split(";"))
        verdict = row[4]
        if not verdict.startswith(VERDICTS):
            found.append(f"row {n}: the verdict {verdict[:40]!r} does not start with one of {VERDICTS}")
        if verdict.startswith("unclear in the log") and not ("Reading 1" in verdict and "Reading 2" in verdict):
            found.append(f"row {n}: 'unclear in the log' does not quote Reading 1 and Reading 2")
    found += [f"the section {k!r} has no row in the table" for k in keys if k not in cited]
    found += [f"a row names the section {k!r}, which does not exist" for k in sorted(cited - set(keys))]
    return found


def test_results_log_opens_with_the_standing_table_and_every_section_has_a_row():
    assert problems(RESULTS.read_text(encoding="utf-8")) == []


def test_section_keys():
    assert section_key("## 11. Correction — the retracted claim (2026-08-26)") == "§11"
    assert section_key("### Condition C: blind-judge acceptance gate (2026-10-25)") == "Condition C"
    assert section_key("### Result (test split run once; scored once)") == "Result"


def _log(rows, sections):
    head = f"# Results\n\n## {TABLE_HEADING}\n\n| " + " | ".join(COLUMNS) + " |\n|" + "---|" * len(COLUMNS) + "\n"
    return head + "".join(f"| {' | '.join(r)} |\n" for r in rows) + "".join(f"\n{s}\n\ntext\n" for s in sections)


def test_a_section_with_no_row_fails():
    row = ["§1", "claim", "script", "2026-01-01", "supported", "0.9", "none stated"]
    assert problems(_log([row], ["## 1. Extraction"])) == []
    assert problems(_log([row], ["## 1. Extraction", "## New study: more (2027-01-01)"])) == [
        "the section 'New study' has no row in the table"]


def test_bad_rows_fail():
    good = ["§1", "claim", "script", "2026-01-01", "untested", "none", "none stated"]
    sections = ["## 1. Extraction"]
    assert any("does not start with" in p for p in problems(_log([good[:4] + ["falsified"] + good[5:]], sections)))
    assert any("does not exist" in p for p in problems(_log([good, ["§7"] + good[1:]], sections)))
    assert any("Reading 1" in p for p in problems(_log([good[:4] + ["unclear in the log"] + good[5:]], sections)))
    assert any("filled cells" in p for p in problems(_log([good[:6] + [""]], sections)))
    assert any("not 'Standing" in p for p in problems("# Results\n\n## 1. Extraction\n\ntext\n"))
