#!/usr/bin/env python3
"""Check an AISyE project: tailoring, placeholders, section references, IDs and the
traceability rules of docs/APPROACH.md §6.3.

Usage (from the project root):
    python tools/check_trace.py                 # all checks
    python tools/check_trace.py --no-placeholders
    python tools/check_trace.py --root <path>

Layout: the checker auto-detects the project layout. If `<root>/.aisye/` exists, the
project documents are read from `<root>/.aisye/docs/` and the tailoring from
`<root>/.aisye/tailoring.yaml`; otherwise the flat template layout (`<root>/docs/`,
`<root>/tailoring.yaml`) is used.

Only the standard library is used. Deselected options (tailoring.yaml) are skipped:
sections whose heading carries "[option: OPT-…]" and documents that are optional as a whole.
Exit code: number of errors (0 = all checks passed).
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

# --------------------------------------------------------------------------- model
KNOWN_OPTIONS = ["OPT-HW", "OPT-EXT", "OPT-DEPLOY", "OPT-ZONES", "OPT-MULTI-SWC",
                 "OPT-RESOURCES", "OPT-SUC", "OPT-CRITICAL", "OPT-MODELS", "OPT-RESEARCH",
                 "OPT-FIELD", "OPT-OPS"]
REQUIRES = {"OPT-ZONES": ["OPT-DEPLOY"]}
PROFILES = {
    "lite": set(),
    "standard": {"OPT-EXT", "OPT-DEPLOY", "OPT-MULTI-SWC", "OPT-SUC", "OPT-RESEARCH"},
    "full": set(KNOWN_OPTIONS),
}
# Optional documents: required if ANY of the listed options is selected.
DOC_RULES = {"SYS4": ["OPT-HW", "OPT-EXT", "OPT-DEPLOY"], "SWE5": ["OPT-MULTI-SWC"],
             "KNW": ["OPT-MODELS"], "OPS": ["OPT-OPS"]}

PREFIXES = ["SWE1-ADR", "SWE2-ADR", "SHN", "MSN", "HAZ", "MOE", "SYF", "NFR", "ADR", "SYE",
            "ISI", "ESI", "HSI", "IAS", "SPC", "SWF", "SWR", "SUC", "SWC", "MOD", "ITC", "DEF",
            "RSK", "SH", "FR", "UC", "TP", "TC", "GS", "AC", "TR", "WP"]
ID_RE = re.compile(r"\b(" + "|".join(PREFIXES) + r")-[A-Z0-9][A-Z0-9-]*[A-Z0-9](?:\.[a-z0-9_]+)?")
# Where each ID type is defined (first table cell, heading or **ID:** line).
DEFINED_IN = {
    "MSN": ["SYS1"], "HAZ": ["SYS1"], "SH": ["SYS1"], "SHN": ["SYS1"], "MOE": ["SYS1"],
    "SYF": ["SYS2"], "FR": ["SYS2"], "NFR": ["SYS2"], "UC": ["SYS2"],
    "SYE": ["SYS3"], "ISI": ["SYS3"], "ESI": ["SYS3"], "HSI": ["SYS3"], "IAS": ["SYS3"],
    "SPC": ["SYS3"], "SWF": ["SWE1"], "SWR": ["SWE1"], "SUC": ["SWE1"], "SWC": ["SWE2"],
    "SWU": ["SWE3"], "MOD": ["KNW"], "TP": ["QA", "SWE4", "SWE5", "SWE6", "SYS5"], "GS": ["QA"], "DEF": ["QA"],
    "TC": ["SWE4", "SWE5", "SWE6", "SYS5"], "ITC": ["SYS4"], "AC": ["SYS5"],
    "RSK": ["PM"], "WP": ["PM"],
}
PLACEHOLDER_RE = re.compile(r"(?<!<)<(?![<C/!])([A-Za-z][^<>\n]{0,80})>(?!>)")
OPTION_RE = re.compile(r"\[option: (OPT-[A-Z-]+)\]")


NUMBERED = {"MSN", "HAZ", "SH", "SHN", "MOE", "FR", "NFR", "UC", "ADR", "SWE1-ADR", "SWE2-ADR",
            "IAS", "SPC", "SWR", "SUC", "MOD", "TC", "GS", "ITC", "AC", "DEF", "RSK", "WP"}


def is_real_id(identifier: str) -> bool:
    """False for category mentions (NFR-PERF) and template pseudo-IDs (SHN-00X, NFR-SEC-XX)."""
    if re.search(r"(XX|YY|ZZ|00X|00Y)\b", identifier):
        return False
    prefix = ID_RE.match(identifier).group(1)
    return not (prefix in NUMBERED and not re.search(r"\d$", identifier))


def kind(identifier: str) -> str:
    """ID type; software units (SWC-<NAME>.<unit>) are their own type SWU."""
    prefix = ID_RE.match(identifier).group(1)
    return "SWU" if prefix == "SWC" and "." in identifier else prefix


class Report:
    def __init__(self) -> None:
        self.errors = 0
        self.warnings = 0
        self.lines: dict[str, list[str]] = defaultdict(list)

    def error(self, check: str, msg: str) -> None:
        self.errors += 1
        self.lines[check].append(f"  ERROR  {msg}")

    def warn(self, check: str, msg: str) -> None:
        self.warnings += 1
        self.lines[check].append(f"  WARN   {msg}")

    def print(self) -> None:
        for check, lines in self.lines.items():
            print(f"\n[{check}]")
            print("\n".join(lines))
        print(f"\nSummary: {self.errors} error(s), {self.warnings} warning(s)")


# --------------------------------------------------------------------------- tailoring
# --------------------------------------------------------------------------- layout
def docs_dir(root: Path) -> Path:
    """Documents live in <root>/.aisye/docs/ (instantiated repo) or <root>/docs/ (flat)."""
    nested = root / ".aisye" / "docs"
    return nested if nested.is_dir() else root / "docs"


def tailoring_path(root: Path) -> Path:
    nested = root / ".aisye" / "tailoring.yaml"
    return nested if nested.exists() else root / "tailoring.yaml"


def read_tailoring(root: Path, rep: Report) -> set[str]:
    path = tailoring_path(root)
    if not path.exists():
        rep.error("tailoring", "tailoring.yaml not found — using profile 'full'")
        return set(KNOWN_OPTIONS)
    text = path.read_text(encoding="utf-8")
    profile = re.search(r"^profile:\s*(\w+)", text, re.M)
    values = dict(re.findall(r"^\s+(OPT-[A-Z-]+):\s*(true|false)", text, re.M))
    for opt in values:
        if opt not in KNOWN_OPTIONS:
            rep.error("tailoring", f"unknown option {opt}")
    for opt in KNOWN_OPTIONS:
        if opt not in values:
            rep.warn("tailoring", f"{opt} not set — treated as deselected")
    selected = {o for o, v in values.items() if v == "true"}
    for opt, needs in REQUIRES.items():
        for need in needs:
            if opt in selected and need not in selected:
                rep.error("tailoring", f"{opt} requires {need}")
    if profile and profile.group(1) in PROFILES:
        preset = PROFILES[profile.group(1)]
        diff = sorted(selected ^ preset)
        if diff:
            rep.warn("tailoring", f"deviates from profile '{profile.group(1)}' in {', '.join(diff)} — make sure a rationale is given")
    elif profile:
        rep.error("tailoring", f"unknown profile '{profile.group(1)}'")
    if re.search(r'^decided_by:\s*"?<', text, re.M):
        rep.warn("tailoring", "decided_by not filled in")
    return selected


# --------------------------------------------------------------------------- documents
class Doc:
    def __init__(self, key: str, path: Path, text: str):
        self.key, self.path, self.text = key, path, text
        self.rows: list[tuple[str, list[str], list[str]]] = []  # filled rows (section, header, cells)
        self.all_rows: list[tuple[str, list[str], list[str]]] = []  # including unfilled rows
        self.headings: set[str] = set()


def active_text(text: str, selected: set[str]) -> str:
    """Remove sections whose option is deselected."""
    out, skip_level = [], None
    for line in text.splitlines():
        m = re.match(r"^(#{1,6}) ", line)
        if m:
            level = len(m.group(1))
            if skip_level is not None and level <= skip_level:
                skip_level = None
            opt = OPTION_RE.search(line)
            if skip_level is None and opt and opt.group(1) not in selected:
                skip_level = level
                out.append(line)  # keep the heading (stable numbering)
                continue
        if skip_level is None:
            out.append(line)
    return "\n".join(out)


def load_docs(root: Path, selected: set[str], rep: Report) -> dict[str, Doc]:
    docs = {}
    for path in sorted(docs_dir(root).rglob("*.md")):
        if "ADR" in path.parts or path.name == "README.md":
            continue
        key = path.stem.split("-")[0]
        raw = path.read_text(encoding="utf-8")
        needed = DOC_RULES.get(key)
        if needed and not (set(needed) & selected):
            continue  # optional document not selected
        doc = Doc(key, path, active_text(raw, selected))
        section, header, fence = "", None, False
        for line in doc.text.splitlines():
            if line.startswith("```"):
                fence = not fence
                continue
            if fence:
                continue
            m = re.match(r"^#{2,4} (\d+(?:\.\d+)*)\.?\s", line)
            if m:
                section = m.group(1)
                doc.headings.add(section)
            if line.startswith("|"):
                cells = [c.strip() for c in re.sub(r"`", "", line.strip()).strip("|").split("|")]
                if header is None:
                    header = cells
                elif not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    # rows that still contain placeholders are not filled in yet; they are
                    # reported by the placeholder check, not by the traceability rules
                    doc.all_rows.append((section, header, cells))
                    if not PLACEHOLDER_RE.search(line):
                        doc.rows.append((section, header, cells))
            else:
                header = None
        docs[key] = doc
    return docs


# --------------------------------------------------------------------------- checks
def check_placeholders(docs: dict[str, Doc], rep: Report) -> None:
    for doc in docs.values():
        found = [(i, m.group(0)) for i, line in enumerate(doc.text.splitlines(), 1)
                 for m in PLACEHOLDER_RE.finditer(line)]
        if found:
            sample = ", ".join(f"{p}" for _, p in found[:3])
            rep.warn("placeholders", f"{doc.path.as_posix()}: {len(found)} placeholder(s) left, e.g. {sample}")


def check_section_refs(docs: dict[str, Doc], root: Path, rep: Report) -> None:
    ref_re = re.compile(r"\b(APPROACH|SYS[1-5]|SWE[1-6]|KNW|QA|OPS|PM)(?:-[A-Z-]+)?\s+§(\d+(?:\.\d+)*)")
    all_headings = {}
    for path in docs_dir(root).rglob("*.md"):
        key = path.stem.split("-")[0]
        heads = set(re.findall(r"^#{2,4} (\d+(?:\.\d+)*)\.?\s", path.read_text(encoding="utf-8"), re.M))
        all_headings.setdefault(key, set()).update(heads)
    for doc in docs.values():
        for i, line in enumerate(doc.path.read_text(encoding="utf-8").splitlines(), 1):
            for m in ref_re.finditer(line):
                if m.group(2) not in all_headings.get(m.group(1), set()):
                    rep.error("references", f"{doc.path.as_posix()}:{i}: {m.group(1)} §{m.group(2)} does not exist")


def key_index(header: list[str]) -> int:
    """Column that holds the row's own ID: the column named 'ID', else the first one."""
    return header.index("ID") if "ID" in header else 0


def split_row(header, cells):
    """(key cell, other cells) of a table row."""
    i = key_index(header)
    key = cells[i] if i < len(cells) else ""
    return key, cells[:i] + cells[i + 1:]


def collect_ids(docs: dict[str, Doc], root: Path):
    defined: dict[str, str] = {}
    filled: set[str] = set()  # IDs whose defining row is filled in (no placeholders)

    def define(ident, key, is_filled=True):
        if key in DEFINED_IN.get(kind(ident), []):
            defined.setdefault(ident, key)
            if is_filled:
                filled.add(ident)

    for doc in docs.values():
        if doc.key == "APPROACH":
            continue  # APPROACH contains normative examples, not project artifacts
        for row in doc.all_rows:
            sec, hdr, cells = row
            is_filled = (sec, hdr, cells) in doc.rows
            key_cell, _ = split_row(hdr, cells)
            ids = ids_in([key_cell])
            if ids:
                define(ids[0], doc.key, is_filled)
            # test cases are defined wherever they appear in a verification document
            for ident in ids_in(cells, {"TC"}):
                define(ident, doc.key, is_filled)
        for line in doc.text.splitlines():
            if re.match(r"^#{2,4} ", line) or line.startswith("**ID:**"):
                ids = ids_in([line])
                if ids:
                    define(ids[0], doc.key)
    for level, folder in (("ADR", "SYS3"), ("SWE1-ADR", "SWE1"), ("SWE2-ADR", "SWE2")):
        for path in (docs_dir(root) / folder / "ADR").glob("*.md"):
            m = re.match(rf"({re.escape(level)}-\d{{3}})_", path.name)
            if m:
                defined[m.group(1)] = f"{folder}/ADR"
    referenced: dict[str, set[str]] = defaultdict(set)
    for doc in docs.values():
        if doc.key == "APPROACH":
            continue
        for line in doc.text.splitlines():
            if PLACEHOLDER_RE.search(line) or line.startswith(">"):
                continue  # unfilled template line or guidance text
            for m in ID_RE.finditer(line):
                if is_real_id(m.group(0)):
                    referenced[m.group(0)].add(doc.key)
    return defined, referenced, filled


def check_dangling(defined, referenced, rep: Report) -> None:
    for ident, where in sorted(referenced.items()):
        k = kind(ident)
        if k in ("TR",) or ident in defined:
            continue
        if k in DEFINED_IN or k in ("ADR", "SWE1-ADR", "SWE2-ADR"):
            rep.error("ids", f"{ident} is referenced in {', '.join(sorted(where))} but not defined")


def ids_in(cells, prefixes=None) -> list[str]:
    out = [m.group(0) for c in cells for m in ID_RE.finditer(c) if is_real_id(m.group(0))]
    return [i for i in out if prefixes is None or kind(i) in prefixes]


def rows_of(docs, key):
    return docs[key].rows if key in docs else []


def check_rules(docs: dict[str, Doc], defined: dict[str, str], root: Path, rep: Report) -> None:
    by_kind = defaultdict(list)
    for ident, key in defined.items():
        by_kind[kind(ident)].append(ident)

    # Rules below receive (key cell, other cells) via own(); the key cell is the "ID" column
    # if the table has one, else the first column.
    current = {"hdr": []}

    def own(hdr, cells):
        current["hdr"] = hdr
        key_cell, rest = split_row(hdr, cells)
        return [key_cell] + rest

    def first_kind(cells):
        ids = ids_in(cells[:1])
        return kind(ids[0]) if ids else None

    def rows_with(key, ident):
        return [r for r in rows_of(docs, key) if ident in ids_in(r[2])]

    def text_has(key, ident):
        return key in docs and re.search(rf"\b{re.escape(ident)}\b", docs[key].text) is not None

    def rule(name, ok, msg):
        if not ok:
            rep.error("rules", f"{name}: {msg}")

    for sec, hdr, cells in rows_of(docs, "SYS1"):
        cells = own(hdr, cells)
        if first_kind(cells) == "SHN":
            shn = ids_in(cells[:1])[0]
            rule("TRR-02", ids_in(cells[1:], {"SH"}), f"{shn} has no source stakeholder (SH)")
            rule("TRR-03", ids_in(cells[1:], {"MSN"}), f"{shn} serves no mission (MSN)")
    for haz in by_kind["HAZ"]:
        ok = any(ids_in(r[2], {"NFR"}) for k in ("SYS1", "SYS2") for r in rows_with(k, haz))
        rule("TRR-04", ok, f"{haz} is not mitigated by an NFR")
    for sec, hdr, raw in rows_of(docs, "SYS2"):
        target = next((c for h, c in zip(hdr, raw) if h.lower().startswith("target")), "")
        cells = own(hdr, raw)
        fk = first_kind(cells)
        if fk == "FR":
            fr = ids_in(cells[:1])[0]
            rule("TRR-05", ids_in(cells[1:], {"SHN", "MOE"}), f"{fr} has no source (SHN/MOE)")
            code = fr.split("-")[1]
            rule("TRR-07", f"SYF-{code}" in defined, f"{fr} belongs to undefined feature SYF-{code}")
        if fk == "NFR":
            nfr = ids_in(cells[:1])[0]
            if re.search(r"\d", target):
                rule("TRR-06", ids_in(cells[1:], {"MOE"}), f"{nfr} has a quantitative target but no MOE")
    for fr in by_kind["FR"]:
        rule("TRR-08", text_has("SYS3", fr), f"{fr} is not allocated to a system element (SYS3 §11.1)")
        rule("TRR-20", text_has("SYS5", fr), f"{fr} has no system verification measure (SYS5 §2.1)")
    for nfr in by_kind["NFR"]:
        ok = any(ids_in(r[2], {"ADR", "SYE"}) for r in rows_with("SYS3", nfr))
        rule("TRR-09", ok, f"{nfr} has no ADR or SYE documenting its implementation (SYS3 §11.2)")
        rule("TRR-20", text_has("SYS5", nfr), f"{nfr} has no system verification measure (SYS5 §2.1)")
    for folder in ("SYS3", "SWE1", "SWE2"):
        for path in (docs_dir(root) / folder / "ADR").glob("*.md"):
            if "template" in path.name or path.name == "README.md":
                continue
            m = re.search(r"^\*\*Motivated by:\*\*(.*)$", path.read_text(encoding="utf-8"), re.M)
            ok = bool(m and ids_in([m.group(1)], {"NFR", "SHN"}))
            rule("TRR-10", ok, f"{path.name} names no motivating NFR/SHN")
    for sec, hdr, cells in rows_of(docs, "SYS3"):
        cells = own(hdr, cells)
        fk = first_kind(cells)
        if fk == "IAS":
            rule("TRR-11", ids_in(cells[1:], {"UC", "FR"}), f"{ids_in(cells[:1])[0]} refines no UC/FR")
        if fk == "FR" and any("software" in c.lower() for c in cells[1:]):
            fr = ids_in(cells[:1])[0]
            rule("TRR-15", text_has("SWE1", fr), f"{fr} is allocated to software but not refined by an SWR (SWE1 §8)")
    for sec, hdr, cells in rows_of(docs, "SWE2"):
        cells = own(hdr, cells)
        if first_kind(cells) == "SWC":
            swc = ids_in(cells[:1])[0]
            rule("TRR-12", len(ids_in(cells[1:], {"SYE"})) == 1, f"{swc} must realize exactly one SYE")
    for sec, hdr, cells in rows_of(docs, "SWE1"):
        cells = own(hdr, cells)
        fk = first_kind(cells)
        if fk == "SWF":
            rule("TRR-13", ids_in(cells[1:], {"SYF"}), f"{ids_in(cells[:1])[0]} refines no SYF")
        if fk == "SWR":
            rule("TRR-14", ids_in(cells[1:], {"FR", "NFR", "ISI", "ESI", "HSI"}),
                 f"{ids_in(cells[:1])[0]} traces to no FR/NFR/interface")
    for swr in by_kind["SWR"]:
        swcs = {i for r in rows_with("SWE2", swr) for i in ids_in(r[2], {"SWC"})}
        rule("TRR-16", len(swcs) == 1, f"{swr} must be allocated to exactly one SWC (SWE2 §9), found {len(swcs)}")
        rule("TRR-20", text_has("SWE6", swr), f"{swr} has no software verification measure (SWE6 §3)")
    for key in ("SWE4", "SWE5", "SWE6", "SYS5", "QA"):
        for sec, hdr, cells in rows_of(docs, key):
            cells = own(hdr, cells)
            if ids_in(cells, {"TC"}) and first_kind(cells) in ("TC", "FR", "NFR", "SWR", "SWU", "SWC"):
                ok = ids_in(cells, {"FR", "NFR", "SWR", "SWU", "SWC", "MOE"})
                rule("TRR-17", ok, f"{ids_in(cells, {'TC'})[0]} ({key}) traces to no requirement, unit, component or MOE")
    for moe in by_kind["MOE"]:
        ok = any(ids_in(r[2], {"TC", "GS"}) for k in ("QA", "SYS5") for r in rows_with(k, moe))
        rule("TRR-18", ok, f"{moe} is not verified by a TC or reference scenario (QA §4.2)")
    if "SYS4" in docs:
        for ias in by_kind["IAS"]:
            rule("TRR-19", any(ids_in(r[2], {"ITC"}) for r in rows_with("SYS4", ias)), f"{ias} has no ITC")
        for sec, hdr, cells in rows_of(docs, "SYS4"):
            cells = own(hdr, cells)
            if first_kind(cells) == "ITC":
                rule("TRR-19", len(ids_in(cells[1:], {"IAS"})) == 1, f"{ids_in(cells[:1])[0]} must trace to exactly one IAS")
    for swu in by_kind["SWU"]:
        rule("TRR-21", text_has("SWE4", swu), f"{swu} has no unit verification measure (SWE4 §3)")
    if "SWE5" in docs:
        for swc in by_kind["SWC"]:
            rule("TRR-22", text_has("SWE5", swc), f"{swc} has no component verification measure (SWE5 §3)")
    if "KNW" in docs:
        for mod in by_kind["MOD"]:
            rows = rows_with("KNW", mod)
            rule("TRR-24", any(r[0].startswith("3") and ids_in(r[2], {"SYE", "SWC"}) for r in rows), f"{mod} is used by no SYE/SWC (KNW §3)")
            rule("TRR-24", any(r[0].startswith("6") for r in rows), f"{mod} has no validation metric (KNW §6.1)")
    for sec, hdr, cells in rows_of(docs, "QA"):
        cells = own(hdr, cells)
        if first_kind(cells) == "DEF":
            d = ids_in(cells[:1])[0]
            src = ids_in(cells[1:], {"TC", "ITC"}) or any(w in " ".join(cells).lower() for w in ("review", "operation"))
            rule("TRR-25", bool(src), f"{d} names no detection source")
            rule("TRR-25", ids_in(cells[1:], {"FR", "NFR", "SWR", "SYE", "SWC", "SWU"}), f"{d} names no affected requirement or element")


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".", help="project root (default: current directory)")
    ap.add_argument("--no-placeholders", action="store_true", help="skip the placeholder check")
    args = ap.parse_args()
    root = Path(args.root)
    rep = Report()
    selected = read_tailoring(root, rep)
    docs = load_docs(root, selected, rep)
    if not args.no_placeholders:
        check_placeholders(docs, rep)
    check_section_refs(docs, root, rep)
    defined, referenced, filled = collect_ids(docs, root)
    check_dangling(defined, referenced, rep)
    check_rules(docs, {i: k for i, k in defined.items() if i in filled}, root, rep)
    print(f"Selected options: {', '.join(sorted(selected)) or 'none'}")
    print(f"Documents checked: {', '.join(sorted(docs))}")
    print(f"IDs defined: {len(defined)}")
    rep.print()
    return min(rep.errors, 255)


if __name__ == "__main__":
    sys.exit(main())
