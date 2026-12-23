"""Check that every markdown link in the AISyE docs resolves to an existing
file and, when present, an existing heading anchor.

Usage:
    python .aisye/tools/check_links.py [root]

Root defaults to the .aisye/docs directory (relative links are resolved from
the containing file). Links inside fenced code blocks are ignored. Anchor
matching uses GitHub-style heading slugs.
"""
import re
import sys
from pathlib import Path

LINK_RE = re.compile(r"\[([^\]]*)\]\(([^)]+)\)")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")


def slugify(text: str) -> str:
    s = text.strip().lower()
    s = re.sub(r"[^\w\- ]", "", s)
    s = s.replace(" ", "-")
    return s


def strip_code_blocks(text: str) -> str:
    return re.sub(r"```.*?```", "", text, flags=re.S)


def anchors_of(path: Path) -> set:
    slugs = set()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            m = HEADING_RE.match(line)
            if m:
                slugs.add(slugify(m.group(2)))
    return slugs


def main(root: Path) -> int:
    broken = []
    files = sorted(root.rglob("*.md"))
    anchor_cache = {}

    for src in files:
        text = strip_code_blocks(src.read_text(encoding="utf-8"))
        for label, target in LINK_RE.findall(text):
            t = target.strip()
            if not t or t.startswith(("http://", "https://", "mailto:")) or "<" in t:
                continue  # external, empty, or template placeholder link
            frag = None
            if "#" in t:
                pathpart, frag = t.split("#", 1)
            else:
                pathpart = t
            if pathpart:
                dst = (src.parent / pathpart.replace("/", "\\")).resolve()
                if not dst.is_file():
                    broken.append((src, t, "missing file"))
                    continue
            if frag:
                doc = dst if pathpart else src
                if doc not in anchor_cache:
                    anchor_cache[doc] = anchors_of(doc)
                if frag not in anchor_cache[doc]:
                    broken.append((src, t, "missing anchor"))

    if broken:
        for src, target, why in broken:
            print(f"  BROKEN ({why}): {src.relative_to(root.parent)} -> {target}")
        print(f"Summary: {len(broken)} broken link(s) in {len(files)} file(s)")
        return 1
    print(f"Summary: all links OK in {len(files)} file(s)")
    return 0


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "docs"
    sys.exit(main(root))
