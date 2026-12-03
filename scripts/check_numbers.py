"""Lists each decimal number of a report that no source file holds, for a check by hand (CLAUDE.md, fixed rules).
A source holds a number as written, or as a share that the report gives times 100 with 2 decimals.
The sources are the .md, .json, and .csv files of results/ and docs/PLAN.md. The search skips history.csv files:
their thousands of epoch values give a wrong score a false match too often. A number that only a history.csv
file holds gets a note. A listed number is not always wrong: it can be a difference of two saved values, or come
from a source outside the repository."""
import argparse
import re
from pathlib import Path

NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
DOTTED = re.compile(r"\d+(?:\.\d+)+")  # 91.97, and also forms such as 1.0.31 or 127.0.0.1
HEADING = re.compile(r"^#+\s+(\d+(?:\.\d+)*)", re.M)
URL = re.compile(r"<?https?://\S+")


def known_numbers(paths):
    """Each number of the files: as written, in short form, with 2 decimals, and times 100 with 2 decimals."""
    out = set()
    for path in paths:
        for tok in NUMBER.findall(Path(path).read_text(encoding="utf-8", errors="ignore")):
            v = float(tok)
            out |= {tok, f"{v:g}", f"{v:.2f}", f"{v * 100:.2f}"}
    return out


def unmatched(text, known):
    """(line number, number) for each decimal number of the text that `known` does not hold.
    The section numbers of the text, version numbers, addresses, arXiv numbers, and links do not count."""
    known = known | set(HEADING.findall(text))
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        for tok in DOTTED.findall(URL.sub("", line).replace(",", "")):
            if tok.count(".") > 1 or re.fullmatch(r"\d{4}\.\d{4,5}", tok):
                continue
            if tok not in known and f"{float(tok):g}" not in known:
                out.append((i, tok))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", nargs="?", default="docs/report/draft.md")
    p.add_argument("--results", default="results", help="folder of the result files")
    p.add_argument("--plan", default="docs/PLAN.md")
    a = p.parse_args()
    files = sorted(Path(a.results).rglob("*"))
    sources = [f for f in files if f.suffix in (".md", ".json", ".csv") and f.name != "history.csv"] + [Path(a.plan)]
    history = known_numbers(f for f in files if f.name == "history.csv")
    rows = unmatched(Path(a.report).read_text(encoding="utf-8"), known_numbers(sources))
    for line, tok in rows:
        note = "  (only in a history.csv file)" if tok in history or f"{float(tok):g}" in history else ""
        print(f"{a.report}:{line}: {tok}{note}")
    print(f"{len(rows)} numbers with no source, in {len(sources)} source files")


if __name__ == "__main__":
    main()
