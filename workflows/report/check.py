"""Check a report of a campaign: its sources against the scripts that feed it, and the last LaTeX run.

Usage: python -m workflows.report.check <report directory> [--final]

- Sources: every ``\\generatedfigure`` and ``\\generatedtable`` is one that figures.py or tables.py makes and none of these is left
  out; every citation is in refs.bib and every entry there is cited; the runs in ``\\run`` are those of the campaign's truth.cfg.
- Build (``build/*.log``): undefined references and citations, labels defined twice, lines much wider than the text.
- With --final: nothing is left to write (``\\pending``), no figure or table is missing, and the results are neither made up nor
  incomplete.

``\\result`` needs no check: LaTeX stops at a key that numbers.tex does not have.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from workflows.common import PROJECT_ROOT, load_yaml, resolve_path
from workflows.report.figures import FIGURES
from workflows.report.tables import TABLES

TRUTH_RUNS = PROJECT_ROOT / "workflows" / "campaigns" / "learned-microphysics" / "truth.cfg"
#: definitions of the commands that the checks look for
DEFINITIONS = "macros.tex"
#: a line may be this much wider than the text, in points
OVERFULL = 5.0


def read_sources(directory: Path) -> str:
    """All LaTeX sources of a report without comments and without the definitions of the commands."""
    paths = [path for path in [*sorted(directory.glob("*.tex")), *sorted(directory.glob("sections/*.tex"))] if path.name != DEFINITIONS]
    return "\n".join(re.sub(r"(?<!\\)%.*", "", path.read_text(encoding="utf-8")) for path in paths)


def arguments(text: str, command: str) -> set[str]:
    """The first arguments of all uses of a command, split at commas; parameters such as #1 are left out."""
    found = re.findall(r"\\" + command + r"(?:\[[^\]]*\])*\{([^{}]*)\}", text)
    return {part.strip() for entry in found for part in entry.split(",")} - {f"#{k}" for k in range(1, 10)}


def compare(kind: str, used: set[str], known: set[str]) -> list[str]:
    """Problems where the names that are used and those that are known differ."""
    return [f"unknown {kind}: {name}" for name in sorted(used - known)] + [f"{kind} not used: {name}" for name in sorted(known - used)]


def check_sources(directory: Path, truth: Path = TRUTH_RUNS) -> list[str]:
    """Problems in the names that the sources use."""
    text = read_sources(directory)
    # \figureframe{title}{figure}{text} of the slides shows a figure too
    figures = arguments(text, "generatedfigure") | set(re.findall(r"\\figureframe\{[^{}]*\}\{([^{}#]*)\}", text))
    citations = arguments(text, r"cite[a-z]*")
    entries = set(re.findall(r"^@\w+\{([^,\s]+),", (directory / "refs.bib").read_text(encoding="utf-8"), re.MULTILINE))
    return [*compare("figure", figures, set(FIGURES)), *compare("table", arguments(text, "generatedtable"), set(TABLES)),
            *compare("reference", citations, entries), *compare("truth run", arguments(text, "run"), set(load_yaml(truth)["runs"]))]


def check_build(directory: Path) -> list[str]:
    """Problems that the last LaTeX run reported; that there was none is one too."""
    logs = sorted((directory / "build").glob("*.log"))
    problems = [] if logs else ["there is no LaTeX log; run make first"]
    for path in logs:
        # LaTeX breaks its lines at 79 characters
        text = re.sub(r"(?<=[^\n]{79})\n", "", path.read_text(encoding="utf-8", errors="replace"))
        problems += [f"{path.stem}: undefined {kind.lower()} {name}" for kind, name in
                     sorted(set(re.findall(r"Warning: (Reference|Citation) [`']([^']+)'[^\n]*undefined", text)))]
        twice = sorted(set(re.findall(r"Label `([^']+)' multiply", text)))
        problems += [f"{path.stem}: label {name} is defined twice" for name in twice]
        problems += [f"{path.stem}: {width} pt too wide{where}" for width, where in
                     re.findall(r"Overfull \\hbox \(([\d.]+)pt too wide\)([^\n]*)", text) if float(width) > OVERFULL]
    return problems


def check_final(directory: Path) -> list[str]:
    """What keeps a report from being final."""
    problems = []
    pending = len(re.findall(r"\\pending\{(?!#)", read_sources(directory)))
    if pending:
        problems.append(f"{pending} places are left to write (\\pending)")
    generated = directory / "generated"
    needed = (("figure", "figures", FIGURES, "pdf"), ("figure for slides", "slides", FIGURES, "pdf"), ("table", "tables", TABLES, "tex"))
    problems += [f"there is no {kind} {name}" for kind, folder, names, suffix in needed
                 for name in names if not (generated / folder / f"{name}.{suffix}").exists()]
    texts = [path.read_text(encoding="utf-8") for path in sorted((generated / "tables").glob("*.tex"))]
    problems += [f"the results are {meaning}" for mark, meaning in (("PLACEHOLDER", "made up"), ("INCOMPLETE", "incomplete"))
                 if any(mark in text for text in texts)]
    return problems


def main() -> None:
    """Print all problems and exit with an error if there are any."""
    parser = argparse.ArgumentParser(description="Check a report of a campaign")
    parser.add_argument("report", help="Directory with report.tex")
    parser.add_argument("--final", action="store_true", help="Nothing may be left to write, made up or incomplete")
    args = parser.parse_args()
    directory = resolve_path(args.report)
    problems = check_sources(directory) + check_build(directory) + (check_final(directory) if args.final else [])
    for problem in problems:
        print(problem)
    print(f"{len(problems)} problems" if problems else "no problems")
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
