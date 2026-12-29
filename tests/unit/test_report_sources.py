"""The report's LaTeX sources and their checks (reports/learned-microphysics, workflows/report/check.py). No LaTeX, no Firedrake."""

import re
import shutil

import pytest

from workflows.common import PROJECT_ROOT
from workflows.report.check import arguments, check_build, check_final, check_sources, read_sources
from workflows.report.collect import collect
from workflows.report.placeholder import write_placeholder
from workflows.report.tables import make_tables

REPORT = PROJECT_ROOT / "reports" / "learned-microphysics"
CAMPAIGN = PROJECT_ROOT / "workflows" / "campaigns" / "learned-microphysics" / "campaign.cfg"
EXPERIMENTS = ["references", "e1", "e2", "e3", "e4", "e5", "measures", "e2-flows", "tests", "e5-best", "e5-rainevap"]


@pytest.fixture
def report(tmp_path):
    """A copy of the report's sources without anything that make has written."""
    return shutil.copytree(REPORT, tmp_path / "report", ignore=shutil.ignore_patterns("build", "generated"))


def test_names_of_the_report():
    """All figures, tables, references and truth runs exist, and all that exist are used."""
    assert check_sources(REPORT) == []


def test_every_result_exists(tmp_path):
    """Report and slides quote only numbers that a complete campaign has. (LaTeX checks this too, where it is installed.)"""
    write_placeholder(CAMPAIGN, str(tmp_path), [0], EXPERIMENTS)
    collect(CAMPAIGN, tmp_path / "data", EXPERIMENTS, [0], output_root=str(tmp_path))
    make_tables(tmp_path / "data", tmp_path / "tables")
    known = set(re.findall(r"result@define\{([^}]*)\}", (tmp_path / "tables" / "numbers.tex").read_text()))
    text = read_sources(REPORT)
    quoted = arguments(text, "result") | arguments(text, "range") | arguments(text, "whenresult")
    assert len(quoted) > 40 and quoted <= known, quoted - known


def test_wrong_names_are_found(report):
    """A misspelled figure, reference or run is reported, and what is no longer used."""
    section = report / "sections" / "06-losses.tex"
    section.write_text(section.read_text().replace("f3-cross", "f3-crosses").replace("{t-full}", "{t-ful}") + "\\citep{Nobody2020}\n")
    problems = check_sources(report)
    assert "unknown figure: f3-crosses" in problems and "unknown reference: Nobody2020" in problems
    assert "unknown truth run: t-ful" in problems
    # a comment is no use
    section.write_text("% \\generatedtable{e1-losses}\n")
    slides = report / "slides.tex"
    slides.write_text(slides.read_text().replace("\\generatedtable{e1-losses}", ""))
    assert "table not used: e1-losses" in check_sources(report)


def test_latex_log(report):
    """Undefined references, double labels and wide lines are read from the log, also where LaTeX broke the line."""
    assert check_build(report) == ["there is no LaTeX log; run make first"]
    (report / "build").mkdir()
    warning = "LaTeX Warning: Citation `Somebody2021WithAVeryLongKeyThatFillsTheLine' on page 1 undefined on input line 3."
    (report / "build" / "report.log").write_text("\n".join([
        "LaTeX Warning: Reference `sec:none' on page 1 undefined on input line 7.", warning[:79], warning[79:],
        "LaTeX Warning: Label `fig:a' multiply defined.", "Overfull \\hbox (3.2pt too wide) in paragraph at lines 1--2",
        "Overfull \\hbox (30.5pt too wide) in paragraph at lines 5--6", ""]))
    assert check_build(report) == ["report: undefined citation Somebody2021WithAVeryLongKeyThatFillsTheLine",
                                   "report: undefined reference sec:none", "report: label fig:a is defined twice",
                                   "report: 30.5 pt too wide in paragraph at lines 5--6"]


def test_final(report):
    """A report with open places, missing figures or made-up results is not final."""
    (report / "generated" / "tables").mkdir(parents=True)
    (report / "generated" / "tables" / "cost.tex").write_text("PLACEHOLDER")
    problems = check_final(report)
    assert any("left to write" in problem for problem in problems) and "the results are made up" in problems
    assert "there is no figure f1-truth" in problems and "there is no table cost" not in problems
