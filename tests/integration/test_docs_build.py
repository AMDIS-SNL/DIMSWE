"""Integration test: the Sphinx documentation builds without warnings.

The build runs ``sphinx-build -W`` (warnings are errors) with the Firedrake stack mocked
(``DIMSWE_DOCS_MOCK=1``) and without downloading intersphinx inventories
(``DIMSWE_DOCS_NO_INTERSPHINX=1``), so it needs neither Firedrake nor network access. It catches
reStructuredText errors in docstrings and pages, broken cross-references, modules that autodoc
cannot import, and empty API pages (the autosummary template not being found).

autosummary writes stub pages into the source tree, so the documentation sources are copied into
the test's temporary directory and the code is symlinked next to them; the repository itself is
never written to. The test is skipped when the documentation tools (the ``docs`` extra) are not
installed. The real-import build is done by the ``docs`` CI workflow.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.slow]

REPO_ROOT = Path(__file__).resolve().parents[2]

# Everything the docs read outside docs/: the documented packages, the scripts some workflows
# import, and the files included into pages (README.md, workflows/README.md) or read by conf.py.
LINKED_PATHS = ('dimswe', 'workflows', 'run_model.py', 'plot_model.py', 'README.md', 'pyproject.toml')


def _require_docs_tools():
    """Skip the test unless Sphinx and every extension used by conf.py are importable."""
    for module in ('sphinx', 'myst_parser', 'furo', 'sphinx_copybutton'):
        pytest.importorskip(module, reason='documentation tools not installed (pip install ".[docs]")')


def _stage_docs(tmp_path):
    """Copy docs/ into tmp_path and symlink the code it documents; return the staged root.

    conf.py locates the repository as the grandparent of its own directory, so the staged layout
    (tmp/docs/sphinx/conf.py next to tmp/dimswe, ...) makes it document the real code while all
    generated files land in tmp_path.
    """
    root = tmp_path / 'repo'
    shutil.copytree(REPO_ROOT / 'docs', root / 'docs',
                    ignore=shutil.ignore_patterns('_build', 'generated', '__pycache__'))
    for name in LINKED_PATHS:
        (root / name).symlink_to(REPO_ROOT / name)
    return root


def test_docs_build_without_warnings(tmp_path):
    """The HTML build succeeds with warnings as errors, and the API pages have entries."""
    _require_docs_tools()
    root = _stage_docs(tmp_path)
    out = tmp_path / 'html'
    env = dict(os.environ, DIMSWE_DOCS_MOCK='1', DIMSWE_DOCS_NO_INTERSPHINX='1')
    # A separate process, so the mocked modules never enter the test process.
    result = subprocess.run(
        [sys.executable, '-m', 'sphinx', '-b', 'html', '-W', '--keep-going', '-q',
         '-d', str(tmp_path / 'doctrees'), str(root / 'docs' / 'sphinx'), str(out)],
        capture_output=True, text=True, env=env, cwd=root)
    assert result.returncode == 0, 'sphinx-build failed:\n' + result.stdout + result.stderr

    for page in ('index.html', 'api/index.html', 'theory/metriplectic.html', 'theory/advection.html', 'known_bugs.html'):
        assert (out / page).is_file(), page
    # Module pages must contain autodoc entries: an empty page means the autosummary template
    # (docs/sphinx/_templates/autosummary/module.rst) was not used.
    for module, name in (('dimswe.elliptic', 'EllipticProblem'), ('dimswe.timestepping', 'GeneralRK'),
                         ('dimswe.plotting.plot_elliptic', 'plot_elliptic'), ('dimswe.advection', 'AdvectionModel'),
                         ('dimswe.advection_initial_conditions', 'AffineFlow'),
                         ('dimswe.plotting.plot_advection', 'plot_advection')):
        html = (out / 'api' / 'generated' / (module + '.html')).read_text()
        assert 'sig-object' in html and name in html, module
