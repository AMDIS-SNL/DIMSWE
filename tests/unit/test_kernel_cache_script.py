"""CI's kernel_cache.py (.github/scripts): the caches keep the kernels that the tests read, and nothing is deleted when that is not known."""
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / '.github' / 'scripts' / 'kernel_cache.py'


@pytest.fixture
def script():
    """The script as a module."""
    spec = importlib.util.spec_from_file_location('kernel_cache', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def cache(tmp_path):
    """A cache with 50 files in two directories."""
    for i in range(50):
        path = tmp_path / ('tsfc' if i % 2 else 'pyop2') / str(i)
        path.parent.mkdir(exist_ok=True)
        path.write_text('kernel ' + str(i))
    return tmp_path


def names(cache):
    """The names of the files of a cache."""
    return {path.name for path in cache.rglob('*') if path.is_file()}


def test_unread_files_are_deleted(script, cache):
    """Files read or written after mark stay."""
    assert script.mark(cache) == 50
    for i in range(10):
        # what reading does on the runner (the file system of this test may not record it)
        path = cache / ('tsfc' if i % 2 else 'pyop2') / str(i)
        script.os.utime(path)
    (cache / 'pyop2' / 'new').write_text('compiled')
    assert script.prune(cache, 50, complete=True) == (11, 1, 40, True)
    assert names(cache) == {str(i) for i in range(10)} | {'new'}


def test_nothing_is_deleted_after_an_incomplete_run(script, cache):
    """The unread files may belong to tests that did not run. The new ones are still saved."""
    script.mark(cache)
    for i in range(5):
        (cache / 'pyop2' / ('new' + str(i))).write_text('compiled')
    assert script.prune(cache, 50, complete=False) == (55, 5, 0, True) and len(names(cache)) == 55


def test_nothing_is_deleted_without_access_times(script, cache):
    """No file was read: the file system does not record it."""
    script.mark(cache)
    assert script.prune(cache, 50, complete=True) == (50, 0, 0, False)
    (cache / 'pyop2' / 'new').write_text('compiled')
    assert script.prune(cache, 50, complete=True)[2] == 0


def test_an_unchanged_or_empty_cache_is_not_saved(script, cache, tmp_path, monkeypatch):
    """All files were read; and a directory that does not exist. The outputs are those that the workflow reads."""
    output = tmp_path.parent / 'output'
    monkeypatch.setenv('GITHUB_OUTPUT', str(output))
    script.main(['mark', str(cache)])
    for path in cache.rglob('*'):
        script.os.utime(path)
    script.main(['prune', str(cache), '--restored', '50', '--complete'])
    assert output.read_text() == 'files=50\n'
    assert script.mark(tmp_path / 'missing') == 0 and script.prune(tmp_path / 'missing', 0, True) == (0, 0, 0, False)
