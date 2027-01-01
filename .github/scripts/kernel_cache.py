"""Keep the kernel caches of CI small: only the kernels that a job's tests read are saved (auto-test.yml).

GitHub keeps 10 GB of caches per repository and deletes the least recently used ones beyond that. A job without a cache of its own starts from another
group's, and used to save that one with its own kernels added. The caches grew with every run, to several times what the tests need, until the runs pushed each
other's caches out. Without its cache a job compiles for up to an hour, and its workers need several GB more.

    python kernel_cache.py mark DIR                  after restoring the cache: date the last access of every file back
    python kernel_cache.py prune DIR [--complete]    after the tests: delete the files that were not read, if all tests ran (--complete)

``mark`` writes the number of files to the job's outputs as ``files``, ``prune`` writes ``save=yes`` when the cache is worth saving. Reading a file updates its
access time also on file systems mounted with relatime, because ``mark`` leaves it before the time of the last change.
"""
import argparse
import os
from pathlib import Path

#: the access time that marks a file as not read yet (2001-01-01)
UNREAD = 978307200
#: save a cache when at least this share of its files is new, or was deleted
WORTH_SAVING = 0.02


def files_of(directory):
    """The files below a directory (none if it does not exist)."""
    return [path for path in Path(directory).rglob('*') if path.is_file()]


def mark(directory):
    """Set the access time of every file to UNREAD; return their number."""
    files = files_of(directory)
    for path in files:
        os.utime(path, (UNREAD, path.stat().st_mtime))
    return len(files)


def prune(directory, restored, complete):
    """Delete the files that were not read since ``mark``.

    Args:
        directory: the cache.
        restored: the number of files that mark found.
        complete: whether every test ran. If not, the unread files may still be needed and stay.

    Returns:
        (files kept, files new since mark, files deleted, whether to save the cache).
    """
    files = files_of(directory)
    new = max(len(files) - restored, 0)
    unread = [path for path in files if path.stat().st_atime <= UNREAD]
    # if none of the restored files was read, the file system does not record it
    if not complete or len(unread) >= restored:
        unread = []
    for path in unread:
        path.unlink()
    kept = len(files) - len(unread)
    return kept, new, len(unread), kept > 0 and new + len(unread) > WORTH_SAVING * kept


def set_output(name, value):
    """Write an output of the workflow step (printed only outside GitHub Actions)."""
    print(name + '=' + str(value))
    if os.environ.get('GITHUB_OUTPUT'):
        with open(os.environ['GITHUB_OUTPUT'], 'a') as stream:
            stream.write(name + '=' + str(value) + '\n')


def main(arguments=None):
    """Run one command (module docstring)."""
    parser = argparse.ArgumentParser(description="Keep CI's kernel caches small")
    parser.add_argument('command', choices=('mark', 'prune'))
    parser.add_argument('directory')
    parser.add_argument('--restored', type=int, default=0, help="the number of files that mark found")
    parser.add_argument('--complete', action='store_true', help="every test ran")
    options = parser.parse_args(arguments)
    if options.command == 'mark':
        set_output('files', mark(options.directory))
        return
    kept, new, deleted, save = prune(options.directory, options.restored, options.complete)
    print(f"Kernel cache: {options.restored} files restored, {new} new, {deleted} not used and deleted, {kept} now")
    if save:
        set_output('save', 'yes')


if __name__ == '__main__':
    main()
