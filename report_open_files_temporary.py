"""TEMPORARY pytest plugin: after each Output.output, report HDF5 objects that are still open on this rank."""
import gc
import sys

import h5py
from firedrake import COMM_WORLD, CheckpointFile

from dimswe import output as output_module

f = h5py.h5f
KINDS = {'file': f.OBJ_FILE, 'group': f.OBJ_GROUP, 'dataset': f.OBJ_DATASET, 'attr': f.OBJ_ATTR}
collections = [0, 0, 0]


def say(*words):
    """Print with the rank in one write."""
    sys.stdout.write(f"@@[{COMM_WORLD.rank}] " + ' '.join(str(w) for w in words) + '\n')
    sys.stdout.flush()


def open_objects():
    """The identifiers still open, by kind."""
    return {kind: [(i.id, h5py.h5i.get_ref(i)) for i in f.get_obj_ids(f.OBJ_ALL, flag)] for kind, flag in KINDS.items()}


def report(where):
    """Say what is open on this rank, and what refers to it, without a garbage collection in between."""
    gc.disable()
    try:
        _report(where)
    finally:
        gc.enable()


def _report(where):
    """The report itself."""
    objects = open_objects()
    if not any(objects.values()):
        say('clean after', where, 'collections', collections, closes[-1:])
        return
    names = [f.get_name(i).decode() for i in f.get_obj_ids(f.OBJ_ALL, f.OBJ_FILE)]
    say('OPEN after', where, objects, names, 'collections', collections)
    say('   gc.is_tracked(FileID)', [gc.is_tracked(i) for i in f.get_obj_ids(f.OBJ_ALL, f.OBJ_FILE)], 'last closes', closes[-3:])
    for o in gc.get_objects():
        if isinstance(o, (h5py.File, h5py.Group, h5py.Dataset, h5py.AttributeManager, h5py.h5g.GroupID, f.FileID,
                          h5py.h5d.DatasetID, CheckpointFile)):
            refs = [type(r).__name__ + ':' + (repr(r)[:200] if not isinstance(r, dict) else str(list(r)[:8]))
                    for r in gc.get_referrers(o)]
            say('   object', type(o).__name__, getattr(o, 'id', None), 'referrers', refs[:5])


def count(phase, info):
    """Count the garbage collections by generation."""
    if phase == 'stop':
        collections[info['generation']] += 1


closes = []


def close(self):
    """CheckpointFile.close, recording the reference counts of the viewer and of the file identifier."""
    fid = self.h5pyfile.id
    number, before = fid.id, collections[:]
    counts = [self.viewer.getRefCount(), h5py.h5i.get_ref(fid)]
    del fid
    self._h5pyfile.flush()
    del self._h5pyfile

    def refs():
        """References to the file identifier; 0 if it is closed."""
        found = [h5py.h5i.get_ref(i) - 1 for i in f.get_obj_ids(f.OBJ_ALL, f.OBJ_FILE) if i.id == number]
        return found[0] if found else 0
    counts.append(refs())
    self.viewer.destroy()
    counts.append(refs())
    closes.append((number, 'viewer refs, id refs before, after del, after destroy', counts, before, collections[:]))


CheckpointFile.close = close
gc.callbacks.append(count)
original = output_module.Output.output
original_init = output_module.Output.__init__
original_mesh = output_module.Output.output_mesh


def init(self, *args):
    """Output.__init__, then the report."""
    original_init(self, *args)
    report('init')


def mesh(self):
    """Output.output_mesh, then the report."""
    original_mesh(self)
    report('mesh')


def output(self, *args):
    """Output.output, then the report."""
    say('before output', open_objects(), 'collections', collections)
    original(self, *args)
    report('output')


output_module.Output.__init__ = init
output_module.Output.output_mesh = mesh
output_module.Output.output = output
