"""TEMPORARY: repeat a small run on two ranks and report who still holds a checkpoint file after Output.output."""
import gc
import os
import random
import shutil
import sys

import h5py
from firedrake import COMM_WORLD, CheckpointFile
from firedrake.petsc import PETSc

from dimswe import output as output_module
from tests.workflow_runs import make_elliptic_truth_run

HOLD = PETSc.Random().create(comm=PETSc.COMM_WORLD)
f = h5py.h5f
random.seed(COMM_WORLD.rank)
if COMM_WORLD.rank == 0:
    print('h5py', h5py.__version__, 'gc', gc.get_threshold(), flush=True)


def say(*words):
    """Print with the rank in one write."""
    sys.stdout.write(f"[{COMM_WORLD.rank}] " + ' '.join(str(w) for w in words) + '\n')
    sys.stdout.flush()


def report(where):
    """Say which files are open on this rank, and what refers to them."""
    ids = f.get_obj_ids(f.OBJ_ALL, f.OBJ_FILE)
    if not ids:
        return
    say('OPEN after', where, [(f.get_name(i).decode(), i.id, h5py.h5i.get_ref(i)) for i in ids],
        'groups', f.get_obj_count(f.OBJ_ALL, f.OBJ_GROUP), 'datasets', f.get_obj_count(f.OBJ_ALL, f.OBJ_DATASET),
        'attrs', f.get_obj_count(f.OBJ_ALL, f.OBJ_ATTR), 'garbage', len(gc.garbage))
    mine = {id(i) for i in ids}
    for o in gc.get_objects():
        if isinstance(o, (h5py.File, h5py.Group, h5py.Dataset, h5py.AttributeManager, f.FileID, CheckpointFile)):
            refs = [type(r).__name__ + ':' + (repr(r)[:160] if not isinstance(r, dict) else str(list(r)[:8]))
                    for r in gc.get_referrers(o) if r is not ids]
            say('   object', type(o).__name__, hex(id(o)), 'mine' if id(o) in mine else '', 'referrers', refs[:5])


original = output_module.Output.output
original_mesh = output_module.Output.output_mesh


def output(self, *args):
    """Output.output, then the report."""
    original(self, *args)
    report('output')


output_module.Output.output = output
base = COMM_WORLD.bcast('/tmp/repeat', root=0)
for n in range(int(sys.argv[1])):
    path = f'{base}{n}'
    if COMM_WORLD.rank == 0:
        shutil.rmtree(path, ignore_errors=True)
        os.makedirs(path)
    COMM_WORLD.barrier()
    junk = [[i] for i in range(random.randrange(2000))]  # shifts the garbage collections between the ranks
    from pathlib import Path
    make_elliptic_truth_run(Path(path) / 'truth', 2.0)
    say('done', n)
