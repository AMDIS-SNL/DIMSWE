# DIMSWE_VENV selects another environment, e.g. DIMSWE_VENV=~/venv-firedrake-main for learned components
source "${DIMSWE_VENV:-$HOME/venv-firedrake}/bin/activate"

if [ "$#" -lt 1 ]; then
  echo "Usage: bash workflows/train_sequence.sh <mpi-ranks> [train_sequence.py args...]"
  exit 1
fi

MPI_RANKS="$1"
shift

# not under mpiexec: every step of the sequence is an MPI job of its own
python -m workflows.train_sequence --ranks "$MPI_RANKS" "$@"
