# DIMSWE_VENV selects another environment, e.g. DIMSWE_VENV=~/venv-firedrake-main for learned components
source "${DIMSWE_VENV:-$HOME/venv-firedrake}/bin/activate"

if [ "$#" -lt 1 ]; then
  echo "Usage: bash workflows/trial_campaign.sh <trial.cfg> [trial_campaign.py args...]"
  exit 1
fi

# not under mpiexec: every test starts MPI jobs of its own
python -m workflows.trial_campaign "$@"
