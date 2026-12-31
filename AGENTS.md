# Repository Guidelines

## Project Structure & Module Organization
- `dimswe/` contains the main Python package.
  - `dimswe/plotting` contains the plotting routines.
- `hamiltonian_neural_odes/` contains some old code for testing structure-preserving time integrators for Hamiltonian ODEs
- `ode_adjoint/` contains some old code for testing ODE-constrainted optimization using adjoints
- `cfg/` contains the example cfgs for `run_model.py` and `plot_model.py`; small test cfgs are in `tests/`, workflow specs in `workflows/`
- `todo/` contains the planning notes of the features (`TODO-*.md`), the list of smaller items (`TODO.md`) and handoff notes (`HANDOFF-*.md`)
- `tests/` is split into `tests/unit/` and `tests/integration/`.
- `runs/` contains data from various simulations, and is not part of the GitHub repository
- `workflows/` contains scripts and helpers for running, plotting and evaluating sets of simulations
- `reports/` contains the LaTeX sources of reports and slides, built from the results of campaigns (`workflows/report`)
- `docs/` contains the Sphinx-based documentation, including theory behind major code features

## Build, Test, and Development Commands
- If you are running locally on a machine, only run py_compile, installation and testing is not possible.
- If you are running in the cloud (i.e. through a web interface): before pushing, the full pytest run and the strict docs build must both pass. CI (.github/workflows/auto-test.yml, docs.yml) runs the same commands. Don't install Firedrake, instead use the container versions as detailed in those yml files.
  
## Coding Style & Naming Conventions
- Use Python conventions: 4-space indentation, snake_case for functions/variables, PascalCase for classes, UPPER_CASE for constants.
- Keep module names lowercase with underscores (for example, `metric_brackets.py`).
- Favor small, composable functions in `dimswe`
- Match existing typing and dataclass/pydantic patterns when extending configuration or model APIs.
- Every method must have good comments and doc strings
- Add useful comments for nontrivial code segments.

## Testing Guidelines
- Add unit tests for isolated logic and integration tests for cross-module workflows/CLI behavior.
- Name tests as `test_<feature>.py` and test functions as `test_<behavior>()`.
- Place shared fixtures in `tests/conftest.py`.
- For new CLI or pipeline paths, include at least one integration test under `tests/integration/`.

## Commit & Pull Request Guidelines
- You can create branches, push to them and open pull requests. You cannot push to main or merge pull requests.

## Configuration & Safety Notes
- Avoid committing large generated artifacts, model checkpoints, or local caches.
- Prefer deterministic settings (explicit seeds) in training/data-gen code when adding tests.
