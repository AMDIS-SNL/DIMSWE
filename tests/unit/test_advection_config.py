"""Unit tests of the advection model configuration and its variable set (TODO-advection-model step 1).

- AdvectionConfig.from_parameters: defaults, and a ValueError (or NotImplementedError for the
  transport operators' unsupported forms) for every invalid key;
- QuantitySpec: proxy kinds, base proxies, index sets and directions;
- AdvectedQuantitySet: the conforming space of every (degree, bundle, complex) in 1D, 2D and 3D,
  the name lists, and the initialization of the state from the initial condition.
"""
import numpy as np
import pytest

from dimswe.advection import AdvectedQuantitySet
from dimswe.advection_config import AdvectionConfig, QuantitySpec
from tests.conftest import make_advection_parameters


def config(dim, quantities, **model):
    """AdvectionConfig of a parameter dictionary with the given quantities."""
    return AdvectionConfig.from_parameters(make_advection_parameters(dim, quantities, **model), dim)


def test_defaults():
    """Degree defaults to dim, the 2D complex to curl-div, velocity space hdiv, mode auto."""
    cfg = config(2, [{'name': 'rho'}, 'phi'])
    assert cfg.names == ['rho', 'phi']
    rho = cfg.get('rho')
    assert (rho.form.degree, rho.form.bundle, rho.proxy_kind) == (2, 'S', 'density')
    assert (cfg.velocity_space, cfg.velocity_mode, cfg.boundary_data) == ('hdiv', 'auto', 'initial-condition')
    w = config(2, [{'name': 'w', 'degree': 1}]).get('w')
    assert (w.form.complex, w.proxy_kind, w.index_set) == ('curl-div', 'flux', ('x',))
    m = config(3, [{'name': 'm', 'bundle': 'CV'}]).get('m')
    assert (m.form.degree, m.proxy_kind, m.direction) == (3, 'cv', (1.0, 0.0, 0.0))


@pytest.mark.parametrize("quantities, model", [
    ([], {}),                                                      # no quantities
    ([{'name': 'rho'}, {'name': 'rho'}], {}),                      # duplicate names
    ([{'name': 'u'}], {}),                                         # reserved name
    ([{'name': 'velocity'}], {}),
    ([{'name': '1a'}], {}),                                        # not an identifier
    ([{'name': 'a', 'degree': 3}], {}),                            # degree out of range in 2D
    ([{'name': 'a', 'degree': 1.0}], {}),                          # not an integer
    ([{'name': 'a', 'degree': 0, 'complex': 'grad-curl'}], {}),    # complex on a 0-form
    ([{'name': 'a', 'degree': 1, 'complex': 'curl-grad'}], {}),    # unknown complex
    ([{'name': 'a', 'degree': 2, 'index_set': ['x']}], {}),        # index set on a density
    ([{'name': 'a', 'degree': 1, 'index_set': ['x', 'y']}], {}),   # wrong number of directions
    ([{'name': 'a', 'degree': 1, 'index_set': ['z']}], {}),        # not a 2D direction
    ([{'name': 'a', 'degree': 1, 'index_set': 'x'}], {}),          # not a list
    ([{'name': 'a', 'direction': [1, 0]}], {}),                    # direction on a scalar form
    ([{'name': 'a', 'bundle': 'CV', 'direction': [0, 0]}], {}),    # zero direction
    ([{'name': 'a', 'bundle': 'CV', 'direction': [1, 0, 0]}], {}), # wrong length
    ([{'name': 'a', 'bundle': 'XX'}], {}),                         # unknown bundle
    ([{'name': 'a', 'colour': 'red'}], {}),                        # unknown key
    ([{'name': 'a'}], {'velocity_space': 'cg'}),
    ([{'name': 'a'}], {'velocity_mode': 'implicit'}),
    ([{'name': 'a'}], {'forcing_terms': ['hyperviscosity']}),
    ([{'name': 'a'}], {'boundary_data': 'exact'}),
])
def test_invalid_config_raises(quantities, model):
    """Every invalid model key is a ValueError with a message."""
    with pytest.raises(ValueError):
        config(2, quantities, **model)


def test_essential_faces_are_rejected():
    """The advection model has natural faces only."""
    parameters = make_advection_parameters(2, periodic=False)
    parameters['model']['boundary_conditions']['left'] = 'essential'
    with pytest.raises(ValueError):
        AdvectionConfig.from_parameters(parameters, 2)


@pytest.mark.parametrize("entry", [{'name': 'a', 'bundle': 'VV'}, {'name': 'a', 'bundle': 'CV', 'degree': 1}])
def test_unsupported_transport_raises_not_implemented(entry):
    """VV forms and CV forms below top degree are not implemented by the transport operators."""
    with pytest.raises(NotImplementedError):
        config(2, [entry])


def test_proxy_kinds_and_base_proxies():
    """Proxy kinds per (dim, degree, complex) and the constant forms that shape the initial values."""
    cases = [  # (dim, entry, proxy kind, base proxy)
        (1, {'name': 'a', 'degree': 0}, 'scalar', 1.0),
        (1, {'name': 'a'}, 'density', 1.0),
        (1, {'name': 'a', 'bundle': 'CV'}, 'cv', 1.0),
        (2, {'name': 'a', 'degree': 1, 'complex': 'grad-curl', 'index_set': ['y']}, 'covector', (0.0, 1.0)),
        (2, {'name': 'a', 'degree': 1, 'complex': 'curl-div', 'index_set': ['x']}, 'flux', (0.0, 1.0)),
        (2, {'name': 'a', 'degree': 1, 'complex': 'curl-div', 'index_set': ['y']}, 'flux', (-1.0, 0.0)),
        (2, {'name': 'a', 'bundle': 'CV', 'direction': [0, 2]}, 'cv', (0.0, 2.0)),
        (3, {'name': 'a', 'degree': 1, 'index_set': ['z']}, 'covector', (0.0, 0.0, 1.0)),
        (3, {'name': 'a', 'degree': 2, 'index_set': ['y', 'z']}, 'flux', (1.0, 0.0, 0.0)),
        (3, {'name': 'a', 'degree': 2, 'index_set': ['x', 'z']}, 'flux', (0.0, -1.0, 0.0)),
        (3, {'name': 'a', 'degree': 2}, 'flux', (0.0, 0.0, 1.0)),          # default dx^dy
    ]
    for dim, entry, kind, base in cases:
        spec = config(dim, [entry]).get('a')
        assert isinstance(spec, QuantitySpec)
        assert spec.proxy_kind == kind, (dim, entry)
        assert spec.base_proxy() == base, (dim, entry)
        assert spec.is_scalar_valued == (kind in ('scalar', 'density'))
        assert spec.has_vector_proxy == (dim >= 2 and kind in ('covector', 'flux', 'cv'))


# every implemented quantity type, per dimension
ALL_QUANTITIES = {
    1: [{'name': 'a0', 'degree': 0}, {'name': 'a1'}, {'name': 'm', 'bundle': 'CV'}],
    2: [{'name': 'a0', 'degree': 0}, {'name': 'a1c', 'degree': 1, 'complex': 'grad-curl'},
        {'name': 'a1d', 'degree': 1, 'complex': 'curl-div'}, {'name': 'a2'}, {'name': 'm', 'bundle': 'CV'}],
    3: [{'name': 'a0', 'degree': 0}, {'name': 'a1', 'degree': 1}, {'name': 'a2', 'degree': 2}, {'name': 'a3'},
        {'name': 'm', 'bundle': 'CV'}],
}
# expected space attribute of the DeRhamComplex per quantity
EXPECTED_SPACES = {
    1: {'a0': 'CG', 'a1': 'DG', 'm': 'DGV'},
    2: {'a0': 'CG', 'a1c': 'Hcurl', 'a1d': 'Hdiv', 'a2': 'DG', 'm': 'DGV'},
    3: {'a0': 'CG', 'a1': 'Hcurl', 'a2': 'Hdiv', 'a3': 'DG', 'm': 'DGV'},
}


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_quantity_set_spaces_and_names(dim):
    """Every quantity lives in its conforming space; the name lists classify the quantities."""
    from types import SimpleNamespace
    from dimswe.meshes import get_mesh_and_spaces
    parameters = make_advection_parameters(dim, ALL_QUANTITIES[dim], n=3, order=1)
    mesh, spaces = get_mesh_and_spaces(parameters, SimpleNamespace(Lx=1.0, Ly=1.0, Lz=1.0, xc=0.5, yc=0.5))
    cfg = AdvectionConfig.from_parameters(parameters, dim)
    quantities = AdvectedQuantitySet(spaces, cfg)
    assert quantities.varlist == [entry['name'] for entry in ALL_QUANTITIES[dim]]
    for name, V in zip(quantities.varlist, quantities.spacelist):
        assert V == getattr(spaces, EXPECTED_SPACES[dim][name]), name
    assert set(quantities.scalar_names) == {name for name in quantities.varlist if name in ('a0', 'a1', 'a2', 'a3')
                                           and EXPECTED_SPACES[dim][name] in ('CG', 'DG')}
    assert quantities.density_names == [name for name in quantities.varlist if EXPECTED_SPACES[dim][name] == 'DG']
    expected_vectors = [] if dim == 1 else [name for name in quantities.varlist
                                            if EXPECTED_SPACES[dim][name] in ('Hcurl', 'Hdiv', 'DGV')]
    assert quantities.vector_names == expected_vectors
    assert quantities.dhdx_var_list == []
    assert quantities.get_variable(quantities.varlist[0]).role == 'inactive'


def test_quantity_set_without_spaces():
    """During symbolic tracing (no spaces) the name lists still work and spacelist is not set."""
    cfg = config(2, ALL_QUANTITIES[2])
    quantities = AdvectedQuantitySet(None, cfg)
    assert quantities.varlist == [entry['name'] for entry in ALL_QUANTITIES[2]]
    assert not hasattr(quantities, 'spacelist')
    with pytest.raises(TypeError):
        AdvectedQuantitySet(None, {'quantities': []})


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_initialize_from_initial_condition(dim):
    """initialize puts the initial value of every quantity into the state (projecting the Q-family Hcurl/Hdiv)."""
    from firedrake import Function, MixedFunctionSpace, assemble, dx, inner
    from dimswe.advection_initial_conditions import get_advection_initcond
    from dimswe.meshes import get_mesh_and_spaces
    # a wide profile (width 0.5), so that the coarse mesh resolves it
    parameters = make_advection_parameters(dim, ALL_QUANTITIES[dim], n=4, order=2, ics={'width': 0.5})
    initcond = get_advection_initcond(parameters)
    mesh, spaces = get_mesh_and_spaces(parameters, initcond)
    quantities = AdvectedQuantitySet(spaces, initcond.config)
    state = Function(MixedFunctionSpace(quantities.spacelist))
    subs = {name: state.subfunctions[i] for i, name in enumerate(quantities.varlist)}
    values = initcond.get_value(mesh, 0.0)
    quantities.initialize(values, subs)
    for name in quantities.varlist:
        size = assemble(inner(values[name], values[name]) * dx(domain=mesh))
        error = assemble(inner(subs[name] - values[name], subs[name] - values[name]) * dx)
        assert size > 1e-6 and error < 1e-2 * size, (name, error, size)
        assert np.all(np.isfinite(subs[name].dat.data_ro))
