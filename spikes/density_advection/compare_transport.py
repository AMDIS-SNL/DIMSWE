"""Full runs of the CF bracket with the transport velocities F and U and with the split form.

The cases are those of Wimmer, Cotter and Bauer (2020, arXiv 1901.06349), section 3:

- densitywave: their unit-square case. f = g = 5 and H = 1 are Bu = Ro = 0.2, and their end time 1 is sqrt(5) in units of L/c. Quadrilaterals;
- densitywave-tri: the same on triangles with the paper's spaces (DG1 depth, BDM2 velocity, CG3 vorticity: family P+, order 3);
- tc2, tc5: planar, thermal counterparts of their Williamson 2 (50 days) and 5 (25 days) runs, which are on the sphere;
- galewsky: planar counterpart of their Galewsky run (6 days): two opposite jets, thermal;
- doublevortex, turbulence, turbulence-thermal: not from the paper, flows with an enstrophy cascade; the first two also on triangles (-tri).
- sphere-tc2, sphere-tc5, sphere-galewsky: the cases of Williamson and of Galewsky on icosahedral spheres of curved triangles; --cells is the refinement. Williamson 2 has
  an exact solution;
- moist-doublevortex, moist-turbulence: saturated, or nearly, with condensation, clouds and rain (threewayphysics), which need non-negative water;
- thin-seamount, thin-densitywave(-strong): a vortex beside a seamount that nearly reaches the surface, and bores that nearly empty the layer.

`run` integrates one variant and stores samples, integrals and the time per step (Firedrake, serial or MPI); `compare` (numpy) tabulates.

    python3 spikes/density_advection/compare_transport.py run --case densitywave --cells 32 --variant F --output runs
    python3 spikes/density_advection/compare_transport.py compare runs/*.npz --output comparison

Every variant uses the same mesh, time step, solver tolerance and sampling points; only VARIANTS differs.
"""
import argparse
import json
import math
import os
import sys
import tempfile
import time

import numpy as np

#: name -> spatial-discretization keys. This is the only difference between the runs of a case
VARIANTS = {
    'F': dict(density_velocity='F', vorticity_velocity='F', use_split_form=False),
    'F-split': dict(density_velocity='F', vorticity_velocity='F', use_split_form=True),
    'Uh': dict(density_velocity='U', vorticity_velocity='F', use_split_form=False),
    'Uh-split': dict(density_velocity='U', vorticity_velocity='F', use_split_form=True),
    'Uhv': dict(density_velocity='U', vorticity_velocity='U', use_split_form=False),
    'Uhv-split': dict(density_velocity='U', vorticity_velocity='U', use_split_form=True),
    'Uv': dict(density_velocity='F', vorticity_velocity='U', use_split_form=False),
    'Fq': dict(density_velocity='F', vorticity_velocity='F', use_split_form=False, upwind_v=False),
    'Uhq': dict(density_velocity='U', vorticity_velocity='F', use_split_form=False, upwind_v=False),
    # the q variant with the stabilized potential vorticity; --alpha-density 0 --no-limiter gives h and q a common mass flux
    'Fq-projected': dict(density_velocity='F', vorticity_velocity='F', use_split_form=False, upwind_v=False, pv_stabilization='projected'),
    'Fq-apvm': dict(density_velocity='F', vorticity_velocity='F', use_split_form=False, upwind_v=False, pv_stabilization='apvm'),
    # the q variant with upwinded densities, which can be limited, and the stabilized q: different mass fluxes for h and q
    'Uhq-projected': dict(density_velocity='U', vorticity_velocity='F', use_split_form=False, upwind_v=False, pv_stabilization='projected'),
    # the same with the variance form: a centred depth and upwinded buoyancy, for a common mass flux with --no-limiter alone
    'Fqb': dict(density_velocity='F', vorticity_velocity='F', use_split_form=False, upwind_v=False, variance_form=True, alpha_depth=0.0),
    'Fqb-projected': dict(density_velocity='F', vorticity_velocity='F', use_split_form=False, upwind_v=False, variance_form=True, alpha_depth=0.0,
                          pv_stabilization='projected'),
    'LP': dict(use_split_form=False),   # the Lie-Poisson bracket
    # the F vorticity term changed to test why it breaks down; they need vorticity_test.patch (README)
    'Fs': dict(density_velocity='F', vorticity_velocity='F', use_split_form=False),   # 1 / avg(h) on facets
    'Fc': dict(density_velocity='F', vorticity_velocity='F', use_split_form=False),   # the CG projection of h everywhere
    'Fn': dict(density_velocity='F', vorticity_velocity='F', use_split_form=False),   # v x vtest: standard upwinding, no energy conservation
}
#: largest eigenvalue of the viscous stage times dx^2 / nu, with lam = 2 nu, order 2 on quadrilaterals (docs: cfg-thermoviscousmetric)
VISCOUS_EIGENVALUE = {'cf': 274 + 2 * 120, 'lp': 180 + 2 * 72}
#: seconds per L/c of the planar Earth cases, for the end times in days
_TC_TIME = 2 * math.pi * 6371120.0 / math.sqrt(9.80616 * 5960.0)
#: the same on the sphere, in units of radius/c
_SPHERE_TC_TIME, _SPHERE_GALEWSKY_TIME = 6371220.0 / math.sqrt(9.80616 * 5960.0), 6371220.0 / math.sqrt(9.80616 * 1.0e4)
_GALEWSKY_TIME = 2 * math.pi * 6371220.0 * math.cos(math.pi / 4) / math.sqrt(9.80616 * 1.0e4)
#: name -> initial condition, aspect ratio nx/ny, order, family, base cells (nx) with its steps, end time in L/c, output intervals,
#: and the grid (points in x) on which every mesh of the case is sampled. The steps give dt = 0.8 node spacings / max(|v| + sqrt(S))
CASES = {
    # 5 times the paper's end time: small-scale noise needs time to build up; output 10 of 50 is the paper's end time
    'densitywave': dict(ic='densitywave', aspect=1, order=2, family='Q', cells=32, steps=1300, end=5 * math.sqrt(5.0), outputs=50, grid=256),
    'densitywave-tri': dict(ic='densitywave', aspect=1, order=3, family='P+', cells=32, steps=2600, end=5 * math.sqrt(5.0), outputs=50, grid=256),
    # the same before the waves steepen into bores (t about 0.8), for the accuracy on a smooth solution
    'densitywave-smooth': dict(ic='densitywave', aspect=1, order=2, family='Q', cells=32, steps=60, end=0.5, outputs=10, grid=256),
    'densitywave-smooth-tri': dict(ic='densitywave', aspect=1, order=3, family='P+', cells=32, steps=120, end=0.5, outputs=10, grid=256),
    'tc2': dict(ic='TC2', aspect=1, order=2, family='Q', cells=32, steps=2500, end=50 * 86400 / _TC_TIME, outputs=50, grid=256),
    'tc5': dict(ic='TC5', aspect=1, order=2, family='Q', cells=64, steps=2500, end=25 * 86400 / _TC_TIME, outputs=50, grid=256),
    # two merging vortices, with a small buoyancy anomaly: an enstrophy cascade without bores
    'doublevortex': dict(ic='doublevortex', ic_keys={'ox': 0.1, 'oy': 0.1}, aspect=1, order=2, family='Q', cells=32, steps=1500, end=14.0, outputs=50, grid=256),
    'doublevortex-tri': dict(ic='doublevortex', ic_keys={'ox': 0.1, 'oy': 0.1}, aspect=1, order=3, family='P+', cells=32, steps=3000, end=14.0, outputs=50, grid=256),
    # a balanced random field that decays into vortices: the longest enstrophy cascade of these cases, about 25 turnover times; and with a buoyancy of its own
    'turbulence': dict(ic='geostrophicturbulence', ic_keys={'seed': 0, 'Bu': 27.7, 'Ro': 0.307, 'k_min': 2, 'k0': 3, 'k_max': 6, 'buoyancy': 'balanced'},
                       aspect=1, order=2, family='Q', cells=32, steps=2700, end=25.0, outputs=50, grid=256),
    'turbulence-tri': dict(ic='geostrophicturbulence', ic_keys={'seed': 0, 'Bu': 27.7, 'Ro': 0.307, 'k_min': 2, 'k0': 3, 'k_max': 6, 'buoyancy': 'balanced'},
                           aspect=1, order=3, family='P+', cells=32, steps=5400, end=25.0, outputs=50, grid=256),
    'turbulence-thermal': dict(ic='geostrophicturbulence', aspect=1, order=2, family='Q', cells=32, steps=2700, end=25.0, outputs=50, grid=256,
                               ic_keys={'seed': 0, 'Bu': 27.7, 'Ro': 0.307, 'k_min': 2, 'k0': 3, 'k_max': 6, 'buoyancy': 'random', 'buoyancy_amplitude': 0.05}),
    'galewsky': dict(ic='galewsky', aspect=2, order=2, family='Q', cells=128, steps=2220, end=6 * 86400 / _GALEWSKY_TIME, outputs=60, grid=512),
    # on the sphere: cells is the refinement of the icosahedron, and the steps are those of the cfgs (300 s and 240 s at refinement 4)
    'sphere-tc2': dict(ic='sphere-tc2', cfg='cfg/tswe-sphere-tc2.cfg', sphere=True, order=3, family='P+', cells=4, steps=1450, end=5 * 86400 / _SPHERE_TC_TIME,
                       outputs=50, grid=360),
    'sphere-tc5': dict(ic='sphere-tc5', cfg='cfg/tswe-sphere-tc5.cfg', sphere=True, order=3, family='P+', cells=4, steps=2900, end=10 * 86400 / _SPHERE_TC_TIME,
                       outputs=50, grid=360),
    'sphere-galewsky': dict(ic='sphere-galewsky', cfg='cfg/tswe-sphere-galewsky.cfg', sphere=True, order=3, family='P+', cells=4, steps=2200,
                            end=6 * 86400 / _SPHERE_GALEWSKY_TIME, outputs=50, grid=360),
    # moist: the flows of doublevortex and turbulence with vapour at or near saturation
    'moist-doublevortex': dict(ic='doublevortex', cfg='cfg/mtswe-cf-physics.cfg', moist=True, ic_keys={'ox': 0.1, 'oy': 0.1, 'subsaturation': 0.0}, aspect=1, order=2,
                               family='Q', cells=32, steps=1500, end=14.0, outputs=50, grid=256),
    'moist-turbulence': dict(ic='geostrophicturbulence', cfg='cfg/mtswe-cf-physics.cfg', moist=True, aspect=1, order=2, family='Q', cells=32, steps=2700, end=25.0,
                             outputs=50, grid=256, ic_keys={'seed': 0, 'Bu': 27.7, 'Ro': 0.307, 'k_min': 2, 'k0': 3, 'k_max': 6, 'buoyancy': 'balanced',
                                                            'subsaturation': 0.01}),
    # thin layers. A vortex beside a seamount that leaves a twentieth of the mean depth
    'thin-seamount': dict(ic='vortexovertopography', ic_keys={'topography': 'seamount', 'topography_height': 0.96, 'topography_width': 0.05, 'ox': 0.1, 'oy': 0.0,
                                                              'Bu': 31.1, 'Ro': 0.5, 'radius': 0.05}, aspect=1, order=2, family='Q', cells=32, steps=1100, end=10.0,
                          outputs=50, grid=256),
    # and the density wave with 2.5 and 4 times the velocity: its bores leave a twentieth of the depth, or less, behind them
    'thin-densitywave': dict(ic='densitywave', ic_keys={'Ro': 0.5}, aspect=1, order=2, family='Q', cells=32, steps=1300, end=2.5 * math.sqrt(5.0), outputs=50, grid=256),
    'thin-densitywave-strong': dict(ic='densitywave', ic_keys={'Ro': 0.8}, aspect=1, order=2, family='Q', cells=32, steps=3000, end=2.5 * math.sqrt(5.0), outputs=50,
                                    grid=256),
}
FIELDS = ('u', 'v', 'h', 'theta', 'zeta', 'q', 'div')
#: the mixing ratios of moist runs, and the densities they are the ratios of
WATER = {'qv': 'Qv', 'qc': 'Qc', 'qr': 'Qr'}
#: where the samples lie in each square of the sampling grid: off the centre, so that no point is on a cell edge or a triangle's diagonal
OFFSET = (0.57, 0.46)


def add_viscosity(parameters, setup, cells, nu, C_s):
    """Add the thermoviscous bracket (viscosity nu, Smagorinsky constant C_s, no conduction) as an SSPRK33 stage after each step.

    The substeps keep dt_sub times the largest eigenvalue below 0.8 of the limit 2.51, for nu plus the eddy viscosity
    (C_s Delta)^2 S, Delta = dx / order, at S = 0.5 / Delta: a velocity jump of 0.5 (more than the bores have) over one node spacing.
    """
    assert setup['family'] == 'Q' and setup['order'] == 2, 'the eigenvalues are those of order 2 on quadrilaterals'
    model, stepping = parameters['model'], parameters['timestepping']
    model['metric_bracket'] = 'thermoviscousmetric'
    parameters['thermoviscousmetric'] = {'nu': nu, 'C_s': C_s}
    spacing = 1.0 / cells
    largest = nu + C_s ** 2 * 0.5 * spacing / setup['order']
    substeps = math.ceil(stepping['dt'] * VISCOUS_EIGENVALUE[model['poisson_bracket']] * largest / spacing ** 2 / (0.8 * 2.51))
    stepping.update(method='LieSplit', termlist=[['model'], ['thermoviscousmetric']], timestepper_list=['SSPKG64', 'SSPRK33'],
                    subcycle_list=[1, substeps])


def parameters_for(case, cells, variant, steps_factor, alpha_s, limiter, nu=0.0, C_s=0.0, weights=None, tracer=None, fluxes=None, pv_constant=None,
                   damping=None, hyper=None, hyper_substeps=4, ic_keys=None):
    """The full cfg of a run.

    nu, C_s: viscosity and Smagorinsky constant (add_viscosity); weights: alpha_density, alpha_velocity, alpha_m;
    tracer: whether to add the tracer T1; fluxes: positivity_limiter entries;
    pv_constant: pv_stabilization_c; damping: the depthdamping block, or None for no damping;
    hyper, hyper_substeps: the hyperthermoviscousmetric block (or None), and the substeps of its stage;
    ic_keys: initial-conditions keys that replace those of the case.
    """
    from dimswe.parameters import get_parameters
    setup = CASES[case]
    parameters, moist, sphere = get_parameters(setup.get('cfg', 'cfg/tswe-galewsky.cfg')), setup.get('moist', False), setup.get('sphere', False)
    parameters['initial-conditions'] = {'name': setup['ic'], 'tracer_init_conds': [], 'dg_tracer_init_conds': [], **setup.get('ic_keys', {}), **(ic_keys or {})}
    parameters.pop('hyperviscosity', None)
    assert parameters['model']['forcing_terms'] == (['positivitylimiter', 'threewayphysics'] if moist else []) and parameters['model']['metric_bracket'] == 'none'
    if sphere:
        parameters['mesh']['refinement'] = cells
    else:
        parameters['mesh'].update(nx=cells, ny=cells // setup['aspect'], simplicial_cells=setup['family'] == 'P+')
        if setup['family'] == 'P+':
            parameters['mesh']['diagonal'] = 'left'
    space = parameters['spatial-discretization']
    space.update(order=setup['order'], family=setup['family'], alpha_s=alpha_s, **{'upwind_v': True, **VARIANTS[variant]})
    space.update(weights or {})
    if pv_constant is not None:
        space['pv_stabilization_c'] = pv_constant
    os.environ['VORTICITY_TEST'] = variant if variant in ('Fs', 'Fc', 'Fn') else ''
    if os.environ['VORTICITY_TEST']:
        from pathlib import Path
        from dimswe import poisson_brackets
        if 'VORTICITY_TEST' not in Path(poisson_brackets.__file__).read_text():
            raise ValueError(f'variant {variant} needs vorticity_test.patch; without it the run would silently be F')
    if variant == 'LP':
        parameters['model']['poisson_bracket'] = 'lp'
    if tracer:
        parameters['model']['tracer_names'] = ['T1']
        parameters['initial-conditions']['tracer_init_conds'] = ['gaussian']
    if fluxes:
        space['positivity_limiter'] = dict(fluxes)
    if not limiter:
        space['positivity_limiter'] = {'densities': []}
    outputs = setup['outputs']
    finer = 2.0 ** (cells - setup['cells']) if sphere else cells / setup['cells']
    steps = outputs * math.ceil(setup['steps'] * steps_factor * finer / outputs)
    parameters['timestepping'].update(method='LieSplit' if moist else 'SSPKG64', dt_type='direct', dt=setup['end'] / steps, num_steps=steps)
    parameters['output'].update(output_freq=steps // outputs, stat_freq=steps // outputs, output_aux_vars=False, loglevel=0)
    if damping:
        # advanced with the model: SSPKG64 is not a LieSplit, so it takes every term
        parameters['model']['metric_bracket'] = 'depthdamping'
        parameters['depthdamping'] = damping
    if moist:
        # the phase change needs non-negative water, which a stage of the limiter gives it; runs without any limiter go without
        assert not (hyper or nu or C_s), 'moist runs: the damping is the only metric bracket here'
        stages = ([['positivitylimiter']] if limiter else []) + [['threewayphysics']]
        parameters['model']['forcing_terms'] = [name for names in stages for name in names]
        parameters['timestepping'].update(termlist=[['model'] + (['depthdamping'] if damping else [])] + stages,
                                          timestepper_list=['SSPKG64'] + ['Euler'] * len(stages), subcycle_list=[1] * (1 + len(stages)))
    if hyper:
        assert not damping and not nu and not C_s, 'one metric bracket at a time'
        parameters['model']['metric_bracket'] = 'hyperthermoviscousmetric'
        parameters['hyperthermoviscousmetric'] = hyper
        # its eigenvalues grow with the fourth power of the wavenumber: a stage of its own after each step (the model warns if the substeps are too few)
        parameters['timestepping'].update(method='LieSplit', termlist=[['model'], ['hyperthermoviscousmetric']], timestepper_list=['SSPKG64', 'SSPRK33'],
                                          subcycle_list=[1, hyper_substeps])
    if nu or C_s:
        assert not damping, 'one metric bracket at a time'
        add_viscosity(parameters, setup, cells, nu, C_s)
    return parameters


class PointSampler:
    """Values of expressions at a uniform grid of points inside the cells, on rank 0."""

    def __init__(self, mesh, grid, aspect):
        """grid points in x and grid/aspect in y; the domain is [0, 1] x [0, 1/aspect]."""
        from firedrake import Function, FunctionSpace, VertexOnlyMesh
        self.shape = (grid, grid // aspect)
        x, y = ((np.arange(count) + offset) / grid for count, offset in zip(self.shape, OFFSET))
        points = np.stack(np.meshgrid(x, y, indexing='ij'), axis=-1).reshape(-1, 2)
        self.points = VertexOnlyMesh(mesh, points, redundant=True, missing_points_behaviour='error')
        self.space = FunctionSpace(self.points, 'DG', 0)
        self.ordered = Function(FunctionSpace(self.points.input_ordering, 'DG', 0))
        self.comm = mesh.comm

    def __call__(self, expression):
        """The values [i_x, i_y] on rank 0, None on the others."""
        from firedrake import assemble, interpolate
        values = assemble(interpolate(expression, self.space))
        self.ordered.interpolate(values)
        local = self.ordered.dat.data_ro.copy()
        # with redundant=True rank 0 holds all input points
        assert self.comm.rank > 0 or local.size == self.shape[0] * self.shape[1]
        return local.reshape(self.shape) if self.comm.rank == 0 else None


class SphereSampler:
    """Values of expressions on a sphere at points of equal longitudes and equal areas, on rank 0. Vectors give the eastward and northward components."""

    def __init__(self, mesh, grid):
        """grid longitudes and grid/2 latitudes, whose sines are equally spaced, so that plain means over the points are means over the sphere."""
        from dimswe.plotting import sphere

        def equal_areas(shape):
            """lonlat_grid with latitudes of equal areas."""
            longitudes, _, _ = regular(shape)
            sines = -1.0 + (np.arange(shape[0]) + 0.5) * 2.0 / shape[0]
            lon, height = np.meshgrid(np.radians(longitudes), sines)
            return longitudes, np.degrees(np.arcsin(sines)), np.stack([np.sqrt(1 - height ** 2) * np.cos(lon), np.sqrt(1 - height ** 2) * np.sin(lon), height], axis=-1)
        regular, sphere.lonlat_grid = sphere.lonlat_grid, equal_areas
        try:
            self.sampler = sphere.LonLatSampler(mesh, (grid // 2, grid))
        finally:
            sphere.lonlat_grid = regular
        self.mesh, self.space = mesh, sphere._lattice_space

    def __call__(self, expression):
        """The values [latitude, longitude] (and the component of a vector) on rank 0, None on the others."""
        from firedrake import Function
        return self.sampler.sample(Function(self.space(self.mesh, self.sampler.subdivisions, expression.ufl_shape)).interpolate(expression))


class Stop(Exception):
    """The run has left the range of finite or physical values."""


def run(args):
    """Integrate one run; on a blow-up keep what there is until then."""
    import firedrake
    from firedrake import COMM_WORLD, ConvergenceError, FunctionSpace, assemble, div, inner, project
    import run_model as runner
    from dimswe.parameters import overall_solver_parameters
    parameters = parameters_for(args.case, args.cells, args.variant, args.steps_factor, args.alpha_s, not args.no_limiter,
                                nu=args.nu or (args.nu_cells or 0.0) / args.cells, C_s=args.smagorinsky,
                                weights={key: value for key, value in (('alpha_density', args.alpha_density), ('alpha_velocity', args.alpha_velocity), ('alpha_m', args.alpha_m))
                                         if value is not None},
                                tracer=args.tracer, fluxes=json.loads(args.fluxes) if args.fluxes else None, pv_constant=args.pv_constant,
                                damping=json.loads(args.damping) if args.damping else None,
                                hyper=json.loads(args.hyper) if args.hyper else None, hyper_substeps=args.hyper_substeps,
                                ic_keys=json.loads(args.ic) if args.ic else None)
    setup, stepping = CASES[args.case], parameters['timestepping']
    if args.max_steps:
        # timing only: the same dt, fewer steps, two outputs
        stepping['num_steps'] = args.max_steps
        parameters['output'].update(output_freq=args.max_steps, stat_freq=args.max_steps)
    if args.until_output:
        # the same dt and output times, but only the first outputs
        stepping['num_steps'] = args.until_output * parameters['output']['output_freq']
    for options in overall_solver_parameters.values():
        options.pop('ksp_converged_reason', None)
    if args.rtol:
        for name in ('erkstage-f', 'erkstage-aux', 'qdiag', 'zetadiag', 'etadiag'):
            overall_solver_parameters[name] = {**overall_solver_parameters[name], 'ksp_rtol': args.rtol}
    directory = COMM_WORLD.bcast(tempfile.mkdtemp() if COMM_WORLD.rank == 0 else None)
    parameters['output']['outfile_name'] = os.path.join(directory, 'sim')

    # time only the steps, not diagnostics and output
    step_seconds, build = [], runner.get_timestepper

    def timed_timestepper(*positional, **named):
        """get_timestepper, with the wall time of every step recorded."""
        stepper = build(*positional, **named)
        step = stepper.take_forward_step

        def timed(*a, **k):
            """One step, between barriers."""
            COMM_WORLD.barrier()
            begin = time.perf_counter()
            step(*a, **k)
            COMM_WORLD.barrier()
            step_seconds.append(time.perf_counter() - begin)
        stepper.take_forward_step = timed
        return stepper
    runner.get_timestepper = timed_timestepper

    if args.tracer:
        # the tracer starts as a constant multiple of the depth, in the depth's own space: it should stay that
        from dimswe import models
        initialize = models.MetriplecticModel.initialize

        def initialize_with_tracer(model, state, *a, **k):
            """The model's initialization, then T1 = c h."""
            result = initialize(model, state, *a, **k)
            state['T1'].dat.data[:] = args.tracer * state['h'].dat.data_ro
            return result
        models.MetriplecticModel.initialize = initialize_with_tracer

    names = FIELDS + (tuple(WATER) if setup.get('moist') else ())
    samples, integrals, times, holder = {name: [] for name in names}, [], [], {}

    def store(model, xn, xn_sub, t, step, output_step):
        """Sample the state and its integrals; stop when it is no longer finite or a layer has emptied."""
        if 'sampler' not in holder:
            sampler = SphereSampler(model.mesh, setup['grid']) if setup.get('sphere') else PointSampler(model.mesh, setup['grid'], setup['aspect'])
            holder.update(sampler=sampler, model=model, linear=FunctionSpace(model.mesh, 'DQ' if setup['family'] == 'Q' else 'DG', 1))
        sampler, dx = holder['sampler'], model.spaces.dx
        diagnostics = model.diagnostics.get_diagnostics()
        h, S, q, zeta = xn_sub['h'], xn_sub['S'], diagnostics['q'], diagnostics['zeta']
        v = xn_sub['m'] / h if args.variant == 'LP' else xn_sub['v']
        if args.tracer:
            ratio = sampler(xn_sub['T1'] / h)
            if COMM_WORLD.rank == 0:
                print('TRACER', args.label, args.cells, args.variant, f"c = {args.tracer:g} t = {float(t):.3f} largest relative change of T1/h: "
                      f"{np.abs(ratio / args.tracer - 1).max():.3e}, rms {np.sqrt(np.mean((ratio / args.tracer - 1) ** 2)):.3e}", flush=True)
        if setup.get('sphere'):
            # the sampler turns vectors into their eastward and northward components
            velocity = sampler(v)
            values = {'u': velocity[..., 0], 'v': velocity[..., 1]} if COMM_WORLD.rank == 0 else {'u': None, 'v': None}
        else:
            values = {'u': sampler(v[0]), 'v': sampler(v[1])}
        values.update({name: sampler(expression) for name, expression in (('h', h), ('theta', S / h), ('zeta', zeta), ('q', q), ('div', div(v)))})
        values.update({name: sampler(xn_sub[WATER[name]] / h) for name in names if name in WATER})
        # the part of q that is not linear in each cell: a measure of noise that needs no grid
        unresolved = q - project(q, holder['linear'])
        good = COMM_WORLD.bcast(all(np.isfinite(field).all() for field in values.values()) and values['h'].min() > 0
                                if COMM_WORLD.rank == 0 else None)
        row = [assemble(form * dx) for form in (0.5 * h * inner(v, v), 0.5 * zeta ** 2, 0.5 * h * q ** 2, h * q, div(v) ** 2, 0.5 * S ** 2 / h,
                                                 0.5 * h * unresolved ** 2)]
        if COMM_WORLD.rank == 0:
            print(f"{args.case} {args.cells} {args.variant}: step {step}, t = {float(t):.4f}, ok = {good}, "
                  f"{np.median(step_seconds) if step_seconds else 0:.3f} s per step", flush=True)
        holder['step'] = step
        if not good:
            raise Stop
        times.append(float(t))
        integrals.append(row)
        if COMM_WORLD.rank == 0:
            for name, field in values.items():
                samples[name].append(field.astype(np.float64))

    failed = np.nan
    try:
        runner.run_model(parameters, output_callback=store)
    except (Stop, ConvergenceError) as problem:
        failed = stepping['dt'] * holder['step']
        if COMM_WORLD.rank == 0:
            print(f"FAILED {args.case} {args.cells} {args.variant}: {type(problem).__name__} {problem} after t = {failed:.3f}", flush=True)
    statistics = holder['model'].get_statistics()
    if COMM_WORLD.rank == 0:
        count, energy = len(times), np.asarray(statistics['total_energy'])
        print('ENERGY', args.case, args.cells, args.variant, args.label or '', f"dt = {stepping['dt']:.3e}, (E - E0) / K0 at outputs 1, 2, 10, 20, ...:",
              ' '.join(f'{(energy[index] - energy[0]) / integrals[0][0]:.2e}' for index in range(count) if index in (1, 2) or index and index % 10 == 0),
              'K / K0:', f'{integrals[-1][0] / integrals[0][0]:.4f}', flush=True)
        print('LOWEST', args.case, args.cells, args.variant, args.label or '',
              ' '.join(f'{name}={np.min(np.asarray(value)[:count]):.3e}' for name, value in statistics.items() if name.endswith('min_min') or name.endswith('theta_min')),
              'largest', ' '.join(f'{name}={np.max(np.asarray(value)[:count]):.3e}' for name, value in statistics.items() if 'fraction' in name or 'courant' in name), flush=True)
        os.makedirs(args.output, exist_ok=True)
        name = '_'.join([args.case, str(args.cells), args.variant] + ([args.label] if args.label else []))
        # every output of the scalars; the fields every fifth output, which is enough for the errors and plots
        kept = [index for index in range(len(times)) if index % 5 == 0]
        np.savez_compressed(
            os.path.join(args.output, name + '.npz'), case=args.case, cells=args.cells, variant=args.variant, label=args.label or '',
            alpha_s=args.alpha_s, times=times, field_times=[times[index] for index in kept], failed=failed, dt=stepping['dt'],
            steps=stepping['num_steps'], rtol=args.rtol or 0.0, ranks=COMM_WORLD.size, step_seconds=step_seconds, integrals=integrals,
            firedrake=str(firedrake.__version__) if hasattr(firedrake, '__version__') else '',
            **{'field_' + key: np.array([fields[index] for index in kept], dtype=np.float32)
               for key, fields in samples.items()},
            **{'stat_' + key: np.asarray(value)[:len(times)] for key, value in statistics.items()})


# ------------------------------------------------------------------------------------------ comparison (no Firedrake)
def small_scale_rms(values, cells):
    """RMS of the part of a sampled field with wavelength below two cells, max(|k_x|, |k_y|) > cells/2 (in units of 1/Lx)."""
    nx, ny = values.shape
    power = np.abs(np.fft.fft2(values) / values.size) ** 2
    kx, ky = np.abs(np.fft.fftfreq(nx, 1.0 / nx)), np.abs(np.fft.fftfreq(ny, 1.0 / nx))
    return float(np.sqrt(power[np.maximum(kx[:, None], ky[None, :]) > cells / 2].sum()))


def rms(values):
    """Root mean square."""
    return float(np.sqrt(np.mean(np.square(values))))


def error(data, reference, index, name):
    """RMS difference of the samples, relative to the RMS deviation of the reference from its mean (velocity: both components)."""
    names = ('u', 'v') if name == 'velocity' else (name,)
    mine, exact = ([one['field_' + part][index].astype(float) for part in names] for one in (data, reference))
    scale = math.sqrt(sum(rms(part - part.mean()) ** 2 for part in exact))
    return math.sqrt(sum(rms(a - b) ** 2 for a, b in zip(mine, exact))) / scale


def pv_variance(data, index):
    """0.5 int h (q - q_mean)^2 with the mass-weighted mean of q: the part of the potential enstrophy that can cascade."""
    potential_enstrophy, circulation = data['integrals'][index, 2:4]
    return float(potential_enstrophy - 0.5 * circulation ** 2 / data['stat_total_h'][index])


def buoyancy_variance(data, index):
    """0.5 int h (b - b_mean)^2 of the buoyancy b = S / h with its mass-weighted mean."""
    return float(data['integrals'][index, 5] - 0.5 * data['stat_total_S'][index] ** 2 / data['stat_total_h'][index])


def buoyancy_variance_left(data, index):
    """The buoyancy variance relative to the start; NaN for a uniform buoyancy, and for runs stored before it was recorded."""
    if data['integrals'].shape[1] < 6 or buoyancy_variance(data, 0) <= 1e-9 * data['integrals'][0, 5]:
        return float('nan')
    return buoyancy_variance(data, index) / buoyancy_variance(data, 0)


def summary(data, references):
    """The numbers of one run at its last output."""
    cells, last = int(data['cells']), len(data['field_times']) - 1
    energy, integrals = data['stat_total_energy'], data['integrals']
    seconds = data['step_seconds']
    result = {'case': str(data['case']), 'cells': cells, 'variant': str(data['variant']), 'label': str(data['label']), 'end': float(data['times'][-1]),
              'failed': float(data['failed']), 'dt': float(data['dt']), 'seconds per step': float(np.median(seconds[len(seconds) // 5:])),
              'energy change': float(energy[-1] / energy[0] - 1), 'energy change / kinetic': float((energy[-1] - energy[0]) / integrals[0, 0]),
              'largest energy change': float(np.abs(energy / energy[0] - 1).max()),
              'mass change': float(np.abs(data['stat_total_h'] / data['stat_total_h'][0] - 1).max()),
              'S change': float(np.abs(data['stat_total_S'] / data['stat_total_S'][0] - 1).max()),
              'enstrophy left': float(integrals[-1, 1] / integrals[0, 1]), 'potential enstrophy left': float(integrals[-1, 2] / integrals[0, 2]),
              'PV variance left': pv_variance(data, -1) / pv_variance(data, 0),
              'buoyancy variance left': buoyancy_variance_left(data, -1),
              'divergence rms': float(np.sqrt(integrals[-1, 4])),
              'theta min': float(data['field_theta'][last].min()), 'theta max': float(data['field_theta'][last].max())}
    for name in ('u', 'v', 'h', 'theta', 'zeta', 'div'):
        result['small scales ' + name] = small_scale_rms(data['field_' + name][last].astype(float), cells)
    for label, reference in references.items():
        common = min(last, len(reference['field_times']) - 1)
        for index in range(1, common + 1):
            if abs(float(reference['field_times'][index]) - float(data['field_times'][index])) > 1e-9:
                raise ValueError('output times differ')
        for index in (index for index in (1, 2, 3, 4, 5, 10, 12) if index <= common):
            for name in ('velocity', 'h', 'theta', 'zeta'):
                if name == 'theta' and rms(reference['field_theta'][index] - reference['field_theta'][index].mean()) < 1e-6:
                    continue
                result[f'error {name} output {5 * index} vs {label}'] = error(data, reference, index, name)
    if str(data['case']) == 'tc2':
        # the initial state is an exact steady state
        for index in (1, last // 2, last):
            for name in ('velocity', 'h', 'theta'):
                names = ('u', 'v') if name == 'velocity' else (name,)
                scale = math.sqrt(sum(rms(data['field_' + part][0] - data['field_' + part][0].mean()) ** 2 for part in names))
                result[f'drift {name} output {5 * index}'] = math.sqrt(
                    sum(rms(data['field_' + part][index] - data['field_' + part][0]) ** 2 for part in names)) / scale
    return result


def compare(args):
    """Tabulate the runs. References: the complete runs of the same case with F, Uhv and LP on every finer mesh, unlabelled or with the
    label of the run (so runs with a fixed viscosity are compared with finer ones of that viscosity), and the finer runs whose label starts with 'ref'.

    Errors against more than one variant show whether a variant only looks better because the reference uses it too.
    """
    runs = [np.load(name) for name in sorted(args.files)]
    results = []
    for data in runs:
        case = str(data['case']).replace('-tri', '')
        references = {f"{one['variant']} {one['cells']} {one['label']}".strip(): one for one in runs
                      if str(one['case']) == case and int(one['cells']) > int(data['cells']) and np.isnan(one['failed'])
                      and (str(one['variant']) in ('F', 'Uhv', 'LP') and str(one['label']) in ('', str(data['label'])) or str(one['label']).startswith('ref'))}
        result = summary(data, references)
        # how much the choice of variant changes the result at all: the difference to the F run of the same mesh and label
        for one in runs:
            same = all(str(one[key]) == str(data[key]) for key in ('case', 'cells', 'label'))
            if same and str(one['variant']) == 'F' and str(data['variant']) != 'F' and len(one['field_times']) == len(data['field_times']):
                for name in ('velocity', 'h', 'zeta'):
                    result['from F ' + name] = error(data, one, -1, name)
        results.append(result)
    for result in results:
        print('RESULT', json.dumps({key: value if isinstance(value, (str, int)) else float(f'{value:.4g}') for key, value in result.items()}))
    os.makedirs(args.output, exist_ok=True)
    with open(os.path.join(args.output, 'comparison.json'), 'w') as stream:
        json.dump(results, stream, indent=1)


def main():
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest='command', required=True)
    one = commands.add_parser('run')
    one.add_argument('--case', required=True, choices=CASES)
    one.add_argument('--cells', type=int, required=True)
    one.add_argument('--variant', required=True, choices=VARIANTS)
    one.add_argument('--alpha-s', type=float, default=1.0, help='upwinding weight of the densities and of the velocity in the vorticity term: 1 = full, 0 = centred')
    one.add_argument('--no-limiter', action='store_true')
    one.add_argument('--alpha-density', type=float, help='weight of the densities alone (default: alpha-s)')
    one.add_argument('--alpha-velocity', type=float, help='weight of the velocity alone (default: alpha-s)')
    one.add_argument('--alpha-m', type=float, help='LP: weight of the momentum as a whole, instead of --alpha-velocity')
    one.add_argument('--nu', type=float, help='viscosity of the thermoviscous bracket')
    one.add_argument('--nu-cells', type=float, help='viscosity times the number of cells: a viscosity proportional to the cell size')
    one.add_argument('--smagorinsky', type=float, default=0.0, help='Smagorinsky constant of the thermoviscous bracket')
    one.add_argument('--tracer', type=float, help='add a tracer that starts as this multiple of the depth, and report how far its ratio to the depth drifts')
    one.add_argument('--fluxes', help='positivity_limiter entries as JSON')
    one.add_argument('--pv-constant', type=float, help='the constant of the PV stabilization (variants with projected or apvm)')
    one.add_argument('--damping', help='the depthdamping block as JSON, for example {"c_d": 0.1}: damps grid-scale gravity waves')
    one.add_argument('--hyper', help='the hyperthermoviscousmetric block as JSON: fourth-order viscosity and conduction')
    one.add_argument('--hyper-substeps', type=int, default=4)
    one.add_argument('--ic', help='initial-conditions keys as JSON that replace those of the case')
    one.add_argument('--steps-factor', type=float, default=1.0, help='multiplies the number of steps')
    one.add_argument('--max-steps', type=int, help='stop early (timing runs)')
    one.add_argument('--until-output', type=int, help='stop after this many outputs (fine references of the first part of a run)')
    one.add_argument('--rtol', type=float, help="relative tolerance of the stage solves; default: the model's")
    one.add_argument('--label', help='appended to the file name')
    one.add_argument('--output', default='runs')
    one.set_defaults(function=run)
    both = commands.add_parser('compare')
    both.add_argument('files', nargs='+')
    both.add_argument('--output', default='comparison')
    both.set_defaults(function=compare)
    args = parser.parse_args()
    sys.path.insert(0, os.getcwd())
    args.function(args)


if __name__ == '__main__':
    main()
