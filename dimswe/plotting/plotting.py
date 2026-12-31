"""Low-level 2D/1D plotting and animation utilities for DIMSWE run outputs.

Functions work directly with Firedrake Functions and matplotlib. They are called by the
higher-level drivers ``plot_adv_dens`` and ``plot_maxwell``. The key public helpers are
``plot_variable`` (dispatch by dimension and type), ``animate_scalar2D`` (animation over
all saved time steps) and ``plot_statistic`` / ``plot_positivity_statistics`` for diagnostics.
Fields on spheres are drawn as longitude-latitude maps (dimswe.plotting.sphere).
"""
import matplotlib.pyplot as plt
from firedrake.pyplot import tricontourf, tricontour, tripcolor, quiver, triplot, plot
import matplotlib.animation as animation
import numpy as np

from .sphere import draw_map, draw_vector_map, is_sphere_mesh, lonlat_sampler

# colormap for fields drawn centred on zero (negative values of positivity diagnostics stand out)
DIVERGING_CMAP = "RdBu_r"

# names of the vector-valued fields of the shallow-water models (models without
# get_vector_variable_names, see vector_variable_names)
DEFAULT_VECTOR_VARIABLES = ('m', 'v', 'u', 'F')


def vector_variable_names(model):
    """The names of a model's vector-valued fields (quiver plots), from the model if it knows them.

    Models with vector proxies of their own (the advection model's k-forms, velocity) provide
    get_vector_variable_names(); the shallow-water models use DEFAULT_VECTOR_VARIABLES.
    """
    getter = getattr(model, 'get_vector_variable_names', None)
    if getter is not None:
        return list(getter())
    return list(DEFAULT_VECTOR_VARIABLES)


def centred_color_kwargs(values):
    """Return tripcolor colour arguments: a zero-centred diverging scale if values has negative entries.

    Otherwise the default sequential colormap, autoscaled, is used (an empty dict of limits).
    """
    vmin, vmax = float(np.min(values)), float(np.max(values))
    if vmin >= 0:
        return {"cmap": "inferno"}
    limit = max(abs(vmin), abs(vmax))
    return {"cmap": DIVERGING_CMAP, "vmin": -limit, "vmax": limit}

def plot_mesh(mesh):
    """Plot the mesh triangulation and save to mesh.png."""
    fig, axes = plt.subplots()
    triplot(mesh, axes=axes)
    axes.legend()
    fig.savefig('mesh.png')

def finish_axes(axes, colorbar, dim, quantity, units):
    """Label a finished plot of a field with its quantity and lengths (runs with known units; see PlotUnits).

    Args:
        axes: the matplotlib axes.
        colorbar: its colorbar, or None (1D plots: the quantity labels the y axis).
        dim: spatial dimension.
        quantity: the field's name.
        units: dimswe.output_units.PlotUnits, or None (no labels).
    """
    if units is None or not units.labelled:
        return
    units.label_axes(axes, dim)
    if colorbar is not None:
        colorbar.set_label(units.quantity_label(quantity))
    else:
        axes.set_ylabel(units.quantity_label(quantity))

def finish_map(axes, colorbar, quantity, units):
    """Label the colorbar of a longitude-latitude map; its axes have their labels already. Arguments as finish_axes."""
    if units is not None and units.labelled:
        colorbar.set_label(units.quantity_label(quantity))

def plot_map(func, name, is_vector=False, center_negative=False, units=None, quantity=None):
    """Save a longitude-latitude map of a field on a sphere to name.png: a scalar, or the magnitude and the directions of a vector."""
    values = lonlat_sampler(func.function_space().mesh()).sample(func)
    fig, axes = plt.subplots(figsize=(9, 4.5), layout='constrained')
    if is_vector:
        image, _ = draw_vector_map(values, axes, cmap="inferno", vmin=0.0)
    else:
        image = draw_map(values, axes, **(centred_color_kwargs(values) if center_negative else {"cmap": "inferno"}))
    finish_map(axes, fig.colorbar(image), quantity or name, units)
    fig.savefig(name + '.png')
    plt.close(fig)

def animate_map(load, noutput, name, varname, is_vector, center_negative=False, units=None, output_freq=1):
    """Animate a field on a sphere as longitude-latitude maps with one colour scale. load(i): the field at output i; the rest as animate_scalar2D."""
    frames = []
    for i in range(noutput):
        func = load(i)
        frames.append(lonlat_sampler(func.function_space().mesh()).sample(func))
    shown = [np.linalg.norm(values, axis=-1) for values in frames] if is_vector else frames
    low, high = min(values.min() for values in shown), max(values.max() for values in shown)
    color_kwargs = {"cmap": "inferno", "vmin": 0.0 if is_vector else low, "vmax": high}
    if center_negative and not is_vector and low < 0:
        color_kwargs = centred_color_kwargs(np.array([low, high]))
    fig, axes = plt.subplots(figsize=(9, 4.5), layout='constrained')
    artists = []
    for i, values in enumerate(frames):
        drawn = draw_vector_map(values, axes, **color_kwargs) if is_vector else (draw_map(values, axes, **color_kwargs),)
        artists.append([*drawn, frame_label(axes, i, units, output_freq)])
    finish_map(axes, fig.colorbar(artists[0][0]), varname, units)
    animation.ArtistAnimation(fig, artists, interval=100, blit=True, repeat=False).save(filename=name + '.webp', writer="pillow")
    plt.close(fig)

def frame_label(axes, i, units, output_freq):
    """The time of output i in the corner of a frame."""
    text = 't=' + str(i) if units is None else units.frame_text(i * output_freq, i)
    return axes.text(0.02, 0.98, text, transform=axes.transAxes,
                     va="top", ha="left", color="w",
                     bbox=dict(facecolor="black", alpha=0.3, edgecolor="none", pad=2))

def plot_scalar2D(func, name, center_negative=False, units=None, quantity=None):
    """Plot a scalar field; with center_negative, fields with negative values use a zero-centred scale."""
    fig, axes = plt.subplots()
    #contours = tricontour(func, axes=axes)
    #contours = tricontourf(func, axes=axes, cmap="inferno")
    color_kwargs = centred_color_kwargs(func.dat.data_ro) if center_negative else {"cmap": "inferno"}
    contours = tripcolor(func, axes=axes, **color_kwargs)
    axes.set_aspect("equal")
    finish_axes(axes, fig.colorbar(contours), 2, quantity or name, units)
    fig.savefig(name + '.png')
    plt.close()

def animate_scalar2D(chkpoint_file, mesh, varname, noutput, name, is_vector, center_negative=False, units=None,
                     output_freq=1):
    """Animate a field over all outputs.

    With center_negative, a scalar field that is negative anywhere in the run is drawn on one
    zero-centred diverging scale, fixed over all frames (used for the positivity diagnostics).
    units (dimswe.output_units.PlotUnits) scales the values and labels the axes and the time, which
    needs output_freq, the number of steps between outputs.
    """
    def load(i):
        """The field at output i, in the shown units."""
        func = chkpoint_file.load_function(mesh, varname, idx=i)
        return func if units is None else units.scale_function(func, varname)

    if is_sphere_mesh(mesh):
        animate_map(load, noutput, name, varname, is_vector, center_negative, units, output_freq)
        return
    fig, axes = plt.subplots()
    axes.set_aspect("equal")
    color_kwargs = {"cmap": "inferno"}
    if center_negative and not is_vector:
        values = np.concatenate([load(i).dat.data_ro for i in range(noutput)])
        color_kwargs = centred_color_kwargs(values)
    artists = []
    for i in range(noutput):
        func = load(i)
        if is_vector:
            artist = quiver(func, axes=axes)
        else:
            artist = tripcolor(func, axes=axes, **color_kwargs)
        artists.append([artist, frame_label(axes, i, units, output_freq)])
    finish_axes(axes, fig.colorbar(artists[0][0]), 2, varname, units)
    ani = animation.ArtistAnimation(fig, artists, interval=50, blit=True, repeat=False) #repeat_delay=1000
    ani.save(filename=name +'.webp', writer="pillow")

def plot_vector2D_quiver(func, name, units=None, quantity=None):
    """Save a quiver (arrow) plot of a 2D vector Firedrake Function to name.png."""
    fig, axes = plt.subplots()
    contours = quiver(func, axes=axes)
    axes.set_aspect("equal")
    finish_axes(axes, fig.colorbar(contours), 2, quantity or name, units)
    fig.savefig(name + '.png')
    plt.close()

def plot_vector2D_mag(func, name):
    """Save a magnitude color plot of a 2D vector Firedrake Function to name-mag.png."""
    fig, axes = plt.subplots()
    contours = tripcolor(func, axes=axes)
    # contours = tricontourf(func, axes=axes, cmap="inferno")
    axes.set_aspect("equal")
    fig.colorbar(contours)
    fig.savefig(name + '-mag.png')
    plt.close()

def plot_scalar1D(func, name, units=None, quantity=None):
    """Save a line plot of a 1D scalar Firedrake Function to name.png."""
    fig, axes = plt.subplots()
    plot(func, axes=axes)
    finish_axes(axes, None, 1, quantity or name, units)
    fig.savefig(name + '.png')
    plt.close()

def plot_variable(data, name, dim, is_vector, center_negative=False, units=None, quantity=None):
    """Dispatch to the appropriate plot function for a field's dimension and type.

    For 1D fields, calls plot_scalar1D. For 2D vector fields, calls plot_vector2D_quiver;
    for 2D scalar fields, calls plot_scalar2D; for fields on spheres, plot_map. center_negative is passed through to
    plot_scalar2D for positivity diagnostics. units (dimswe.output_units.PlotUnits) scales data in
    place and labels the plot, with quantity the field's name in the checkpoint (name is the file's).
    """
    if units is not None:
        units.scale_function(data, quantity)
    if dim == 1:
        plot_scalar1D(data, name, units, quantity)
    elif is_sphere_mesh(data.function_space().mesh()):
        plot_map(data, name, is_vector, center_negative, units, quantity)
    elif dim == 2:
        if is_vector:
            plot_vector2D_quiver(data, name, units, quantity)
        else:
            plot_scalar2D(data, name, center_negative=center_negative, units=units, quantity=quantity)

def statistic_times(data, units, stat_freq):
    """(abscissae, x label) of a statistic: times for a run with known units, else the index without a label."""
    if units is None or not units.labelled:
        return np.arange(len(data)), None
    return units.times(np.arange(len(data)) * stat_freq), 'time (' + units.time_label + ')'

def plot_statistic(data, name, units=None, stat_freq=1):
    """Plot a statistic time series and its change: in percent of the initial value, or absolute if that is 0.

    units (dimswe.output_units.PlotUnits) scales and labels the values and shows them
    over time, which needs stat_freq, the number of steps between statistics.
    """
    times, xlabel = statistic_times(data, units, stat_freq)
    ylabel = None
    if xlabel is not None:
        data = data * units.factor(name, statistic=True)
        ylabel = units.quantity_label(name, statistic=True)

    def label_axes(text):
        """Axis labels, for runs with known units only."""
        if xlabel is not None:
            plt.xlabel(xlabel)
            plt.ylabel(text)

    plt.figure()
    plt.plot(times, data)
    label_axes(ylabel)
    plt.savefig(name + '.png')
    plt.close()

    plt.figure()
    if data[0] != 0:
        plt.plot(times, (data - data[0])/data[0]*100)
        label_axes(name + ': change (%)')
        plt.savefig(name + '-fractional-change.png')
    else:
        # the fractional change is undefined (for example the minimum of a field starting at 0)
        plt.plot(times, data - data[0])
        label_axes('change of ' + str(ylabel))
        plt.savefig(name + '-change.png')
    plt.close()

def plot_positivity_statistics(stats, density, units=None, stat_freq=1):
    """Plot the domain min/max of the cell mean and of the whole-cell minimum of a density over time.

    stats maps the statistic names (for example Qc_cellmin_min) to their time series; missing ones
    (no whole-cell minimum on non-box meshes) are skipped. A zero line marks the positivity bound.
    units and stat_freq: as plot_statistic.
    """
    fig, axes = plt.subplots()
    styles = {('cellmean', 'min'): ('C0', '-'), ('cellmean', 'max'): ('C0', '--'),
              ('cellmin', 'min'): ('C3', '-'), ('cellmin', 'max'): ('C3', '--')}
    for (measure, extremum), (color, linestyle) in styles.items():
        key = f'{density}_{measure}_{extremum}'
        if key in stats:
            times, xlabel = statistic_times(stats[key], units, stat_freq)
            factor = 1.0 if units is None else units.factor(key, statistic=True)
            axes.plot(times, stats[key] * factor, color=color, linestyle=linestyle, label=f'{extremum} of cell {measure[4:]}')
    axes.axhline(0.0, color='k', linewidth=0.8)
    axes.set_xlabel('statistics step')
    if units is not None and units.labelled:
        axes.set_xlabel('time (' + units.time_label + ')')
        axes.set_ylabel(units.quantity_label(density))
    axes.set_title(f'{density}: cell means and whole-cell minima')
    axes.legend()
    fig.savefig(density + '-positivity.png')
    plt.close(fig)
