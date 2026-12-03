"""Public plotting API for DIMSWE: re-exports all plotting drivers and low-level utilities.

Re-exports ``plot_adv_dens``, ``plot_advection``, ``plot_maxwell``, ``plot_elliptic`` and all functions from
the ``plotting`` module (``plot_mesh``, ``plot_variable``, ``animate_scalar2D``,
``plot_statistic``, etc.).
"""
from .plot_adv_dens import *
from .plot_advection import *
from .plot_maxwell import *
from .plot_elliptic import *
from .plotting import *
