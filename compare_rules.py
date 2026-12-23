"""Temporary comparison of the two triangle rules: errors of a diffusion problem with a strongly varying weight."""
import numpy as np, sys
sys.path.insert(0,'.')
from firedrake import *
from finat.point_set import PointSet
from finat.quadrature import QuadratureRule
from dimswe.dissipative_forms import *
from dimswe.dissipative_forms import BracketMeasures
from dimswe.simplex_rules import facet_matched_triangle_rule, lumped_triangle_rule
from tests.dissipative_helpers import distorted_mesh
for degree in range(1,6):
    try:
        r=lumped_triangle_rule(degree); x,y=r.points.T
        from math import factorial as f
        ex=max(d for d in range(12) if all(abs(r.weights@(x**i*y**(j-i))-f(i)*f(j-i)/f(j+2))<1e-12 for j in range(d+1) for i in range(j+1)))
        ed=max(d for d in range(12) if all(abs(r.facet_weights@r.facet_points[:,0]**j-1/(j+1))<1e-12 for j in range(d+1)))
        print('KMV',degree,len(r.points),'exact',ex,'edge',ed,'fraction',r.facet_fraction)
    except Exception as e: print('KMV',degree,repr(e)[:200])
for order in (2,3,4):
  for name,make in (('kmv',lumped_triangle_rule),('lp',facet_matched_triangle_rule)):
    e=[]
    for n in (6,12,24):
        mesh=distorted_mesh(n,triangles=True); r=make(order)
        m=BracketMeasures(dx(scheme=QuadratureRule(PointSet(r.points),r.weights)),dS(scheme=QuadratureRule(PointSet(r.facet_points),r.facet_weights)),r.facet_fraction,2,mesh)
        V=FunctionSpace(mesh,'DG',order-1);x,y=SpatialCoordinate(mesh);u,v=TrialFunction(V),TestFunction(V)
        exact=sin(2*pi*x)*cos(2*pi*y);w=0.1*exp(1.5*sin(2*pi*(x+y)));src=exact-div(w*grad(exact))
        fo=ThermoviscousForces(FunctionalDerivatives(thermal=Function(V).assign(1.0)),FacetNormal(mesh))
        b=dissipative_form(fo.transport_channels({'v':w}),FunctionalDerivatives(species={'v':v}),FunctionalDerivatives(species={'v':u}),m)
        s=Function(V);solve(inner(u,v)*dx(degree=3*order)+b==inner(src,v)*dx(degree=3*order+6),s,solver_parameters={'ksp_type':'preonly','pc_type':'lu'})
        e.append(errornorm(exact,s))
    e=np.array(e);print('order',order,name,e,np.log2(e[:-1]/e[1:]),flush=True)
