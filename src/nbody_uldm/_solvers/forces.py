"""Material-surface and vacuum-stress forces in the incident-amplitude normalization."""
import numpy as np

from .fields import field_gradient, field_values
from .quadrature import angular_rule


def surface_force(solution,material,body,order=32,azimuth=None):
    s=material.spheres[body];normal,w=angular_rule(order,azimuth)
    u=field_values(solution,np.array(s.center)+s.radius*normal)
    return -.5*solution.coupling_d*s.potential*s.radius**2*np.einsum('n,na,nv->av',w,normal,abs(u)**2)


def stress_force(solution,center,radius,order=32,azimuth=None):
    normal,w=angular_rule(order,azimuth);u,grad=field_gradient(solution,np.array(center)+radius*normal)
    normal_derivative=np.einsum('na,nav->nv',normal,grad)
    scalar=np.sum(abs(grad)**2,axis=1)-solution.k**2*abs(u)**2
    traction=np.real(grad.conj()*normal_derivative[:,None,:])-.5*normal[:,:,None]*scalar[:,None,:]
    return -radius**2*np.einsum('n,nav->av',w,traction)
