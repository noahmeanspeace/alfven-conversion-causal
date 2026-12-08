"""Independent fixed-mesh, two-stage Gauss propagation with analytic port modes."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from .model import K_T, X_LEFT, X_RIGHT, normal_roots_squared, slab, slab_many


def lead_mode(x, gap, family, direction):
    """direction=+1/-1 points right/left (power if open, decay if closed)."""
    a, tangent, q = slab(x,gap)
    b = np.r_[0., tangent]
    roots = normal_roots_squared(a,K_T*b[2],q.real)
    square = roots[family]
    kx = direction*np.sqrt(complex(square))
    if square > 0 and family == 1:
        kx *= np.sign(q.real)
    k = np.array([kx,0,K_T])
    if family == 0:
        e = np.cross(k,b)
        h = np.cross(k,e)
    else:
        h = np.cross(k,b)
        electric_displacement = -np.cross(k,h)
        # Apply inverse permittivity to the vector in its own eigenbasis.
        eb = b@electric_displacement
        e = (electric_displacement-b*eb)/a + b*eb/q
    state = np.array([e[1],e[2],h[2],-h[1]])
    flux = np.real(np.vdot(state[:2],state[2:]))/2
    return state/(np.sqrt(abs(flux)) if square > 0 else np.linalg.norm(state))


def _matrices(x,gap):
    a,b,q = slab_many(x,gap)
    b = b.T
    matrix = np.zeros((len(x),4,4),complex)
    matrix[:,0,2] = 1
    matrix[:,1,3] = 1-K_T**2/a
    matrix[:,2:,:2] = (q-a)[:,None,None]*b[:,:,None]*b[:,None,:]
    matrix[:,2,0] += a-K_T**2
    matrix[:,3,1] += a
    return 1j*matrix


@dataclass
class MeshCheck:
    x: np.ndarray
    states: np.ndarray
    reflected: float
    converted: float
    electron: float


def gauss_scatter(gap,cells=360):
    """Solve all node matching equations at once; no long transfer product."""
    if cells < 2:
        raise ValueError("at least two cells are required")
    x = np.linspace(X_LEFT,X_RIGHT,cells+1)
    step = x[1]-x[0]
    offset = np.sqrt(3)/6
    nodes = [x[:-1]+step*(.5-offset), x[:-1]+step*(.5+offset)]
    a1,a2 = [_matrices(s,gap) for s in nodes]
    eye = np.eye(4)
    # Solve for the two stage slopes induced by each column of I.
    top = np.concatenate((eye-step*a1/4,-step*(.25-offset)*a1),axis=2)
    bot = np.concatenate((-step*(.25+offset)*a2,eye-step*a2/4),axis=2)
    stages = np.linalg.solve(np.concatenate((top,bot),axis=1),
                             np.concatenate((a1,a2),axis=1))
    k1,k2 = stages[:,:4,:],stages[:,4:,:]
    transfer = eye+step*(k1+k2)/2
    # Row blocks: left lead; each cell; right lead. Last four unknowns
    # are reflected, left evanescent, converted, right evanescent.
    dim = 4*(cells+2)
    rows,cols,vals = [],[],[]
    def block(row,col,matrix):
        i,j=np.indices(matrix.shape)
        rows.extend((row+i.ravel()).tolist())
        cols.extend((col+j.ravel()).tolist())
        vals.extend(matrix.ravel().tolist())
    inc=lead_mode(X_LEFT,gap,0,1)
    left=np.column_stack([lead_mode(X_LEFT,gap,f,-1) for f in [0,1]])
    right=np.column_stack([lead_mode(X_RIGHT,gap,f,1) for f in [1,0]])
    block(0,0,eye)
    block(0,dim-4,-left)
    for j,t in enumerate(transfer):
        block(4*(j+1),4*j,-t)
        block(4*(j+1),4*(j+1),eye)
    block(dim-4,dim-8,eye)
    block(dim-4,dim-2,-right)
    matrix=coo_matrix((vals,(rows,cols)),shape=(dim,dim)).tocsc()
    rhs=np.zeros(dim,complex)
    rhs[:4]=inc
    solved=spsolve(matrix,rhs)
    states=solved[:-4].reshape(-1,4)
    electron=0.
    for node,c1,c2 in [(nodes[0],.25,.25-offset),(nodes[1],.25+offset,.25)]:
        internal=((eye+step*(c1*k1+c2*k2))@states[:-1,:,None])[:,:,0]
        _,b,q=slab_many(node,gap)
        electron+=step*np.sum(q.imag*abs(np.sum(b.T*internal[:,:2],axis=1))**2)/4
    return MeshCheck(x,states,abs(solved[-4])**2,abs(solved[-2])**2,float(electron))

