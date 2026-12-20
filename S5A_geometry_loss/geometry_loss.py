"""Loss and placement geometry shared by the S5-A grid and diagnostics."""

import numpy as np


C=299_792_458.
GROUPS=('G1','G2','G3','G4','G5','G6','G7','G5_exact','G6_exact')


def unit(a):
    a=np.asarray(a,dtype=np.float64)
    return a/np.linalg.norm(a,axis=-1,keepdims=True)


class Geometry:
    def __init__(self,spec,frequency,eps):
        self.ap_names=tuple(a['ap'] for a in spec['aps'])
        self.center=np.array([a['center_m'] for a in spec['aps']])
        self.axes=np.stack([unit([a[q] for a in spec['aps']]) for q in ('right','up')],axis=1)
        self.front=unit(np.cross(self.axes[:,0],self.axes[:,1]))
        elem=np.array([a['element_xyz_m'] for a in spec['aps']])
        self.pairs=((elem[:,:,:-1].reshape(4,6,3),elem[:,:,1:].reshape(4,6,3)),(elem[:,1],elem[:,0]))
        self.spacing=np.stack([np.linalg.norm(b[:,0]-a[:,0],axis=-1) for a,b in self.pairs],axis=1)
        self.wave=2*np.pi*np.asarray(frequency)/C
        self.carrier_wave=2*np.pi*float(spec['carrier_hz'])/C
        self.delta=self.wave-self.carrier_wave
        np.testing.assert_allclose(self.delta,-self.delta[::-1],atol=1e-12)
        self.eps=eps

    def vec(self,xyz):
        delta=xyz[...,None,:]-self.center
        return delta/(np.linalg.norm(delta,axis=-1,keepdims=True)+self.eps)

    def cosine(self,xyz):
        return np.einsum('...ad,axd->...ax',self.vec(xyz),self.axes)

    def phase(self,xyz,kind):
        if kind=='far':
            dl=self.cosine(xyz)*self.spacing
            # Equal symmetric f bins give a positive real envelope over these baselines.
            assert np.max(np.abs(dl))*np.max(np.abs(self.delta))<np.pi/2
            return np.angle(np.exp(1j*self.carrier_wave*dl))
        values=[]
        for left,right in self.pairs:
            dl=np.linalg.norm(xyz[...,None,None,:]-left,axis=-1)-np.linalg.norm(xyz[...,None,None,:]-right,axis=-1)
            assert np.max(np.abs(dl))*np.max(np.abs(self.delta))<np.pi/2
            # First circular-mean across 128 frequencies per pair, then across pairs.
            values.append(np.angle(np.exp(1j*self.carrier_wave*dl).mean(axis=-1)))
        return np.stack(values,axis=-1)

    def check_frequency_equivalence(self,xyz):
        for axis,(left,right) in enumerate(self.pairs):
            dl=np.linalg.norm(xyz[:,None,None]-left,axis=-1)-np.linalg.norm(xyz[:,None,None]-right,axis=-1)
            applied=np.angle(np.exp(1j*dl[...,None]*self.wave).mean(axis=-1))
            manual=np.angle(np.exp(1j*applied).mean(axis=-1))
            np.testing.assert_allclose(np.angle(np.exp(1j*(manual-self.phase(xyz,'exact')[:,:,axis]))),0,atol=1e-12)
        dl=self.cosine(xyz)*self.spacing
        manual=np.angle(np.exp(1j*dl[...,None]*self.wave).mean(axis=-1))
        np.testing.assert_allclose(np.angle(np.exp(1j*(manual-self.phase(xyz,'far')))),0,atol=1e-12)

    def jacobian(self,xyz):
        r=xyz[:,None,:]-self.center
        length=np.linalg.norm(r,axis=-1)
        q=self.cosine(xyz)
        unit_xy=r[...,:2]/np.maximum(length[...,None],self.eps)
        return (self.axes[None,:,:,:2]-q[...,None]*unit_xy[:,:,None,:])/(length[...,None,None]+self.eps)


def xyz_at(xy,height):
    return np.column_stack((xy,np.full(len(xy),height)))


def batch_loss_torch(xy, center, axes, observations, weights, *, height, beta=1., eps=1e-8, wavenumber_spacing=None):
    """Two separately normalized terms. An empty observation/axis contributes zero."""
    import torch

    xyz=torch.cat((xy,torch.full_like(xy[:,0:1],height)),dim=1)
    delta=xyz[:,None]-center
    u=delta/(torch.linalg.vector_norm(delta,dim=-1,keepdim=True)+eps)
    pred=torch.einsum('bad,axd->bax',u,axes)
    # Substitute detached finite placeholders before evaluating residuals on masked entries.
    targets=torch.where(weights>0,observations,pred.detach() if wavenumber_spacing is None else (pred*wavenumber_spacing).detach())
    residual=pred-targets if wavenumber_spacing is None else pred*wavenumber_spacing-targets
    penalty=residual.square() if wavenumber_spacing is None else 1-torch.cos(residual)
    terms=(weights*penalty).sum(dim=(0,1))/(weights.sum(dim=(0,1))+eps)
    return terms[0]+beta*terms[1]
