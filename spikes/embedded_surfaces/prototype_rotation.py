"""Exactly friction-free solid-body rotation in the viscous channel of thermoviscousmetric on discrete spheres (nu = h = T = 1 unless given).

True H(div) velocities: BDM_p on icosahedral, RTCF_r on equiangular cubed spheres, geometry degree g, with DIMSWE's matched rules (KMV, Gauss-Lobatto).
R_i = H(div) projection of e_i x x: the discrete rotations. For a velocity v, the local rotation rate is c(x) = W^-1 w[v] with
w[v] = x x v/|x|^2 + x (x . curl v)/(2|x|^2) and W_ij = w_i[R_j], so c = e_j for v = R_j. Corrected strain D(v) - sum c_i D(R_i), and jumps likewise with {c}.

numpy and scipy, plus dimswe.simplex_rules (FIAT); no Firedrake. Its results are in plans/embedded-manifolds-plan.md section 6 (project doc).
Run from the repository root:  python spikes/embedded_surfaces/prototype_rotation.py
"""
import sys, types
import numpy as np, scipy.linalg as sl, scipy.sparse as sps, scipy.sparse.linalg as spl
# only dimswe.simplex_rules is needed: skip the package's own imports, which need Firedrake
package=types.ModuleType('dimswe'); package.__path__=['dimswe']; sys.modules['dimswe']=package
def ico(level):
    """Vertices and triangles of the refined icosahedron."""
    p=(1+5**.5)/2
    V=np.array([[-1,p,0],[1,p,0],[-1,-p,0],[1,-p,0],[0,-1,p],[0,1,p],[0,-1,-p],[0,1,-p],[p,0,-1],[p,0,1],[-p,0,-1],[-p,0,1]],float); V/=np.linalg.norm(V,axis=1)[:,None]
    F=[[0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],[1,5,9],[5,11,4],[11,10,2],[10,7,6],[7,1,8],[3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],[4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1]]
    V=list(map(tuple,V))
    for _ in range(level):
        mid={}; G=[]
        def m(a,b):
            k=(min(a,b),max(a,b))
            if k not in mid:
                q=np.add(V[a],V[b]); V.append(tuple(q/np.linalg.norm(q))); mid[k]=len(V)-1
            return mid[k]
        for a,b,c in F:
            x,y,z=m(a,b),m(b,c),m(c,a); G+= [[a,x,z],[b,y,x],[c,z,y],[x,y,z]]
        F=G
    return np.array(V),np.array(F)
def cubed(n):
    a=np.tan(np.linspace(-np.pi/4,np.pi/4,n+1)); ids={}; V=[]; F=[]
    ax=[((1,0,0),(0,1,0),(0,0,1)),((-1,0,0),(0,-1,0),(0,0,1)),((0,1,0),(-1,0,0),(0,0,1)),((0,-1,0),(1,0,0),(0,0,1)),((0,0,1),(0,1,0),(-1,0,0)),((0,0,-1),(0,1,0),(1,0,0))]
    for c,u,w in ax:
        c,u,w=map(np.array,(c,u,w)); g={}
        for i in range(n+1):
            for j in range(n+1):
                x=c+a[i]*u+a[j]*w; x=x/np.linalg.norm(x); k=tuple(np.round(x,9)+0.)
                if k not in ids: ids[k]=len(V); V.append(x)
                g[i,j]=ids[k]
        F+=[[g[i,j],g[i+1,j],g[i,j+1],g[i+1,j+1]] for i in range(n) for j in range(n)]
    return np.array(V),np.array(F)
class Mesh:
    def __init__(s,cell,level,g,p):
        s.cell,s.g,s.p=cell,g,p
        if cell=='tri':
            s.V,s.F=ico(level); s.ref=np.array([[0,0],[1,0],[0,1.]]); s.edges=[(1,2),(0,2),(0,1)]
            s.ge=[(i,j) for i in range(g+1) for j in range(g+1-i)]; e=[(i,j) for i in range(p+1) for j in range(p+1-i)]; s.vb=[(e,0),(e,1)]; s.nm=p+1
            s.de=[(i,j) for i in range(p) for j in range(p-i)]
            from dimswe.simplex_rules import facet_matched_triangle_rule as rule
            q=rule(p+1); s.pts,s.wt,s.ep,s.ew,s.t=q.points,q.weights,q.facet_points[:,0],q.facet_weights,q.facet_fraction
            s.nodes=np.array([[i/g,j/g] for i in range(g+1) for j in range(g+1-i)])
        else:
            s.V,s.F=cubed(2**level); s.ref=np.array([[0,0],[1,0],[0,1],[1,1.]]); s.edges=[(0,1),(2,3),(0,2),(1,3)]
            s.ge=[(i,j) for i in range(g+1) for j in range(g+1)]; s.vb=[([(i,j) for i in range(p+1) for j in range(p)],0),([(i,j) for i in range(p) for j in range(p+1)],1)]; s.nm=p
            s.de=[(i,j) for i in range(p) for j in range(p)]
            P=np.polynomial.legendre.Legendre.basis(p); x=np.concatenate([[-1],np.sort(P.deriv().roots().real),[1]]); w=2/(p*(p+1)*P(x)**2)
            x=(x+1)/2; w=w/2; s.pts=np.array([[a,b] for a in x for b in x]); s.wt=np.array([a*b for a in w for b in w]); s.ep,s.ew,s.t=x,w,w[0]/2
            s.nodes=np.array([[i/g,j/g] for i in range(g+1) for j in range(g+1)])
        s.nc=len(s.F); X=s.shape_p1(s.nodes); X=np.einsum('qv,cvk->cqk',X,s.V[s.F]); X/=np.linalg.norm(X,axis=2)[...,None]
        s.C=np.einsum('iq,cqk->cik',np.linalg.inv(s.mono(s.nodes,s.ge)[0]),X); s.n=sum(len(e) for e,_ in s.vb)
        em={}
        for c,f in enumerate(s.F):
            for i,j in s.edges:
                if f[i]>f[j]: i,j=j,i
                em.setdefault((f[i],f[j]),[]).append((c,i,j))
        s.S=[np.array([v[k] for v in em.values()]) for k in (0,1)]; s.ne=len(em)
    def shape_p1(s,x):
        a,b=x[:,0],x[:,1]; return np.stack([1-a-b,a,b],1) if s.cell=='tri' else np.stack([(1-a)*(1-b),a*(1-b),(1-a)*b,a*b],1)
    @staticmethod
    def mono(x,e):
        a,b=x[...,0],x[...,1]; P=lambda z,i,k: 0*z if i<k else (np.prod(range(i-k+1,i+1)) if k else 1)*z**(i-k)
        d=lambda k,l:np.stack([P(a,i,k)*P(b,j,l) for i,j in e],-1)
        return d(0,0),np.stack([d(1,0),d(0,1)],-1),np.stack([np.stack([d(2,0),d(1,1)],-1),np.stack([d(1,1),d(0,2)],-1)],-1)
    def at(s,cells,xi):
        """Geometry and Piola basis (values B: c,q,k,dof; surface gradients dB: c,q,k,l,dof) at xi (c,q,2)."""
        f,df,hf=s.mono(xi,s.ge); C=s.C[cells]; x=np.einsum('cqi,cik->cqk',f,C); J=np.einsum('cqia,cik->cqka',df,C); H=np.einsum('cqiab,cik->cqkab',hf,C)
        G=np.einsum('cqka,cqkb->cqab',J,J); det=np.sqrt(np.linalg.det(G)); K=np.einsum('cqab,cqkb->cqak',np.linalg.inv(G),J)
        dl=np.einsum('cqak,cqkab->cqb',K,H)        # d log det
        k=np.cross(J[...,0],J[...,1]); k/=np.linalg.norm(k,axis=-1)[...,None]
        B=np.zeros(x.shape[:2]+(3,s.n)); D=np.zeros(x.shape[:2]+(3,2,s.n)); o=0
        for e,a in s.vb:
            v,dv,_=s.mono(xi,e); m=len(e); Ja=J[...,a]
            B[...,o:o+m]=np.einsum('cqk,cqi->cqki',Ja,v)
            D[...,o:o+m]=np.einsum('cqkb,cqi->cqkbi',H[...,a,:],v)+np.einsum('cqk,cqib->cqkbi',Ja,dv)-np.einsum('cqk,cqb,cqi->cqkbi',Ja,dl,v); o+=m
        return x,J,det,k,B/det[...,None,None],np.einsum('cqkbi,cqbl->cqkli',D,K)/det[...,None,None,None],K
    def edge(s,side):
        A=s.S[side]; r0,r1=s.ref[A[:,1]],s.ref[A[:,2]]; return A[:,0],r0[:,None]+(r1-r0)[:,None]*s.ep[None,:,None],r1-r0,s.ref.mean(0)-(r0+r1)/2
    def constraints(s):
        """Continuity of the normal flux moments."""
        ep,ew=np.polynomial.legendre.leggauss(s.p+3); ep=(ep+1)/2; ew=ew/2; rows=[];cols=[];vals=[]
        for side in (0,1):
            A=s.S[side]; r0,r1=s.ref[A[:,1]],s.ref[A[:,2]]; xi=r0[:,None]+(r1-r0)[:,None]*ep[None,:,None]; tt=r1-r0; nh=np.stack([tt[:,1],-tt[:,0]],-1)
            o=s.ref.mean(0)-(r0+r1)/2; nh*=-np.sign(np.sum(nh*o,-1))[:,None]; b=np.zeros((s.ne,len(ep),s.n)); off=0
            for e,a in s.vb: b[...,off:off+len(e)]=s.mono(xi,e)[0]*nh[:,None,a,None]; off+=len(e)
            L=np.stack([np.polynomial.legendre.Legendre.basis(m)(2*ep-1)*ew for m in range(s.nm)])
            M=np.einsum('mq,eqi->emi',L,b)
            I=(np.arange(s.ne)[:,None,None]*s.nm+np.arange(s.nm)[None,:,None])*np.ones((1,1,s.n)); Cc=(A[:,0][:,None,None]*s.n+np.arange(s.n)[None,None])*np.ones((1,s.nm,1))
            rows.append(I.ravel());cols.append(Cc.ravel());vals.append(M.ravel())
        return sps.csr_matrix((np.concatenate(vals),(np.concatenate(rows).astype(int),np.concatenate(cols).astype(int))),shape=(s.ne*s.nm,s.nc*s.n))
    def setup(s):
        n=6; a,w=np.polynomial.legendre.leggauss(n); a=(a+1)/2; w=w/2
        if s.cell=='tri': P=np.array([[x,(1-x)*y] for x in a for y in a]); W=np.array([wx*wy*(1-x) for x,wx in zip(a,w) for wy in w])
        else: P=np.array([[x,y] for x in a for y in a]); W=np.array([wx*wy for wx in w for wy in w])
        s.qP=np.broadcast_to(P,(s.nc,)+P.shape); s.gq=s.at(np.arange(s.nc),s.qP); s.qW=W*s.gq[2]
        s.M=np.einsum('cqki,cqkj,cq->cij',s.gq[4],s.gq[4],s.qW); Cn=s.constraints()
        # full-rank KKT (one redundant flux condition may exist: regularize)
        s.KKT=spl.splu(sps.bmat([[sps.block_diag(list(s.M)),Cn.T],[Cn,-1e-13*sps.eye(Cn.shape[0])]]).tocsc()); s.nC=Cn.shape[0]; s.Cn=Cn
        s.R=np.stack([s.project(lambda x,i=i:np.cross(np.eye(3)[i],x)) for i in range(3)],-1); return s
    def project(s,field):
        f=field(s.gq[0]) if callable(field) else field; b=np.einsum('cqki,cqk,cq->ci',s.gq[4],f,s.qW).ravel(); return s.KKT.solve(np.concatenate([b,np.zeros(s.nC)]))[:len(b)].reshape(s.nc,s.n)
sym=lambda A:.5*(A+np.swapaxes(A,2,3))
EPS=np.zeros((3,3,3)); EPS[0,1,2]=EPS[1,2,0]=EPS[2,0,1]=1; EPS[0,2,1]=EPS[2,1,0]=EPS[1,0,2]=-1
def ops(s,cells,xi,vals=None):
    """Strain D (c,q,3,3,*), value v, rate c (c,q,3,*) as arrays over trailing 'fields'. vals: list of functions (B,dB,xi)->(v,Gv)."""
    x,J,det,k,B,dB,K=s.at(cells,xi); P=np.eye(3)-np.einsum('cqi,cqj->cqij',k,k)
    def one(v,G): return np.einsum('cqia,cqabF,cqbj->cqijF',P,sym(G),P),v,(np.einsum('iab,cqa,cqbF->cqiF',EPS,x,v)+.5*np.einsum('cqi,cqa,abl,cqlbF->cqiF',x,x,EPS,G))/np.sum(x*x,-1)[...,None,None]
    Rv=np.einsum('cqki,ciF->cqkF',B,s.R[cells]); RG=np.einsum('cqkli,ciF->cqklF',dB,s.R[cells]); DR,_,W=one(Rv,RG); Wi=np.linalg.inv(W)
    v,G=vals(B,dB,K,xi,cells); D,v,w=one(v,G); return D,v,np.einsum('cqij,cqjF->cqiF',Wi,w),DR,Rv,J,det,k,W
def form(s,vals,corrected=True,moved=True,wt=None,C=1.0):
    """Matrix over the fields of a(v_F, v_G) = 2 int D:D with the interior-penalty facet terms."""
    wt=wt or (lambda cells,xi:1.0); pts=np.broadcast_to(s.pts,(s.nc,)+s.pts.shape); D,v,c,DR,Rv,J,det,k,W=ops(s,np.arange(s.nc),pts,vals); s.cond=np.linalg.cond(W).max(); s.dev=np.abs(W-np.eye(3)).max()
    if corrected: D=D-np.einsum('cqijr,cqrF->cqijF',DR,c)
    A=2*np.einsum('cqijF,cqijG,cq->FG',D,D,det*s.wt*wt(np.arange(s.nc),pts)); d=[]
    for side in (0,1):
        cells,xi,tr,o=s.edge(side); D,v,c,DR,Rv,J,det,k,_=ops(s,cells,xi,vals); t=np.einsum('cqka,ca->cqk',J,tr); L=np.linalg.norm(t,axis=-1); n=np.cross(t/L[...,None],k); n*=-np.sign(np.sum(n*np.einsum('cqka,ca->cqk',J,o),-1))[...,None]
        if corrected: D=D-np.einsum('cqijr,cqrF->cqijF',DR,c)
        d.append((D,v,c,Rv,n,det,L,wt(cells,xi)))
    cm=.5*(d[0][2]+d[1][2])
    for a in (0,1):
        D,v,c,Rv,n,det,L,ww=d[a]; _,vo,_,Ro,no,_,_,_=d[1-a]
        def jump(p,q): return p-(q-np.einsum('cqk,cqkF,cql->cqlF',no,q,n+no) if moved else q)
        y=jump(v,vo)
        if corrected: y=y-np.einsum('cqkr,cqrF->cqkF',jump(Rv,Ro),cm)
        Y=np.einsum('cqiF,cqj->cqijF',y,n); Y=sym(Y); hh=s.t*det/L; w=L*s.ew*ww
        X=np.einsum('cqijF,cqijG,cq->FG',Y,D,w); A+=2*(-.5*(X+X.T)+C*np.einsum('cqijF,cqijG,cq->FG',Y,Y,w/(4*hh)))
    return A
def fields(*cs):
    c=np.stack(cs,-1); return lambda B,dB,K,xi,cells:(np.einsum('cqki,ciF->cqkF',B,c[cells]),np.einsum('cqkli,ciF->cqklF',dB,c[cells]))
def smooth(s):
    x,y,z=s[...,0],s[...,1],s[...,2]; gp=np.stack([y*z,x*z,x*y],-1); gc=np.stack([2*x,-2*y,0*x],-1); T=lambda g:g-np.sum(g*s,-1)[...,None]*s   # psi=xyz (l=3), chi=x^2-y^2 (l=2)
    return np.cross(s,T(gp))+0.5*T(gc)
def exact(field):
    # int 2|D|^2 = <v,-2 div D>: 2D|^2 -> l(l+1)[l(l+1)-2] |psi|^2 for rotational; [2 l(l+1) - 2] l(l+1) |chi|^2 for divergent part
    from numpy import pi
    Ipsi=4*pi/105; Ichi=4*pi*4/15*.25     # int (xyz)^2 ; int (x^2-y^2)^2 = 16 pi/15
    return 12*(12-2)*Ipsi+(2*6-2)*6*Ichi
if __name__=='__main__':
    Om=np.array([.3,-.5,.8]); rng=np.random.default_rng(0)
    for cell,g,p in (('tri',1,1),('tri',2,1),('tri',2,2),('quad',1,2),('quad',2,2)):
        print(f'== {cell} geometry {g} velocity {"BDM" if cell=="tri" else "RTCF"}{p}')
        for lev in ((1,2,3) if cell=='tri' else (1,2,3,4)):
            s=Mesh(cell,lev,g,p).setup(); u=s.project(lambda x:np.cross(Om,x)); v=s.project(smooth)
            a=form(s,fields(u,v),False); b=form(s,fields(u,v),True); bn=form(s,fields(u,v),True,False)
            # variable depth: DG depth (jumps), F = P(h v); velocity F/h against v itself
            ch=np.linalg.pinv(s.mono(s.qP[0],s.de)[0])@np.moveaxis(1+.3*s.gq[0][...,2]*s.gq[0][...,0]+.3*s.gq[0][...,1],0,1); ch=ch.T
            hq=np.einsum('cqi,ci->cq',s.mono(s.qP,s.de)[0],ch); F=s.project(np.einsum('cqki,ci->cqk',s.gq[4],u)*hq[...,None])
            def ratio(B,dB,K,xi,cells):
                m,dm,_=s.mono(xi,s.de); h=np.einsum('cqi,ci->cq',m,ch[cells]); gh=np.einsum('cqia,ci,cqak->cqk',dm,ch[cells],K); f=np.einsum('cqki,ci->cqk',B,F[cells]); G=np.einsum('cqkli,ci->cqkl',dB,F[cells])
                return (f/h[...,None])[...,None],(G/h[...,None,None]-np.einsum('cqk,cql->cqkl',f,gh)/(h*h)[...,None,None])[...,None]
            r=form(s,ratio,True)[0,0]
            print(f'{lev} cells {s.nc:5d} | rotation: plain {a[0,0]:.2e} corrected {b[0,0]:.1e}, cross with smooth {b[0,1]:.1e} | smooth error: plain {a[1,1]-exact(0):+.3e} corrected {b[1,1]-exact(0):+.3e} (no move {bn[1,1]-exact(0):+.3e}) | F/h, variable h: {r:.2e} | |W-1| {s.dev:.1e}')
    print('== positivity: broken velocities, weights varying by 20, smallest/largest eigenvalue; control: penalty 0.05')
    for cell,g,p in (('tri',1,1),('tri',2,2),('quad',2,2)):
        s=Mesh(cell,0 if cell=='tri' else 1,g,p).setup(); N=s.nc*s.n
        al=lambda B,dB,K,xi,cells:(np.concatenate([np.where((cells==c)[:,None,None,None],B,0) for c in range(s.nc)],-1),np.concatenate([np.where((cells==c)[:,None,None,None,None],dB,0) for c in range(s.nc)],-1))
        q=rng.uniform(1,20,(s.nc,3)); wt=lambda cells,xi:np.abs(q[cells,0,None]*(1-xi[...,0])+q[cells,1,None]*xi[...,0]*.5+q[cells,2,None]*xi[...,1]*.5)+.5
        for C in (1.,.05):
            A=form(s,al,True,True,wt,C); e=np.linalg.eigvalsh(A); Rm=s.R.reshape(N,3); print(cell,g,p,'C',C,'min/max %.1e'%(e[0]/e[-1]),' |A R| %.1e'%(np.abs(A@Rm).max()/np.abs(A).max()),' null dim in H(div):',end=' ')
            Z=sl.null_space(s.Cn.toarray()); ez=np.linalg.eigvalsh(Z.T@A@Z); print(int(np.sum(np.abs(ez)<1e-11*ez[-1])))
        A0=form(s,al,False,True,wt,1.); A1=form(s,al,True,True,wt,1.); M=sps.block_diag(list(s.M)).toarray(); print('   largest eigenvalue corrected/plain in H(div): %.3f'%(sl.eigh(Z.T@A1@Z,Z.T@M@Z,eigvals_only=True)[-1]/sl.eigh(Z.T@A0@Z,Z.T@M@Z,eigvals_only=True)[-1]))
