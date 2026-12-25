"""Batched steady axisymmetric supersonic free-jet Euler marcher (units: nozzle D=1, p_amb=1)."""
import torch, math
def exit_profile(th, N, dev):
    # th: [M(at r=.707R), pr(mean static p ratio), gamma, lip angle deg, s (centre-to-edge Mach nonuniformity)]
    M,pr,g,a,s=[th[:,i:i+1] for i in range(5)]
    eta=((torch.arange(N,device=dev)+.5)/N)[None]
    Mr=M*(1+s*(0.5-eta**2))
    f=(1+(g-1)/2*Mr**2)
    p=f**(-g/(g-1)); w=2*eta/N
    p=p*pr/(p*w).sum(1,keepdim=True)
    T=1/f                       # T0=1, R=1
    rho=p/T; V=Mr*torch.sqrt(g*T); ang=torch.deg2rad(a)*eta
    return rho,V*torch.cos(ang),V*torch.sin(ang),p
def thrust_coef(th,N=200):
    r,u,v,p=exit_profile(th,N,th.device); eta=((torch.arange(N,device=th.device)+.5)/N)[None]
    return ((r*u*u+p)*2*eta/N).sum(1)-1          # F/(p_amb*A_exit)
def mm(a,b): return torch.where(a*b>0,torch.where(a.abs()<b.abs(),a,b),torch.zeros_like(a))
@torch.no_grad()
def march(th,N=80,L=12.0,dxo=0.02,sub=8):
    dev=th.device; g=th[:,2:3]; k=g/(g-1); H=k*1.0
    rho,u,v,p=exit_profile(th,N,dev)
    ef=torch.arange(N+1,device=dev)/N; vol=((ef[1:]**2-ef[:-1]**2)/2)[None]; de=1/N
    R=torch.full((len(th),1),.5,device=dev)
    def cons(rho,u,v,p,R): return torch.stack([rho*u,rho*u*u+p,rho*u*v])*vol*R**2
    def prim(U,R):
        q=U/(vol*R**2); m=q[0].clamp_min(1e-6); v=q[2]/m; b=k*q[1]/m
        # supersonic root; floor the discriminant so u stays >= sonic (tiny Mach disks are smeared)
        disc=(b*b-4*(k-.5)*(H-v*v/2)).clamp_min(1e-4)
        u=(b+disc.sqrt())/(2*(k-.5)); rho=m/u
        p=((H-(u*u+v*v)/2)/k).clamp_min(1e-4)*rho
        return rho,u,v,p
    def lam(rho,u,v,p):
        a2=g*p/rho; q=(u*u+v*v-a2).clamp_min(1e-4).sqrt()*a2.sqrt(); d=(u*u-a2).clamp_min(.05*a2)
        return ((u*v-q)/d).clamp(-2,2),((u*v+q)/d).clamp(-2,2)
    def rhs(U,R):
        W=torch.stack(prim(U,R)); rho,u,v,p=W
        a2=g*p[:,-1:]/rho[:,-1:]; V2=u[:,-1:]**2+v[:,-1:]**2; M2=(V2/a2).clamp_min(1.05)
        tb=torch.atan2(v[:,-1:],u[:,-1:])+(M2-1).sqrt()/(rho[:,-1:]*V2)*(p[:,-1:]-1)
        dR=torch.tan(tb.clamp(-.6,.6))
        d=W[:,:,1:]-W[:,:,:-1]; s=torch.zeros_like(W); s[:,:,1:-1]=mm(d[:,:,1:],d[:,:,:-1])
        Lq=(W+.5*s)[:,:,:-1]; Rq=(W-.5*s)[:,:,1:]; rp=dR*ef[None,1:-1]
        l1,l2=lam(*Lq); r1,r2=lam(*Rq); sl=torch.minimum(l1,r1)-rp; sr=torch.maximum(l2,r2)-rp
        def FG(q):
            r,u,v,p=q; m=r*u; F=torch.stack([m,m*u+p,m*v]); G=torch.stack([r*v,m*v,r*v*v+p]); return F,G-rp*F
        FL,GL=FG(Lq); FR,GR=FG(Rq)
        sl=sl.clamp_max(0); sr=sr.clamp_min(0)
        G=(sr*GL-sl*GR+sl*sr*(FR-FL))/(sr-sl+1e-9)
        z=torch.zeros_like(dR); gb=torch.stack([z,-dR,torch.ones_like(dR)])
        G=torch.cat([torch.zeros_like(gb),G,gb],2)*(ef[None]*R)
        dU=-(G[:,:,1:]-G[:,:,:-1]); dU[2]+=p*de*R
        return dU,dR
    U=cons(rho,u,v,p,R); h=dxo/sub; P=[];Rs=[];T=[]
    for i in range(int(round(L/dxo))):
        for _ in range(sub):
            k1,d1=rhs(U,R); k2,d2=rhs(U+h*k1,(R+h*d1).clamp_min(.1)); U=U+h/2*(k1+k2); R=(R+h/2*(d1+d2)).clamp_min(.1)
        r_,u_,v_,p_=prim(U,R); P.append(p_[:,:3].mean(1)); T.append((p_/r_)[:,:3].mean(1)); Rs.append(R[:,0])
    return torch.stack(P,1),torch.stack(T,1),torch.stack(Rs,1)
def shocks(P,dxo=0.02,n=4,mind=60):
    """first n axis shock crossings: steepest log-pressure rises, sub-cell refined"""
    lp=torch.log(P); k=5; d=lp[:,2*k:]-lp[:,:-2*k]
    d=torch.nn.functional.avg_pool1d(d[:,None],5,1,2)[:,0]
    mx=torch.nn.functional.max_pool1d(d[:,None],2*mind//2+1,1,mind//2)[:,0]
    pk=(d==mx)&(d>.25*d.amax(1,keepdim=True).clamp_max(1.0))&(d>.05)
    x=(torch.arange(d.shape[1],device=P.device)+k+1)*dxo
    pos=torch.where(pk,x[None],torch.full_like(d,1e3)).sort(1).values[:,:n]
    return pos
