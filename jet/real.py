import sys,torch,numpy as np
W,seed,which=sys.argv[1],sys.argv[2],sys.argv[3]; sys.argv=['x',W,seed]
exec(open(W+'/est.py').read().split('def sc(p,i)')[0])          # same data, split, nets, training recipe
Z=np.load(W+'/real.npz'); names=['strip']+[f'w{t}' for t in(122,124,126,128,130,132,134,162,164,166)]
def fill(v,first=None):
    v=v[:110].copy(); x=np.arange(1,111)*.1
    if first is not None: v[x<.6]=np.nan; m=~np.isnan(v); return np.interp(x,np.r_[0,x[m]],np.r_[first,v[m]])
    v[x<.4]=np.nan; m=~np.isnan(v); return np.interp(x,x[m],v[m])
sh=torch.tensor([1.80,4.97,8.19],device=dev)
def obs_h(i):  # hardened: edge-definition offset, stronger/variable mixing growth, camera saturation, glow lag behind shock
    b=len(i); u=lambda a,c:a+(c-a)*torch.rand(b,1,device=dev); o=obs_i(i); R=o[:,3:113]/4; B=o[:,113:]; x=xg[None,:110]
    R=R+u(-.04,.06)+u(-.01,.03)*x; m,s_=B.mean(1,keepdim=True),B.std(1,keepdim=True)
    z=(B-m)/s_; c=u(.3,2.5); z=torch.tanh(z*c)/c+u(-.15,.15)*(x-5.5)
    k=int(torch.randint(0,6,(1,))); z=torch.cat([z[:,:1].expand(-1,k),z[:,:110-k]],1)
    z=(z-z.mean(1,keepdim=True))/z.std(1,keepdim=True); return torch.cat([o[:,:3],R*4,z],1)
sel={'orig':(obs_i,slice(None)),'hard':(obs_h,slice(None)),'hard outline x<6':(obs_h,list(range(3))+list(range(8,63))),'hard glow only':(obs_h,list(range(3))+list(range(118,223)))}
run=['orig'] if which=='orig' else ['hard','hard outline x<6','hard glow only']
A=np.pi*.395**2/4; lbf=lambda C:C*101.3e3*A/4.448
for nm in run:
    f0,ix=sel[nm]; ob=lambda i:f0(i)[:,ix]; net_=train(trA,ob,1,3500); xt=ob(teV); e=torch.exp(net_(xt)-torch.log(d['C'][teV]))-1
    print(f'== {nm}: simulated-test error {100*e.abs().quantile(.68):.1f}%')
    ref=ob(trA[:12000]); mu,sd=ref.mean(0),ref.std(0)+1e-3; q=(ref-mu)/sd; U,S,V=torch.pca_lowrank(q,30,center=False)
    def ood(x): z=(x-mu)/sd; c=z@V; return (((c/(q@V).std(0))**2).mean(1)).sqrt(),((z-c@V.T)**2).mean(1).sqrt()
    base=[v.quantile(.99).item() for v in ood(xt)]
    for ed in ('t30','t50','grad'):
        X=[]
        for n in names:
            g=fill(Z[n+'_glow']); g=(g-g.mean())/g.std(); R=fill(Z[f'{n}_{ed}'],.5)
            if nm=='orig': g=g*ref[:,113:].std(1).median().item()+ref[:,113:].mean().item()
            X.append(torch.cat([sh,torch.tensor(np.r_[R*4,g],device=dev,dtype=torch.float32)]))
        X=torch.stack(X)[:,ix]; C=net_(X).exp().cpu().numpy(); a,b=ood(X)
        print(f'  edge {ed:4s}: strip C={C[0]:.2f} ({lbf(C[0]):.0f} lbf) | 10 raw frames C={C[1:].mean():.2f} sd {C[1:].std():.2f} ({lbf(C[1:].mean()):.0f} lbf) | oddness strip {a[0]/base[0]:.1f}/{b[0]/base[1]:.1f} frames {a[1:].median()/base[0]:.1f}/{b[1:].median()/base[1]:.1f} (1=99th pct of sims)')
