import sys,torch,numpy as np
W,seed,which=sys.argv[1],sys.argv[2],sys.argv[3]; sys.argv=['x',W,seed]
exec(open(W+'/est.py').read().split('def sc(p,i)')[0])
exec('def obs_h(i):'+open(W+'/real.py').read().split('def obs_h(i):')[1].split('\nsel=')[0])
Z=np.load(W+'/tele.npz'); F=Z['F']; n=len(F); x=np.arange(1,111)*.1; K=91.5e3*np.pi*.400**2/4/4448
sh=torch.tensor(Z['shock'],device=dev,dtype=torch.float32)
def rep(nm,C):
    P=C*K; r=P/F; b=np.polyfit(np.log(F),np.log(P),1)[0]; early,late=slice(0,4),slice(-8,None)
    print(f'{nm:34s} C {C[early].mean():5.2f}->{C[late].mean():5.2f} | thrust @400mm {P[early].mean():.1f}->{P[late].mean():.1f}k | climb {100*(P[late].mean()/P[early].mean()-1):+5.1f}% | after 1-point calibration: err {100*np.abs(r/r[-1-7:].mean()-1).mean():.1f}% | corr {np.corrcoef(P,F)[0,1]:.2f} | uncal err {100*(r.mean()-1):+.1f}%',flush=True)
if which=='orig' and seed=='0':
    print(f'TRUTH: {F[:4].mean():.2f} -> {F[-8:].mean():.2f} klbf, climb {100*(F[-8:].mean()/F[:4].mean()-1):+.1f}%')
    rep('no model (assume constant)',np.full(n,9.5)); rep('textbook',textbook(sh).exp().cpu().numpy()); rep('sim matching (post method)',match(sh,trA)[0].exp().cpu().numpy())
    sp=float(Z['sinp'])
    for f in(.97,1.03): rep(f'  sim matching, view scale x{f}',match(sh*f,trA)[0].exp().cpu().numpy())
def fill(v,first=None):
    v=v.copy()
    if first is not None: v[x<.6]=np.nan; m=~np.isnan(v); return np.interp(x,np.r_[0,x[m]],np.r_[first,v[m]])
    v[x<.4]=v[3]; return v
sel={'orig':[('NN shocks only',obs_s,slice(0,3)),('full-plume net (original)',obs_i,slice(None))],'hard':[('full-plume net (hardened)',obs_h,slice(None)),('hardened, no glow (outline x<6)',obs_h,list(range(3))+list(range(8,63)))]}[which]
for nm,f0,ix in sel:
    ob=lambda i:f0(i)[:,ix]; f=train(trA,ob,1,3000); ref=f0(trA[:8000])
    for ed in ('t30','t50'):
        X=[]
        for j in range(n):
            g=fill(Z['glow'][j]); g=(g-g.mean())/g.std(); R=fill(Z[ed][j],.5)
            if which=='orig' and ref.shape[1]>3: g=g*ref[:,113:].std(1).median().item()+ref[:,113:].mean().item()
            X.append(torch.cat([sh[j],torch.tensor(np.r_[R*4,g],device=dev,dtype=torch.float32)]))
        rep(f'{nm} s{seed} {ed}',f(torch.stack(X)[:,ix]).exp().cpu().numpy())
        if ref.shape[1]==3: break
