import torch,sys,time,torch.nn as nn; sys.path.insert(0,sys.argv[1]); from solver import thrust_coef
seed=int(sys.argv[2]); torch.manual_seed(seed); dev='cuda'
D=[torch.load(f'{sys.argv[1]}/d{i}.pt') for i in (2,3,4,5,6)]; d={k:torch.cat([x[k] for x in D]).to(dev) for k in D[0]}
s=d['s']; r=(s[:,2]-s[:,1])/(s[:,1]-s[:,0]); ok=(s<100).all(1)&~d['P'].isnan().any(1)&(r>.75)&(r<1.35)
d={k:v[ok] for k,v in d.items()}; n=len(d['th']); pm=torch.randperm(n,device=dev); d={k:v[pm] for k,v in d.items()}
uni=d['th'][:,4]==0; iu=uni.nonzero()[:,0]; iv=(~uni).nonzero()[:,0]
teU,trU=iu[:3000],iu[3000:]; teV,trV=iv[:3000],iv[3000:]; trA=torch.cat([trU,trV])
lo=torch.tensor([2.5,.35,1.15,0.,-.10],device=dev); hi=torch.tensor([4.1,1.25,1.26,14.,.20],device=dev)
def obs_s(i):  # shock positions: 0.05 D reading error each + 1.5% shared stretch (perspective)
    x=d['s'][i]; return x*(1+.015*torch.randn(len(i),1,device=dev))+.05*torch.randn_like(x)
xg=(torch.arange(d['P'].shape[1],device=dev)+1)*.1
def smooth(z,k): return nn.functional.avg_pool1d(nn.functional.pad(z[:,None],(k//2,k//2),mode='replicate'),k,1)[:,0]
def obs_i(i):  # what an image adds: outline + axis glow, with unknown shear-layer growth, camera gain and gamma, blur
    b=len(i); g=lambda *q:torch.randn(*q,device=dev)
    st=1+.015*g(b,1); idx=((xg[None]/st)/.1-1).clamp(0,len(xg)-1.001); a=idx.floor().long(); f=idx-a
    get=lambda k:(lambda z:z.gather(1,a)*(1-f)+z.gather(1,a+1)*f)(d[k][i])
    R=get('R')+.03*torch.rand(b,1,device=dev)*xg+.03*smooth(g(b,len(xg)),9)*3
    B=(torch.rand(b,1,device=dev)*4+2)*torch.log(get('T'))+(.5+torch.rand(b,1,device=dev))*torch.log(get('P').clamp_min(1e-3))
    B=smooth(B,3)*(.4+.6*torch.rand(b,1,device=dev))+g(b,1)+.1*g(b,len(xg))
    return torch.cat([obs_s(i),R[:,:110]*4,B[:,:110]],1)
def net(k,o): return nn.Sequential(nn.Linear(k,384),nn.SiLU(),nn.Linear(384,384),nn.SiLU(),nn.Linear(384,384),nn.SiLU(),nn.Linear(384,o)).to(dev)
def train(tr,obs,phys,steps=5000):
    x0=obs(tr[:8000]); mu,sd=x0.mean(0),x0.std(0)+1e-3; m=net(x0.shape[1],5 if phys else 1); y=torch.log(d['C'])
    opt=torch.optim.AdamW(m.parameters(),2e-3,weight_decay=1e-3); sch=torch.optim.lr_scheduler.OneCycleLR(opt,2e-3,steps)
    def f(x):
        o=m((x-mu)/sd)
        if not phys: return o[:,0]*.3+2.2,None
        q=torch.sigmoid(o); return torch.log(thrust_coef(lo+(hi-lo)*q,40).clamp_min(.5)),q   # hard-wired momentum equation
    for _ in range(steps):
        i=tr[torch.randint(len(tr),(1024,),device=dev)]; p,q=f(obs(i)); L=((p-y[i])**2).mean()*10
        if phys: L=L+.1*((q-(d['th'][i]-lo)/(hi-lo))**2).mean()
        opt.zero_grad(); L.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step(); sch.step()
    return lambda x: f(x)[0].detach()
def like(x,bank):
    S=d['s'][bank]; e=x[:,None]-S[None]; C=.05**2*torch.eye(3,device=dev)+0
    v=(e**2).sum(-1)/.05**2; pr=(e*S[None]).sum(-1)/.05**2; ss=(S**2).sum(-1)[None]/.05**2+1/.015**2   # marginalise stretch
    return -.5*(v-pr**2/ss)-.5*torch.log(ss)
def match(x,bank,sub=None):
    y=torch.log(d['C'])[bank]; w=torch.softmax(like(x,bank),1); m=w@y; return m,(w@y**2-m**2).clamp_min(0).sqrt()
def textbook(x):
    L=(x[:,2]-x[:,0])/2; return torch.log(1.2*((L/1.306)**2+1))
def sc(p,i):
    e=torch.exp(p-torch.log(d['C'][i]))-1; near=((d['s'][i]-torch.tensor([1.8,4.97,8.19],device=dev)).abs()<.6).all(1)
    f=lambda e:f'68%: {100*e.abs().quantile(.68):5.1f}  bias {100*e.median():+5.1f}'
    return f(e)+' | E-2-like '+f(e[near])+f' (n={int(near.sum())})'
t=time.time(); real=torch.tensor([[1.80,4.97,8.19]],device=dev)
xu,xv,Iu,Iv=obs_s(teU),obs_s(teV),obs_i(teU),obs_i(teV)
print('valid',n,'seed',seed)
for nm,tr in (('uniform-exit sims',trU),('widened sims',trA)):
    te=[('uniform truth',teU,xu,Iu),('non-uniform truth',teV,xv,Iv)]
    M={'textbook':(textbook,0),'sim matching':(lambda x:torch.cat([match(c,tr)[0] for c in x.split(500)]),0),
       'NN shocks':(train(tr,obs_s,0),0),'physics-NN shocks':(train(tr,obs_s,1),0),'NN image':(train(tr,obs_i,0),1),'physics-NN image':(train(tr,obs_i,1),1)}
    for tn,i,xs,xi in te:
        print(f'--- knowledge: {nm}; test: {tn}')
        for k,(f,im) in M.items(): print(f'{k:18s}',sc(f(xi if im else xs),i))
    m,sd=match(real,tr); print('REAL shocks C: match %.2f (+-%.1f%%)'%(m.exp(),100*sd),' textbook %.2f'%textbook(real).exp(),' NN %.2f'%M['NN shocks'][0](real).exp(),' physNN %.2f'%M['physics-NN shocks'][0](real).exp())
    for lab,mask in (('lip angle known +-1 (8deg)',(d['th'][tr,3]-8).abs()<1),('gamma known +-.01 (1.2)',(d['th'][tr,2]-1.2).abs()<.01),('both',((d['th'][tr,3]-8).abs()<1)&((d['th'][tr,2]-1.2).abs()<.01))):
        m,sd=match(real,tr[mask]); print(f'   if {lab}: C {m.exp().item():.2f} +-{100*sd.item():.1f}%')
for k in (300,1500):
    print(f'only {k} training sims (uniform):',' plain',sc(train(trU[:k],obs_s,0,2500)(xu),teU),'\n     physics',sc(train(trU[:k],obs_s,1,2500)(xu),teU))
print(f'{time.time()-t:.0f}s')
