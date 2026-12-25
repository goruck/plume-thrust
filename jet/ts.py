import torch,sys,torch.nn as nn; sys.path.insert(0,sys.argv[1]); mode=sys.argv[2]; dev='cuda'; torch.manual_seed(0)
D=[torch.load(f'{sys.argv[1]}/d{i}.pt') for i in (2,3,4,5,6)]; s=torch.cat([x['s'] for x in D]).to(dev); C=torch.cat([x['C'] for x in D]).to(dev)
r=(s[:,2]-s[:,1])/(s[:,1]-s[:,0]); ok=(s<100).all(1)&(r>.75)&(r<1.35)&(C>1); s,C=s[ok],C[ok]; p=torch.randperm(len(s),device=dev); te,tr=p[:4000],p[4000:]
Tn=300 # 60 s at 5 Hz
def batch(i):
    b=len(i); g=lambda *q:torch.randn(*q,device=dev)
    w=g(b,Tn).cumsum(1)/Tn**.5; w=w-w.mean(1,keepdim=True); dl=.02*w                    # real thrust wander, ~2% (log)
    x=s[i][:,None]*(1+.5*dl[...,None])*(1+.015*g(b,1,1))                              # 1% spacing <-> 2% thrust (video's figure)
    x=x+(.05*g(b,Tn,3) if mode=='independent' else .05*g(b,1,3)+.03*g(b,Tn,3))         # reading error: fresh each frame vs mostly fixed
    return (x-4.5)/2.5,torch.log(C[i])[:,None]+dl
class G(nn.Module):
    def __init__(z): super().__init__(); z.g=nn.GRU(3,96,2,batch_first=True,bidirectional=True); z.o=nn.Linear(192,1)
    def forward(z,x): return z.o(z.g(x)[0])[...,0]*.3+2.2
gru=G().to(dev); mlp=nn.Sequential(nn.Linear(3,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,1)).to(dev)
def fit(f,m,steps):
    o=torch.optim.AdamW(m.parameters(),2e-3); c=torch.optim.lr_scheduler.OneCycleLR(o,3e-3,steps)
    for _ in range(steps):
        x,y=batch(tr[torch.randint(len(tr),(256,),device=dev)]); q=f(x,y); o.zero_grad(); q.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.); o.step(); c.step()
F1=lambda x:mlp(x)[...,0]*.3+2.2
fit(lambda x,y:((F1(x[:,::10])-y[:,::10])**2).mean()*10,mlp,2500); 
mlpA=nn.Sequential(nn.Linear(3,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,1)).to(dev); FA=lambda x:mlpA(x)[...,0]*.3+2.2
fit(lambda x,y:((FA(x.mean(1))-y.mean(1))**2).mean()*10,mlpA,2500); fit(lambda x,y:((gru(x)-y)**2).mean()*10,gru,1800)
with torch.no_grad():
    x,y=batch(te); P={'single frame':F1(x),'GRU':torch.cat([gru(c) for c in x.split(500)])}
    q=lambda e:100*e.abs().quantile(.68).item()
    print('mode',mode); print(f"  absolute thrust err 68%: single frame {q(P['single frame'][:,0]-y[:,0]):.1f}  average all frames {q(FA(x.mean(1))-y.mean(1)):.1f}  GRU {q(P['GRU'].mean(1)-y.mean(1)):.1f}")
    dm=lambda z:z-z.mean(1,keepdim=True)
    k=15; sm=nn.functional.avg_pool1d(nn.functional.pad(P['single frame'][:,None],(k//2,k//2),mode='replicate'),k,1)[:,0]
    f=lambda z:q((dm(z)-dm(y)).flatten()[::50]); print(f"  time-variation err 68%: per-frame {f(P['single frame']):.2f}  moving average {f(sm):.2f}  GRU {f(P['GRU']):.2f}")
