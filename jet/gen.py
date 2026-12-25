import torch,sys,time; sys.path.insert(0,sys.argv[1]); from solver import *
seed=int(sys.argv[2]); torch.manual_seed(seed); n=int(sys.argv[3]); dev='cuda'
lo=torch.tensor([2.5,.35,1.15,0.,-.10],device=dev); hi=torch.tensor([4.1,1.25,1.26,14.,.20],device=dev)
th=lo+(hi-lo)*torch.rand(n,5,device=dev)
th[:n//2,4]=0      # first half: uniform-exit family (what a simple solver assumes)
t=time.time(); P,T,R=march(th,N=80,L=12.); s=shocks(P,n=3)
torch.save(dict(th=th.cpu(),C=thrust_coef(th).cpu(),s=s.cpu(),P=P[:,4::5].cpu(),T=T[:,4::5].cpu(),R=R[:,4::5].cpu()),f'{sys.argv[1]}/d{seed}.pt')
ok=(s<100).all(1)&~P.isnan().any(1); print(seed,f'{time.time()-t:.0f}s valid {ok.float().mean():.3f}')
