import torch,sys; dev='cuda'; torch.manual_seed(0)
D=[torch.load(f'{sys.argv[1]}/d{i}.pt') for i in (2,3,4,5,6)]; s=torch.cat([x['s'] for x in D]).to(dev); C=torch.cat([x['C'] for x in D]).to(dev)
r=(s[:,2]-s[:,1])/(s[:,1]-s[:,0]); ok=(s<100).all(1)&(r>.75)&(r<1.35)&(C>1); s,C=s[ok],C[ok]; p=torch.randperm(len(s),device=dev); te,tr=p[:4000],p[4000:]
y=torch.log(C)
for name,read,st in (('single frame',.05,.015),('300 frames averaged, independent noise (+.01 sim grid)',.0104,.015),('same, no perspective error',.0104,.0005),('300 frames, fixed .05 + .03 random',.05003,.015)):
    x=s[te]*(1+st*torch.randn(4000,1,device=dev))+read*torch.randn(4000,3,device=dev); out=[]
    for c in x.split(500):
        S=s[tr][None]; e=c[:,None]-S; ss=(S**2).sum(-1)/read**2+1/st**2; l=-.5*((e**2).sum(-1)/read**2-((e*S).sum(-1)/read**2)**2/ss)-.5*ss.log(); out.append(torch.softmax(l,1)@y[tr])
    print(f'{name}: 68% err {100*(torch.cat(out)-y[te]).abs().quantile(.68).item():.1f}')
