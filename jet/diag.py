import torch,sys
d=torch.load(sys.argv[1]+'/d0.pt'); th,s=d['th'],d['s']; bad=(s>100); print('nan',d['P'].isnan().any(1).float().mean(), 'missing 1st/2nd/3rd',bad.float().mean(0))
b=bad.any(1); lin=1.306*(th[:,0]**2-1).sqrt()*th[:,1]**.4
print('missing & expected 3rd shock beyond ~9.5D:',(b&(2.6*lin>9.5)).float().mean())
for i,n in enumerate(['M','pr','g','ang','s']):
    q=torch.quantile(th[:,i],torch.linspace(0,1,6)); print(n,[f'{b[(th[:,i]>=q[j])&(th[:,i]<=q[j+1])].float().mean():.2f}' for j in range(5)])
obs=torch.tensor([1.80,4.97,8.19]); near=((s[:,:2]-obs[:2]).abs()<.25).all(1); print('near real obs (first 2):',near.sum().item(),'of which 3rd missing',(b&near).sum().item(), '3rd range',s[near&~b][:,2].min().item(),s[near&~b][:,2].max().item())
