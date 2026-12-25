import cv2,numpy as np,sys
D=sys.argv[1]; out=sys.argv[2]; xg=np.arange(1,121)*.1; shock=np.array([0,1.80,4.97,8.19,11.25])
def curves(L,xpix,cy,Dpx):
    """L luminance; for each station: axis glow and half-widths by three edge definitions"""
    G=[];E={k:[] for k in('t30','t50','grad')};
    for x,c,dp in zip(xpix,cy,Dpx):
        x=int(round(x)); 
        if x<3 or x>=L.shape[1]-3: G.append(np.nan); [E[k].append(np.nan) for k in E]; continue
        w=L[:,x-3:x+4].mean(1); w=np.convolve(w,np.ones(9)/9,'same'); c=int(c); h=int(1.0*dp)
        G.append(w[c-int(.12*dp):c+int(.12*dp)].mean()); r={k:[] for k in E}
        for sg in(1,-1):
            idx=c+sg*np.arange(int(.15*dp),h); idx=idx[(idx>=6)&(idx<L.shape[0]-6)]; q=w[idx]; s=(idx-c)*sg/dp
            bg=np.percentile(q,3); pk=np.percentile(q,90)
            for k,f in(('t30',.3),('t50',.5)):
                b=np.where(q>bg+f*(pk-bg))[0]; r[k].append(s[b[-1]] if len(b) and b[-1]<len(s)-2 else np.nan)
            g=np.gradient(np.convolve(q,np.ones(11)/11,'same')); g[:8]=0; g[-8:]=0; r['grad'].append(s[np.argmin(g)])
        for k in E: E[k].append(np.mean(r[k]))
    return np.array(G),{k:np.array(v) for k,v in E.items()}
res={}
im=cv2.imread(D+'/r/s66.png').astype(float); a=im[200:660,158:3680]   # straightened strip
L=a.mean(2); s=(3206-723)/(11.25-1.80); x0=723-1.8*s-158; print('strip px/D',s,'x0',x0)
nz=L[:, int(x0)]; cy=0.5*(255-200+0)+0; 
col=np.where(L[:,int(x0)-10:int(x0)+10].mean(1)>150)[0]; print('nozzle rows',col[0],col[-1],'height/D',(col[-1]-col[0])/s); cy=(col[0]+col[-1])/2
res['strip']=curves(L,x0+xg*s,np.full(len(xg),cy),np.full(len(xg),s))
def wide(t,save=False):
    im=cv2.imread(f'{D}/r/w{t}.png').astype(float); L=im.mean(2); k=3*2560/2091
    px=np.array([930,858,729,595,465])*k
    # 1-D projective map x/D -> pixel through nozzle + 4 labelled shocks
    A=np.stack([shock,np.ones(5),-px*shock],1); a_,b_,c_=np.linalg.lstsq(A,px,rcond=None)[0]
    f=lambda x:(a_*x+b_)/(c_*x+1); xp=f(xg); loc=np.abs(f(xg+.05)-f(xg-.05))/.1
    e=np.abs(f(shock)-px).max(); D0=47*k; Dp=D0*loc/np.abs(f(.05)-f(-.05))*.1
    cyr=[]
    for x in xp:   # plume centre = luminance centroid
        x=int(x); w=L[700:1300,max(x-5,0):x+6].mean(1); w=np.clip(w-np.percentile(w,20)-.4*np.ptp(w),0,None); cyr.append(700+(w*np.arange(600)).sum()/w.sum())
    cyr=np.polyval(np.polyfit(xg,cyr,1),xg)
    if save: print('wide map resid px',e,'Dpx',Dp[0],Dp[-1],'cy',cyr[0],cyr[-1])
    return curves(L,xp,cyr,Dp)
for n,t in enumerate((122,124,126,128,130,132,134,162,164,166)): res[f'w{t}']=wide(t,n==0)
np.set_printoptions(precision=2,suppress=True,linewidth=200)
for k in('strip','w122','w130',"w164"):
    print(k,'glow',res[k][0][4::10]); [print('   R',e,res[k][1][e][4::10]) for e in res[k][1]]
np.savez(out+'/real.npz',**{f'{k}_{n}':v for k,(g,E) in res.items() for n,v in [('glow',g)]+list(E.items())})
