import cv2,numpy as np,sys
np.set_printoptions(precision=2,suppress=True,linewidth=180)
# ---- truth from plotted telemetry curve, calibrated on on-screen labels (t = video - 2.2 s)
z=np.load('red.npz'); tt=(z['c']-90.3)/26.5; Y=lambda t:np.interp(t,tt,z['y'])
lab=np.array([(8.3,22.7),(9.8,22.7),(15.3,23.4),(22.3,24.5),(23.8,24.7),(29.3,24.9)])
k=np.polyfit([Y(t) for t in lab[:,0]],lab[:,1],1); print('telemetry fit resid klbf',np.round(np.polyval(k,[Y(t) for t in lab[:,0]])-lab[:,1],2))
sm=lambda t:np.mean([np.polyval(k,Y(t+d)) for d in np.linspace(-.5,.5,9)])
# ---- nozzle ellipse
MAJ,MIN,XC,YC=75.0,53.6,1058.8,613.4; sinp=np.sqrt(1-(MIN/MAJ)**2); cosp=MIN/MAJ; print('axis foreshortening',round(sinp,3))
xg=np.arange(1,111)*.1
ref=None; rows=[]
def lum(i): return cv2.imread(f'fr/{i:04d}.png').astype(np.float32)
base=lum(100)[560:670,1020:1100].mean(2)
T=np.arange(7.,36.1,1.0); S=[];prof=[]; imgs=[]
for v in T:
    acc=0
    for j in range(-2,3):
        im=lum(int(round(v*4))+1+j); g=im.mean(2)
        r=cv2.matchTemplate(g[545:685,1000:1120],base[8:-8,8:-8],cv2.TM_CCOEFF_NORMED); _,mx,_,loc=cv2.minMaxLoc(r); dx,dy=loc[0]-28,loc[1]-23
        if mx<.5 or abs(dx)>8 or abs(dy)>8: dx=dy=0
        acc=acc+cv2.warpAffine(g,np.float32([[1,0,-dx],[0,1,-dy]]),(1920,1080))
    g=acc/5; imgs.append(g)
    ax=g[int(YC)-4:int(YC)+5].mean(0); ax=np.convolve(ax,np.ones(5)/5,'same'); prof.append(ax)
prof=np.array(prof); D=np.zeros_like(prof); D[:,6:-6]=prof[:,:-12]-prof[:,12:]   # brightening toward the left = shock tip
D/=np.maximum(prof,30)
guess=[970,810,640]; pos=[]
for d in D:
    p=[]
    for q,w in zip(guess,(22,28,38)):
        s=d[q-w:q+w+1]; m=np.clip(s-.6*s.max(),0,None); p.append(q-w+(m*np.arange(len(m))).sum()/m.sum())
    pos.append(p)
pos=np.array(pos)
for v,p in zip(T[::3],pos[::3]): print('video s',v,'shock px',p,'F klbf %.2f'%sm(v-2.2))
# ---- pixel -> x/D with perspective; Zd from cell-ratio 1.015 (shape only) using the time-averaged positions
inv=lambda px,Zd:(lambda u:u/(MAJ*sinp+u*cosp/Zd))(XC-px)
zs=np.linspace(15,400,2000); m=pos.mean(0); r=[(lambda a:(a[2]-a[1])/(a[1]-a[0]))(inv(m,q)) for q in zs]; Zd=zs[np.argmin(np.abs(np.array(r)-1.015))]; print('camera distance (diameters)',round(Zd,1))
sx=inv(pos,Zd); print('x/D first',sx[:3].mean(0),'last',sx[-6:].mean(0),'ratio',sx[-6:].mean(0)/sx[:3].mean(0))
sc=1/(1-xg*cosp/Zd); px=XC-MAJ*sinp*xg*sc
G=[];E={f:[] for f in('t30','t50')}
for g in imgs:
    G.append([g[int(YC)-7:int(YC)+8,int(p)-2:int(p)+3].mean() for p in px]); e={f:[] for f in E}
    for p,s in zip(px,sc):
        w=np.convolve(g[int(YC-1.0*MAJ*s):int(YC)+1,int(p)-2:int(p)+3].mean(1)[::-1],np.ones(3)/3,'same'); n=np.arange(len(w))/(MAJ*s)
        o=(n>.15)&(np.arange(len(w))<len(w)-3); q=w[o]; h=n[o]; bg=np.percentile(q,3); pk=np.percentile(q,90)
        for f,a in(('t30',.3),('t50',.5)): e[f].append(h[np.where(q>bg+a*(pk-bg))[0][-1]])
    for f in E: E[f].append(e[f])
print('outline t50 @1.5..10.5D first/last',np.array(E['t50'])[0][14::10],np.array(E['t50'])[-1][14::10])
np.savez(sys.argv[1]+'/tele.npz',T=T,F=np.array([sm(v-2.2) for v in T]),shock=sx,glow=np.array(G),px=pos,sinp=sinp,**{k:np.array(v) for k,v in E.items()})
