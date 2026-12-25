import cv2,numpy as np,glob,sys
fs=sorted(glob.glob('fr/*.png')); I=[cv2.imread(f) for f in fs]; print(len(I),I[0].shape)
sm=[cv2.resize(i[:,:],(96,54)).astype(float) for i in I]; d=[np.abs(a-b).mean() for a,b in zip(sm,sm[1:])]
print('cuts (video s):',[(round(i/4+.25,2),round(v,1)) for i,v in enumerate(d) if v>6])
# red curve in the full-burn frame
im=I[int(63*4)].astype(int); B,G,R=im[...,0],im[...,1],im[...,2]; m=(R>110)&(G<70)&(B<80); m[850:]=0
cols=np.where(m.any(0))[0]; cols=cols[(cols<1000)]; y=np.array([np.median(np.where(m[:,c])[0]) for c in cols]); print('red cols',cols[0],cols[-1],'y',y[::25])
np.savez('red.npz',c=cols,y=y)
g=[i for i in range(len(I))]
# luminance strip along jet axis, wide camera
out=[]
for t in (10,12,14,17,20,23,26,29,31,55,57,59,60): 
    f=I[int(t*4)]; out.append(cv2.resize(f[500:720,0:640],(1920,660)))
cv2.imwrite('strips.png',np.vstack([cv2.resize(o,(1280,300)) for o in out[::2]]))
