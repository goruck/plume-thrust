import cv2,numpy as np,sys
D=sys.argv[1]
im=cv2.imread(D+'/r/s66.png'); print(im.shape)
# find green marker lines and strip bounds
g=(im[:,:,1].astype(int)-im[:,:,2]>80); c=g[1500:1700].sum(0); print('green cols',[i for i in np.where(c>120)[0]])
row=im[:, 2000].sum(1); on=np.where(row>120)[0]; br=np.split(on,np.where(np.diff(on)>3)[0]+1); print('bands@x=2000',[(b[0],b[-1]) for b in br if len(b)>40])
r=im[1300].sum(1); on=np.where(r>60)[0]; print('cols',on[0],on[-1])
ims=[cv2.resize(cv2.imread(f'{D}/r/w{t}.png'),(1280,720)) for t in (134,136,138,140,142,144)]
cv2.imwrite(D+'/r/wide.png',np.vstack([np.hstack(ims[i:i+2]) for i in (0,2,4)]))
y0,y1=[(b[0],b[-1]) for b in br if len(b)>200][0]
cv2.imwrite(D+'/r/strip.png',im[y0-10:y1+10,140:3700])
