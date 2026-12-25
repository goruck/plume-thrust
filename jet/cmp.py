import cv2,numpy as np,sys
r=lambda f:cv2.imread(f)
rows=[['o0.6.png','o2.png'],['o12.png','p124.png'],['o26.png','o40.png'],['p156.png','o59.png'],['o61.png','o63.png']]
cv2.imwrite('cmp.png',np.vstack([np.hstack([r(a),r(b)]) for a,b in rows]))
