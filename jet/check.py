import torch,sys,time; sys.path.insert(0,sys.argv[1]); from solver import *
# (M, pe/pa, spacing shown in video); gamma/angle not shown there -> try a few
V=[(3.74,.63,3.26),(2.76,1.08,3.20),(3.46,.98,3.92),(2.91,.75,2.75),(3.11,.90,3.26),(2.94,.74,2.77)]
for N,sub in((80,8),(160,16)):
  for g,a in((1.18,0.),(1.18,8.),(1.24,8.)):
    th=torch.tensor([[m,p,g,a,0.] for m,p,_ in V],device='cuda'); t=time.time()
    P,T,R=march(th,N=N,sub=sub); s=shocks(P)
    print(f'N={N} g={g} ang={a} {time.time()-t:.0f}s nan={bool(P.isnan().any())}')
    for (m,p,sp),q,c in zip(V,s.tolist(),thrust_coef(th).tolist()):
        pp=1.306*( (m*m-1)**.5); print(f'  M{m} pr{p}: shocks {[round(z,2) for z in q]} spacing {(q[2]-q[0])/2:.2f} video {sp} linear {pp:.2f} F/paA {c:.2f}')
