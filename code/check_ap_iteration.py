"""Runs alternating projections on the path and cycle instances and prints the observed ratios (Section 6)."""
import numpy as np
rng=np.random.default_rng(3)
def projB(z,match,N):
    out=np.zeros(N)
    for (i,j) in match:
        t=np.clip((z[i]-z[j])/2,-1,1); out[i]=t; out[j]=-t
    return out
def run(N,R,edges_by_factor,iters=4000):
    a=rng.standard_normal((R,N))*1e-3; a-=a.mean(0)
    ratios=[]
    for k in range(iters):
        b=np.array([projB(a[r],edges_by_factor[r],N) for r in range(R)])
        an=b-b.mean(0)
        n0,n1=np.linalg.norm(a),np.linalg.norm(an)
        if n0<1e-280: break
        ratios.append(n1/n0); a=an
    return np.median(ratios[-200:])
res=[]
for N in [3,4,5,8,11]:
  for R in [2,3,4]:
    path=[[(i,i+1) for i in range(0,N-1,2)],[(i,i+1) for i in range(1,N-1,2)]]+[[]]*(R-2)
    rho=1-(1-np.cos(np.pi/N))/R
    r=run(N,R,path)
    res.append((N,R,round(r,9),round(rho,9),abs(r-rho)<1e-6))
for x in res: print(x)
print('all match',all(x[4] for x in res))
# cycle (even N) is faster than path
N,R=8,2
cyc=[[(i,i+1) for i in range(0,N,2)],[(i,(i+1)%N) for i in range(1,N,2)]]
def run_diff(N,R,ebf,iters=3000):
    a=rng.standard_normal((R,N))*1e-3; a-=a.mean(0); prev=None; rs=[]
    for k in range(iters):
        b=np.array([projB(a[r],ebf[r],N) for r in range(R)]); an=b-b.mean(0)
        d=np.linalg.norm(an-a)
        if prev and d>1e-250: rs.append(d/prev)
        prev=d; a=an
    return np.median(rs[-200:])
for N in [6,8,10]:
    cyc=[[(i,i+1) for i in range(0,N,2)],[(i,(i+1)%N) for i in range(1,N,2)]]
    pth=[[(i,i+1) for i in range(0,N-1,2)],[(i,i+1) for i in range(1,N-1,2)]]
    print('N',N,'cycle diff-ratio',round(run_diff(N,2,cyc),9),'NJJ formula',round(1-(1-np.cos(2*np.pi/N))/2,9),'| path',round(run_diff(N,2,pth),9),'formula',round(1-(1-np.cos(np.pi/N))/2,9))
