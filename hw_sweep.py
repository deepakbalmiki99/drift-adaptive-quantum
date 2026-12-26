"""Feasibility check of a short IBM hardware test: finite input windows, 5-qubit chains, recorded T1, T2 and readout errors."""
import csv,sys,os,collections,itertools,numpy as np
sys.path.insert(0,'..')
from drift_adaptive_qrc_library import N,D,Zs,Xs,obs,ridge,aug
root=sys.argv[1];K=['T1','T2','prob_meas0_prep1','prob_meas1_prep0']
raw=collections.defaultdict(dict)
fl=lambda s:float(s) if s not in('',None) else np.nan
for r in csv.DictReader(open(root+'/ibm_calibration_history.csv')):
    raw[r['backend']].setdefault(r['snapshot_time'],np.full((156,4),np.nan))[int(r['qubit'])]=[fl(r[k]) for k in K]
adj=collections.defaultdict(lambda:collections.defaultdict(set))
for r in csv.DictReader(open(root+'/coupling_map.csv')):
    a,b=int(r['q1']),int(r['q2']);adj[r['backend']][a].add(b);adj[r['backend']][b].add(a)
rng=np.random.default_rng(5);cases=[]
for bk in sorted(raw):
    dd={}
    for t in sorted(raw[bk]):dd[t[:10]]=raw[bk][t]
    A=np.array([dd[k] for k in sorted(dd)])
    for i in range(1,len(A)):A[i]=np.where(np.isnan(A[i]),A[i-1],A[i])
    n=0
    while n<20:
        d0=int(rng.integers(0,len(A)-30));p=[int(rng.integers(156))]
        while len(p)<5:
            nb=sorted(adj[bk][p[-1]]-set(p))
            if not nb:break
            p.append(int(rng.choice(nb)))
        if len(p)<5:continue
        x=A[[d0,d0+1,d0+7,d0+28]][:,p]
        if np.isnan(x).any() or x[0,:,0].min()<60:continue   # a user would avoid visibly bad qubits on day 0
        cases.append(x);n+=1
def layerU(seed,js):
    r=np.random.default_rng(seed);U=np.eye(D,dtype=complex)
    for i in (0,2,1,3):
        th=js*r.uniform(.5,1)*r.choice([-1,1]);U=(np.cos(th)*np.eye(D)-1j*np.sin(th)*Xs[i]@Xs[i+1])@U
    return np.diag(np.exp(-1j*sum(r.uniform(.3,1.2)*z for z in Zs)))@U
def chan(r,g,l,dep):
    S=len(r)
    for q in range(N):
        a=2**q;b=2**(N-1-q);x=r.reshape(S,a,2,b,a,2,b);y=np.empty_like(x);o=(1-dep)*l[q]
        y[:,:,0,:,:,0]=x[:,:,0,:,:,0]+g[q]*x[:,:,1,:,:,1];y[:,:,1,:,:,1]=(1-g[q])*x[:,:,1,:,:,1]
        y[:,:,0,:,:,1]=o*x[:,:,0,:,:,1];y[:,:,1,:,:,0]=o*x[:,:,1,:,:,0]
        p0,p1=y[:,:,0,:,:,0].copy(),y[:,:,1,:,:,1].copy();y[:,:,0,:,:,0]=(1-dep/2)*p0+dep/2*p1;y[:,:,1,:,:,1]=(1-dep/2)*p1+dep/2*p0
        r=y.reshape(S,D,D)
    return r
def inp(R,S,inq):
    o=np.ones((S,1,1))
    for q in range(N):
        A=R if q in inq else np.broadcast_to(np.eye(2),(S,2,2));m=o.shape[1];o=np.einsum('sij,skl->sikjl',o,A).reshape(S,2*m,2*m)
    return o
def session(u,Win,cal,dt,U,shots,rg,inq):
    T1,T2=cal[:,0],np.minimum(cal[:,1],2*cal[:,0]);g=1-np.exp(-dt/T1);l=np.exp(-dt/T2);S=len(u)-Win+1;r=np.zeros((S,D,D),complex);r[:,0,0]=1
    for k in range(Win):
        th=np.pi*u[k:k+S]/2;c,s=np.cos(th),np.sin(th);R=np.zeros((S,2,2));R[:,0,0]=c;R[:,1,1]=c;R[:,0,1]=-s;R[:,1,0]=s
        V=U@inp(R,S,inq);r=chan(V@r@V.conj().transpose(0,2,1),g,l,.008)
    p=np.clip(np.einsum('sii->si',r).real,0,None)
    M=np.ones((1,1))
    for q in range(N):M=np.kron(M,np.array([[1-cal[q,3],cal[q,2]],[cal[q,3],1-cal[q,2]]]))
    p=p@M.T;p/=p.sum(1,keepdims=True);n=rg.multinomial(shots,p);return aug(n/shots@obs.T)
def nm(p,y):return np.sqrt(np.mean((p-y)**2)/np.var(y))

sel=cases[::2];ntr,nte=120,60
def go(Win,js,inq,gam,sh,cs,days,verbose=True):
    out=collections.defaultdict(list);tm=[]
    for c,x in enumerate(cs):
        rg=np.random.default_rng(100+c);dt=-np.log(1-gam)*np.exp(np.mean(np.log(x[0,:,0])));tm.append(Win*(dt+.5)+255);U=layerU(c,js);n=ntr+nte;u=rg.uniform(0,1,n+Win+3);full=u[4:]
        ses=lambda d:session(full,Win,x[d],dt,U,sh,rg,inq)
        F={('d',d):ses(d) for d in days};F['rep']=ses(0);T0=Win-1+4;t=np.arange(n)+T0
        Y={'product u(t)u(t-1)':u[t]*u[t-1],'recall u(t-1)':u[t-1],'NARMA-2':None}
        v=.5*u;y=np.zeros(len(u)+1)
        for m in range(1,len(u)):y[m+1]=.4*y[m]+.4*y[m]*y[m-1]+.6*v[m]**3+.1
        Y['NARMA-2']=y[t+1]
        for nme,yy in Y.items():
            w=ridge(F['d',0][:ntr],yy[:ntr])
            for key in F:
                f=F[key];out[nme,key].append((nm(f[ntr:]@w,yy[ntr:]),nm(f[ntr:]@ridge(f[:ntr],yy[:ntr]),yy[ntr:])))
    return {k:np.array(v) for k,v in out.items()},n*sh*np.mean(tm)/1e6,n*sh*max(tm)/1e6
if __name__=='__main__':
    for Win in(4,6):
      for js in(.4,.8):
        for inq in((0,),(0,2,4),(0,1,2,3,4)):
          for gam in(.2,.35):
            o,q,_=go(Win,js,inq,gam,1000,sel[:14],(0,3))
            print(Win,js,len(inq),gam,f'{q:.0f}s',' | '.join(f"{t}: refit {np.median(o[t,('d',0)][:,1]):.2f} rep {np.median(o[t,'rep'][:,0]):.2f} old+28 {np.median(o[t,('d',3)][:,0]):.2f}" for t in('product u(t)u(t-1)','recall u(t-1)','NARMA-2')),flush=True)
