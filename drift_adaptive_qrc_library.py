import numpy as np
from numpy.linalg import solve
N=5;D=2**N;SE=10;W=200;TR=2000;TE=3000;T=W+TR+TE;SH=10000;G0=.2;LAM=1e-4
Z=np.diag([1.,-1]);X=np.array([[0,1.],[1,0]]);I=np.eye(2)
def op(o,i):
    m=np.eye(1)
    for k in range(N): m=np.kron(m,o if k==i else I)
    return m
Zs=[np.diag(op(Z,i)) for i in range(N)]; Xs=[op(X,i) for i in range(N)]
obs=np.array(Zs+[Zs[i]*Zs[j] for i in range(N) for j in range(i)])  # 5 <Z>, 10 <ZZ>
def U(s):
    r=np.random.default_rng(s);H=sum(np.diag(1.0*Zs[i]) for i in range(N))
    for i in range(N):
        for j in range(i): H=H+r.uniform(-.5,.5)*Xs[i]@Xs[j]
    w,v=np.linalg.eigh(H);return (v*np.exp(-1j*w*2.0))@v.T
def damp(r,g):  # r: C,S,D,D ; g: C
    C,S=r.shape[:2];g=g[:,None,None,None,None,None];s=np.sqrt(1-g)
    for q in range(N):
        a=2**q;b=2**(N-1-q);x=r.reshape(C,S,a,2,b,a,2,b);y=np.empty_like(x)
        y[:,:,:,0,:,:,0]=x[:,:,:,0,:,:,0]+g*x[:,:,:,1,:,:,1]
        y[:,:,:,1,:,:,1]=(1-g)*x[:,:,:,1,:,:,1]
        y[:,:,:,0,:,:,1]=s*x[:,:,:,0,:,:,1];y[:,:,:,1,:,:,0]=s*x[:,:,:,1,:,:,0]
        r=y.reshape(C,S,D,D)
    return r
def run(u,G,check=False):
    C=G.shape[0];S=u.shape[0];Us=np.array([U(100+s) for s in range(S)])
    r=np.zeros((C,S,D,D),complex);r[...,0,0]=1;out=np.empty((C,S,u.shape[1],15))
    for t in range(u.shape[1]):
        th=np.pi*u[:,t]/2;c,s=np.cos(th),np.sin(th)
        R=np.zeros((S,2,2));R[:,0,0]=c;R[:,1,1]=c;R[:,0,1]=-s;R[:,1,0]=s
        V=Us@np.einsum('sij,kl->sikjl',R,np.eye(D//2)).reshape(S,D,D)
        r=damp(V[None]@r@V.conj().transpose(0,2,1)[None],G[:,t])
        out[:,:,t]=np.einsum('csii,oi->cso',r,obs).real
    if check:
        print('trace err',abs(np.einsum('csii->cs',r)-1).max(),'min eig',np.linalg.eigvalsh(r).min(),'herm',abs(r-r.conj().swapaxes(-1,-2)).max())
    return out
def shots(F,seed): return F+np.random.default_rng(seed).normal(size=F.shape)*np.sqrt(np.clip(1-F**2,0,1)/SH)
def esn(u):
    o=[]
    for s in range(u.shape[0]):
        r=np.random.default_rng(500+s);A=r.uniform(-1,1,(15,15));A*=.9/abs(np.linalg.eigvals(A)).max();w=r.uniform(-1,1,15);b=r.uniform(-.5,.5,15)
        x=np.zeros(15);l=[]
        for t in range(T): x=np.tanh(A@x+w*(2*u[s,t]-1)+b);l.append(x)
        o.append(l)
    return np.array(o)
def narma(u,n=5):
    v=.2*u;y=np.zeros(T+1)
    for t in range(T):
        lo=max(0,t-n+1);y[t+1]=.3*y[t]+.05*y[t]*y[lo:t+1].sum()+1.5*v[lo]*v[t]+.1
    return y[1:]
def mg(seed):
    r=np.random.default_rng(seed);h=.1;d=170;n=(T+400)*30;x=list(1.2+.1*r.uniform(-1,1,d+1))
    for i in range(n):
        xd=x[-d-1];x.append(x[-1]+h*(.2*xd/(1+xd**10)-.1*x[-1]))
    x=np.array(x[::30])[-(T+20):];return (x-x.min())/(x.max()-x.min())
aug=lambda F:np.concatenate([F,np.ones(F.shape[:-1]+(1,))],-1)
def ridge(F,y):return solve(F.T@F+LAM*np.eye(F.shape[1]),F.T@y)
def nm(p,y):return float(np.sqrt(np.mean((p-y)**2)/np.var(y)))
def rls(F,y,w,P,ff,k):
    p=np.empty(len(y));w=w.copy();P=P.copy();cap=10*np.trace(P)
    for t in range(len(y)):
        x=F[t];p[t]=x@w
        if t%k==0:
            Px=P@x;g=Px/(ff+x@Px);w=w+g*(y[t]-p[t]);P=(P-np.outer(g,Px))/ff
            P=(P+P.T)/2;tr=np.trace(P)
            if tr>cap:P*=cap/tr
    return p
def periodic(F,y,Ftr,ytr,every,win=500):
    FF=np.r_[Ftr,F];Y=np.r_[ytr,y];n=len(ytr);p=np.empty(len(y));w=ridge(Ftr,ytr)
    for t in range(len(y)):
        if t and t%every==0:w=ridge(FF[n+t-win:n+t],Y[n+t-win:n+t])
        p[t]=F[t]@w
    return p
