from drift_adaptive_qrc_library import *
import json,time
t0=time.time();tt=np.arange(TE);sched=lambda f:np.r_[np.full(W+TR,G0),f]
S={'none':sched(np.full(TE,G0))}
for g in (.05,.1,.15,.25,.3,.4):S[f'abrupt_{g}']=sched(np.where(tt<500,G0,g))
for g in (.05,.4):S[f'gradual_{g}']=sched(G0+(g-G0)*tt/(TE-1))
for p in (2000,500,100):S[f'periodic_{p}']=sched(G0+.15*np.sin(2*np.pi*tt/p))
names=list(S);nc=len(names)
cal=np.repeat(np.random.default_rng(77).uniform(.05,.4,T//50+1),50)[:T]
gs=[.01,.05,.1,.15,.2,.25,.3,.4,.6];ref=gs.index(.2)
G=np.vstack([[S[k] for k in names],cal[None],[np.full(T,g) for g in gs]])
a=slice(W,W+TR);b=slice(W+TR,T)
ur=np.array([np.random.default_rng(s).uniform(0,1,T) for s in range(SE)])
M=np.array([mg(900+s) for s in range(SE)])
lo=M[:,:W+TR].min(1,keepdims=True);hi=M[:,:W+TR].max(1,keepdims=True);M=(M-lo)/(hi-lo)  # scaling from training segment only
# lag q: target of step t becomes known only q steps later (horizon-1)
tasks={'narma5':(ur,np.array([narma(u) for u in ur]),0),'mg':(M[:,:T],M[:,5:T+5],4)}
def rlsd(F,y,w,P,ff,k,q):
    p=np.empty(TE);w=w.copy();P=P.copy();cap=10*np.trace(P)
    for t in range(TE):
        p[t]=F[t]@w
        if t%k==0 and t>=q:
            x=F[t-q];Px=P@x;g=Px/(ff+x@Px);w=w+g*(y[t-q]-x@w);P=(P-np.outer(g,Px))/ff;P=(P+P.T)/2;tr=np.trace(P)
            if tr>cap:P*=cap/tr
    return p
def biasd(p0,y,mu,q):
    p=np.empty(TE);e=0
    for t in range(TE):
        p[t]=p0[t]+e
        if t>=q:e+=mu*(y[t-q]-p[t-q])
    return p
def perd(F,y,q,every=500,win=500):
    n=W+TR;p=np.empty(TE);w=ridge(F[a],y[a])
    for t in range(TE):
        if t and t%every==0:e=n+t-q;w=ridge(F[e-win:e],y[e-win:e])
        p[t]=F[n+t]@w
    return p
O={}
for tk,(u,Y,q) in tasks.items():
    F=aug(shots(run(u,G,True),7));E=aug(esn(u));print(tk,time.time()-t0,flush=True)
    def rr(c,s,ff,k):
        f=F[c,s];w=ridge(f[a],Y[s][a]);P=np.linalg.inv(f[a].T@f[a]+LAM*np.eye(16))*TR*(1-ff);return rlsd(f[b],Y[s][b],w,P,ff,k,q)
    v={f:np.mean([nm(rr(c,0,f,1),Y[0,b]) for c in range(nc)]) for f in(.98,.99,.995,.998,.999)};ff=min(v,key=v.get)
    p0=lambda c,s:F[c,s][b]@ridge(F[c,s][a],Y[s][a])
    vm={m:np.mean([nm(biasd(p0(c,0),Y[0,b],m,q),Y[0,b]) for c in range(nc)]) for m in(.01,.02,.05,.1,.2)};mu=min(vm,key=vm.get)
    O[tk+'|tune']=dict(ff=ff,mu=mu,v=v,vm=vm);print('tune',ff,mu,v,vm)
    for c,n in enumerate(names):
        r={m:[] for m in('static','offset','rls1','rls10','rls50','per500','calib')}
        for s in range(1,SE):
            yb=Y[s][b];z=p0(c,s);P=dict(static=z,offset=biasd(z,yb,mu,q),per500=perd(F[c,s],Y[s],q),calib=F[c,s][b]@ridge(F[nc,s][a],Y[s][a]))
            for k in(1,10,50):P[f'rls{k}']=rr(c,s,ff,k)
            for m in P:r[m].append(nm(P[m],yb))
        O[tk+'|'+n]=r;x=lambda A,B:sum(i<j for i,j in zip(r[A],r[B]))
        print(tk,n,' '.join(f"{m} {np.mean(z):.2f}±{np.std(z,ddof=1):.2f}" for m,z in r.items()),'| wins r1<off',x('rls1','offset'),'r1<per',x('rls1','per500'),'r1<cal',x('rls1','calib'),'r10<per',x('rls10','per500'),'r1<stat',x('rls1','static'),flush=True)
    es=[nm(E[s][b]@ridge(E[s][a],Y[s][a]),Y[s][b]) for s in range(1,SE)];O[tk+'|esn']=es;print('esn',np.mean(es),np.std(es,ddof=1))
    pr=[nm(u[s][b] if tk=='mg' else np.r_[0,Y[s][:-1]][b],Y[s][b]) for s in range(1,SE)];print('persist',np.mean(pr))
    for i,g in enumerate(gs):
        f=lambda src,s:nm(F[nc+1+i,s][b]@ridge(F[nc+1+src,s][a],Y[s][a]),Y[s][b])
        A=[f(i,s) for s in range(1,SE)];B=[f(ref,s) for s in range(1,SE)];O[f'{tk}|c{g}']=dict(m=A,t=B)
        print('const',g,f"matched {np.mean(A):.3f}±{np.std(A,ddof=1):.3f} transfer {np.mean(B):.3f}±{np.std(B,ddof=1):.3f}")
    if tk=='narma5':
        ys=[[np.r_[np.zeros(d),ur[s][:T-d]] for d in range(21)] for s in range(SE)]
        r2=lambda A,B,y:max(0,1-np.mean((B[b]@ridge(A[a],y[a])-y[b])**2)/np.var(y[b]))
        for i,g in enumerate(gs):
            X=[sum(r2(F[nc+1+i,s],F[nc+1+i,s],y) for y in ys[s]) for s in range(1,SE)];Z_=[sum(r2(F[nc+1+ref,s],F[nc+1+i,s],y) for y in ys[s]) for s in range(1,SE)]
            O[f'mc{g}']=dict(m=X,t=Z_);print('MC',g,f"{np.mean(X):.2f}±{np.std(X,ddof=1):.2f} {np.mean(Z_):.2f}±{np.std(Z_,ddof=1):.2f}")
        X=[sum(r2(E[s],E[s],y) for y in ys[s]) for s in range(1,SE)];print('MC esn',np.mean(X),np.std(X,ddof=1))
json.dump(O,open('results/synthetic_drift_results.json','w'),default=float);print('done',time.time()-t0)
