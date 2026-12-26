"""Quantum reservoirs driven by recorded IBM T1 histories.
Usage: python 2_run_real_drift.py train-00000-of-00001.parquet
Data: huggingface.co/datasets/phanerozoic/qiskit-calibration-drift (CC-BY-4.0)"""
import sys,json,collections,time,os
import drift_adaptive_qrc_library as L
from drift_adaptive_qrc_library import *
root=sys.argv[1];t0=time.time()
STEP=100;R0=10;TUNED={'narma5':(.995,.2,0),'mg':(.99,.1,4)}   # tuning carried over unchanged from the synthetic study
import pyarrow.parquet as pq,pandas as pd
START,END='2026-02-01','2026-12-14'      # first and last day covered by all three processors
BK=('ibm_fez','ibm_kingston','ibm_marrakesh')
d=pq.read_table(root,columns=['backend','qubit_a','value','calibrated_time'],filters=[('property','=','T1'),('backend','in',BK)]).to_pandas()
# the file mixes units under the label "us": rows below 0.01 are in seconds
d['T1']=np.where(d.value<.01,d.value*1e6,d.value);d['day']=d.calibrated_time.dt.tz_convert('UTC').dt.tz_localize(None).dt.floor('D')
print('records',len(d),'stored in seconds',int((d.value<.01).sum()),'exactly 1.0 us',int((d.T1==1).sum()))
cal=pd.date_range(START,END);raw={}
for bk in BK:
    x=d[d.backend==bk].sort_values('calibrated_time').groupby(['day','qubit_a']).T1.last().unstack()
    raw[bk]=x.reindex(x.index.union(cal)).ffill().reindex(index=cal,columns=range(156)).to_numpy(copy=True)
cz=pq.read_table(root,columns=['backend','qubit_a','qubit_b'],filters=[('property','=','cz_gate_length'),('backend','in',BK)]).to_pandas().dropna().drop_duplicates()
adj=collections.defaultdict(lambda:collections.defaultdict(set))
for r in cz.itertuples():a_,b_=int(r.qubit_a),int(r.qubit_b);adj[r.backend][a_].add(b_);adj[r.backend][b_].add(a_)
rng=np.random.default_rng(2026);chains=[];hist=[]
for bk in sorted(raw):
    A=raw[bk]
    ok={q for q in range(156) if not np.isnan(A[0,q]) and (np.diff(A[:,q])!=0).sum()>=100};used=set();n=0;tries=0
    while n<R0 and tries<10000:
        tries+=1;free=sorted(ok-used);p=[int(rng.choice(free))]
        while len(p)<5:
            nb=sorted((adj[bk][p[-1]]&ok)-used-set(p))
            if not nb:break
            p.append(int(rng.choice(nb)))
        if len(p)==5:used|=set(p);chains.append((bk,p));hist.append(A[:,p]);n+=1
    print(bk,'days',len(A),'usable qubits',len(ok),'chains',n)
ND=min(map(len,hist));H=np.array([h[:ND] for h in hist]);C=len(H)  # C,days,5
def solve_dt(T1):   # step length so that the mean damping rate at training is 0.20
    lo,hi=0,1e4
    for _ in range(80):
        m=(lo+hi)/2
        if np.mean(1-np.exp(-m/T1))<.2:lo=m
        else:hi=m
    return m
dts=np.array([solve_dt(h[0]) for h in H]);GQ=1-np.exp(-dts[:,None,None]/H)   # C,days,5
print('days used',ND,'step length us',dts.min().round(1),np.median(dts).round(1),dts.max().round(1),'damping q01/50/99',np.quantile(GQ,[.01,.5,.99]).round(3),'training rates',GQ[:,0].min().round(3),GQ[:,0].max().round(3))
def dampq(r,g):  # r S,D,D ; g S,5
    S=len(r)
    for q in range(N):
        a=2**q;b=2**(N-1-q);x=r.reshape(S,a,2,b,a,2,b);y=np.empty_like(x);h=g[:,q][:,None,None,None,None];s=np.sqrt(1-h)
        y[:,:,0,:,:,0]=x[:,:,0,:,:,0]+h*x[:,:,1,:,:,1];y[:,:,1,:,:,1]=(1-h)*x[:,:,1,:,:,1]
        y[:,:,0,:,:,1]=s*x[:,:,0,:,:,1];y[:,:,1,:,:,0]=s*x[:,:,1,:,:,0];r=y.reshape(S,D,D)
    return r
Us=np.array([U(3000+c) for c in range(C)])
def runq(u,gfun,rep=1):
    V0=np.repeat(Us,rep,0);S=len(u);r=np.zeros((S,D,D),complex);r[:,0,0]=1;out=np.empty((S,u.shape[1],15))
    for t in range(u.shape[1]):
        th=np.pi*u[:,t]/2;c,s=np.cos(th),np.sin(th);R=np.zeros((S,2,2));R[:,0,0]=c;R[:,1,1]=c;R[:,0,1]=-s;R[:,1,0]=s
        V=V0@np.einsum('sij,kl->sikjl',R,np.eye(D//2)).reshape(S,D,D)
        r=dampq(V@r@V.conj().transpose(0,2,1),gfun(t));out[:,t]=np.einsum('sii,oi->so',r,obs).real
    assert abs(np.einsum('sii->s',r)-1).max()<1e-8
    return out
# consistency check: equal per-qubit rates must reproduce the single-rate simulator
z=np.random.default_rng(1).uniform(size=(C,30));tmp=L.U
o1=runq(z,lambda t:np.full((C,5),.2));L.U=lambda s:Us[s-100];o2=L.run(z,np.full((1,30),.2))[0];L.U=tmp;print('simulator check max diff',abs(o1-o2).max())
TL=ND*STEP-STEP;TT=W+TR+TL;L.T=TT;a=slice(W,W+TR);b=slice(W+TR,TT)
ur=np.array([np.random.default_rng(4000+c).uniform(0,1,TT) for c in range(C)]);M=np.array([mg(5000+c) for c in range(C)])
lo=M[:,:W+TR].min(1,keepdims=True);hi=M[:,:W+TR].max(1,keepdims=True);M=(M-lo)/(hi-lo)
tasks={'narma5':(ur,np.array([narma(x) for x in ur])),'mg':(M[:,:TT],M[:,5:TT+5])}
def dayidx(t):return 0 if t<W+TR else 1+(t-W-TR)//STEP
cg=np.random.default_rng(77).uniform(.05,.4,((W+TR)//50+1,C,5))
def rls_(F,Y,w,P,ff,k,q):
    p=np.empty(len(Y));w=w.copy();P=P.copy();cap=10*np.trace(P)
    for t in range(len(Y)):
        p[t]=F[t]@w
        if t%k==0 and t>=q:
            x=F[t-q];Px=P@x;g=Px/(ff+x@Px);w=w+g*(Y[t-q]-x@w);P=(P-np.outer(g,Px))/ff;P=(P+P.T)/2;tr=np.trace(P)
            if tr>cap:P*=cap/tr
    return p
def off_(p0,Y,mu,q):
    p=np.empty(len(Y));e=0
    for t in range(len(Y)):
        p[t]=p0[t]+e
        if t>=q:e+=mu*(Y[t-q]-p[t-q])
    return p
def per_(F,y,q,every):
    n=W+TR;p=np.empty(TL);w=ridge(F[a],y[a])
    for t in range(TL):
        if t and t%every==0:e=n+t-q;w=ridge(F[e-500:e],y[e-500:e])
        p[t]=F[n+t]@w
    return p
CK=[d for d in(1,7,30,60,120,180,240,ND-1)];O=dict(chains=[(k,p) for k,p in chains],days=ND)
for tk,(u,Y) in tasks.items():
    ff,mu,q=TUNED[tk];F=aug(shots(runq(u,lambda t:GQ[:,dayidx(t)]),11));Fc=aug(shots(runq(u[:,:W+TR],lambda t:cg[t//50]),12));Fn=aug(shots(runq(u,lambda t:GQ[:,0]),13));print(tk,'sim',round(time.time()-t0),flush=True)
    res=collections.defaultdict(list);daily=collections.defaultdict(list)
    for c in range(C):
        f=F[c];y=Y[c];yb=y[b];w=ridge(f[a],y[a]);P=np.linalg.inv(f[a].T@f[a]+LAM*np.eye(16))*TR*(1-ff)
        pr=dict(static=f[b]@w,calib=f[b]@ridge(Fc[c][a],y[a]),offset=off_(f[b]@w,yb,mu,q),rls1=rls_(f[b],yb,w,P,ff,1,q),rls10=rls_(f[b],yb,w,P,ff,10,q),per500=per_(f,y,q,500),nodrift=Fn[c][b]@ridge(Fn[c][a],y[a]))
        for m,p in pr.items():
            res[m].append(nm(p,yb));daily[m].append(np.sqrt(np.mean((p-yb).reshape(ND-1,STEP)**2,1)/np.var(yb)).tolist())
    O[tk]=dict(res);O[tk+'_daily']=dict(daily);x=lambda A,B:sum(i<j for i,j in zip(res[A],res[B]))
    print(tk,'|',' '.join(f"{m} {np.mean(v):.2f}±{np.std(v,ddof=1):.2f}(max {max(v):.2f})" for m,v in res.items()))
    print('  wins/30: rls1<static',x('rls1','static'),'offset<static',x('offset','static'),'rls1<offset',x('rls1','offset'),'rls1<per500',x('rls1','per500'),'rls10<per500',x('rls10','per500'),'rls1<calib',x('rls1','calib'),'rls10<static',x('rls10','static'),'calib<static',x('calib','static'))
    for bk in sorted(raw):
        ix=[i for i,(k,_) in enumerate(chains) if k==bk];print('  ',bk,{m:round(float(np.mean([v[i] for i in ix])),2) for m,v in res.items()})
    DS=np.array(daily['static']);DN=np.array(daily['nodrift']);print('  static median-over-chains by day 1,2,7,30,180,last',np.median(DS,0)[[0,1,6,29,179,ND-2]].round(2),'nodrift',np.median(DN,0)[[0,1,6,29,179,ND-2]].round(2))
    # matched vs transferred: fresh constant-rate runs at each checkpoint day
    n=W+TR+1000;uu=np.repeat(u[:,:n],len(CK),0);gg=np.array([GQ[c,d] for c in range(C) for d in CK]);X=aug(shots(runq(uu,lambda t:gg,len(CK)),14)).reshape(C,len(CK),n,16);te=slice(W+TR,n);ck={}
    for j,d in enumerate(CK):
        mt=[nm(X[c,j][te]@ridge(X[c,j][a],Y[c][a]),Y[c][te]) for c in range(C)];tr=[nm(X[c,j][te]@ridge(F[c][a],Y[c][a]),Y[c][te]) for c in range(C)];ck[d]=dict(matched=mt,transfer=tr)
        print('  day',d,f"matched {np.mean(mt):.2f}±{np.std(mt,ddof=1):.2f} transferred {np.mean(tr):.2f}±{np.std(tr,ddof=1):.2f} median {np.median(tr):.2f}",flush=True)
    O[tk+'_check']=ck
rat=H/H[:,:1];print('T1 ratio to training day: q05/50/95',np.quantile(rat[:,1:],[.05,.5,.95]).round(2));O['gamma']=GQ.tolist()
json.dump(O,open('results/real_drift_results.json','w'),default=float);print('done',round(time.time()-t0))
