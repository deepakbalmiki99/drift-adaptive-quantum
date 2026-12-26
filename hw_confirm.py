from hw_sweep import *
med=[np.median(np.array([x[0,:,0] for x in cases[b*20:b*20+20]])) for b in range(3)]
Win,js,inq,gam,sh=4,.4,(0,2,4),.35,1000;ntr,nte=120,60
hold=[(i//20,cases[i]) for i in range(1,60,2)];res=collections.defaultdict(list)
def nar(u):
    v=.5*u;y=np.zeros(len(u)+1)
    for m in range(1,len(u)):y[m+1]=.4*y[m]+.4*y[m]*y[m-1]+.6*v[m]**3+.1
    return y
for b,dtm in enumerate(med):
    dt=-np.log(1-gam)*dtm;print('backend',b,f'delay {dt:.0f} us, one session {180*sh*(Win*(dt+.5)+255)/1e6+2:.0f} s')
for c,(b,x) in enumerate(hold):
    rg=np.random.default_rng(900+c);dt=-np.log(1-gam)*med[b];U=layerU(500+c,js);n=ntr+nte;u=np.random.default_rng(b).uniform(0,1,n+Win+3);full=u[4:]
    F={k:session(full,Win,x[d],dt,U,sh,rg,inq) for k,d in(('train',0),('repeat',0),('+1',1),('+7',2),('+28',3))}
    t=np.arange(n)+Win-1+4;y=nar(u)[t+1];w=ridge(F['train'][:ntr],y[:ntr])
    for k,f in F.items():
        old=f[ntr:]@w;off=old+np.mean(y[:ntr][-60:]-f[:ntr][-60:]@w)      # offset from 60 same-day labelled circuits
        res[k].append((b,nm(old,y[ntr:]),nm(f[ntr:]@ridge(f[:ntr],y[:ntr]),y[ntr:]),nm(off,y[ntr:])))
for k,v in res.items():
    v=np.array(v);print(f"{k:7s} old {np.mean(v[:,1]):.2f} (median {np.median(v[:,1]):.2f}) refit {np.mean(v[:,2]):.2f} offset {np.mean(v[:,3]):.2f} | old worse than refit per 10 chains:",[int((v[v[:,0]==b,1]>v[v[:,0]==b,2]).sum()) for b in range(3)],'offset better than old',[int((v[v[:,0]==b,3]<v[v[:,0]==b,1]).sum()) for b in range(3)])
