import json,numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
Q='results/';f=json.load(open(Q+'synthetic_drift_results.json'));r=json.load(open(Q+'real_drift_results.json'))
plt.rcParams.update({'font.family':'sans-serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
G=[.05,.1,.15,.2,.25,.3,.4];fig,ax=plt.subplots(1,2,figsize=(5.9,2.6))
for a,(k,t) in zip(ax,[('narma5','(a) NARMA-5'),('mg','(b) Mackey-Glass')]):
    for key,c,m,l,ls in(('t','#1f5fbf','o','Transferred readout','-'),('m','#444444','s','Matched readout','--')):
        v=[f[f'{k}|c{g}'][key] for g in G];a.errorbar(G,np.mean(v,1),np.std(v,1,ddof=1),color=c,marker=m,ls=ls,ms=4,lw=1.4,capsize=2,label=l)
    a.axhline(1,color='#999',lw=.8,ls=':');a.set_title(t,loc='left',fontsize=9);a.set_xlabel('Damping rate during testing');a.set_ylim(0,6);a.set_xticks([.05,.1,.2,.3,.4])
ax[0].set_ylabel('NRMSE');ax[1].legend(frameon=False,fontsize=8);fig.tight_layout();fig.savefig('results/fig1.pdf')
fig,ax=plt.subplots(1,2,figsize=(5.9,2.6));w=7
for a,(k,t) in zip(ax,[('narma5','(a) NARMA-5'),('mg','(b) Mackey-Glass')]):
    for m,c,l,ls in(('static','#1f5fbf','Static readout','-'),('rls1','#c2570c','RLS-1','-.'),('nodrift','#444444','No drift (reference)','--')):
        y=np.median(np.array(r[k+'_daily'][m]),0);y=np.convolve(y,np.ones(w)/w,'valid');a.plot(np.arange(len(y))+1+w//2,y,color=c,ls=ls,lw=1.4,label=l)
    a.set_title(t,loc='left',fontsize=9);a.set_xlabel('Days after training');a.set_ylim(0,1.2)
ax[0].set_ylabel('NRMSE');ax[0].legend(frameon=False,fontsize=8,loc='lower left');fig.tight_layout();fig.savefig('results/fig2.pdf')
c=lambda v:f"${np.mean(v):.2f}\\pm{np.std(v,ddof=1):.2f}$"
rows=[('none','None')]+[(f'abrupt_{g}',f'Abrupt to {g:.2f}') for g in(.05,.1,.15,.25,.3,.4)]+[(f'gradual_{g}',f'Gradual to {g:.2f}') for g in(.05,.4)]+[('periodic_2000','Periodic, 2000'),('periodic_500','Periodic, 500'),('periodic_100','Periodic, 100')]
for k in('narma5','mg'):
    open(f'results/tab_{k}.tex','w').write('\n'.join(n+' & '+' & '.join(c(f[k+'|'+s][m]) for m in('static','calib','offset','rls1','rls10','per500'))+r' \\' for s,n in rows)+'\n')
open('results/tab_real.tex','w').write('\n'.join(n+' & '+c(r['narma5'][m])+' & '+c(r['mg'][m])+r' \\' for m,n in(('nodrift','No drift (reference)'),('static','Static'),('calib','Varied-damping training'),('offset','Offset correction'),('rls1','RLS-1'),('rls10','RLS-10'),('per500','Periodic retraining, every 5 days')))+'\n')
