"""Additional analyses. Run from publication/ after figures.py, without GPU."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
root=Path('../results')
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8993a4','axes.axisbelow':True,'svg.hashsalt':'audit'})
colors=['#3855bc','#008471','#cb472c','#70418c']
def save(name):
    plt.savefig(name+'.svg',bbox_inches='tight',pad_inches=.04,metadata={'Date':None});plt.close()
def rows(m,c,s,extra=False):
    path=root/'llm/paired'/('eval_t12k' if extra else 'eval')/m/f'{c}_s{s}_details.json'
    return {r['id']:r for r in json.loads(path.read_text())['gsm8k_test']}
def stack(m,c,n=3,extra=False):
    return {(s,k):r for s in range(n) for k,r in rows(m,c,s,extra).items()}
fig,axes=plt.subplots(1,2,figsize=(4.5,2.45),sharey=True)
for ax,m in zip(axes,['0.5B','1.5B']):
    for i,c in enumerate(['short','long','key_prog','short_E']):
        r=stack(m,c);scores=[100*np.mean([v['correct'] for (s,k),v in r.items() if s==j]) for j in range(3)]
        ax.plot(range(3),scores,'o-',ms=4,color=colors[i],label=['Short','Long','Top','Repair'][i]);print(m,c,'scores',np.round(scores,1))
        if c in ['short','long','key_prog']:
            a=stack(m,c,2);b=stack(m,c,2,True);assert a.keys()==b.keys()
            print('flip gain loss, trunc to end, correct among rescued, end to trunc, both truncated:',sum(not a[k]['correct'] and b[k]['correct'] for k in a),sum(a[k]['correct'] and not b[k]['correct'] for k in a),sum(a[k]['truncated'] and not b[k]['truncated'] for k in a),sum(a[k]['truncated'] and not b[k]['truncated'] and b[k]['correct'] for k in a),sum(not a[k]['truncated'] and b[k]['truncated'] for k in a),sum(a[k]['truncated'] and b[k]['truncated'] for k in a))
    ax.set(title=m,xticks=range(3),xlabel='Training seed',ylim=(0,80),xlim=(-.25,2.25));ax.grid(axis='y',alpha=.25)
axes[0].set_ylabel('GSM8K accuracy (%)');fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.985),ncol=4,frameon=False,columnspacing=.8);save('seeds')
fig,ax=plt.subplots(figsize=(4,2.32))
for i,c in enumerate(['O','short','long','vout','vproc','rand_r1','sys_r05','sys_r1']):
    v=list(stack('0.5B',c).values());eq=[r for r in v if r['n_eq']]; mul=[r for r in v if r['n_mul']];print(c,len(eq),len(mul),*[round(100*np.mean(a),1) if a else '-' for a in [[r['process_valid'] for r in eq],[r['correct'] for r in eq]]],sum(r['n_mul_plus1'] for r in mul),sum(r['n_mul'] for r in mul))
    print('correct / with bad equation / with shifted product / with equation',*[sum(1 for r in v if r['correct'] and (not flag or r[flag]>0)) for flag in [None,'n_bad_eq','n_mul_plus1','n_eq']])
    if i>=3:
        for j,rs in enumerate([eq,mul]):ax.barh(7-i+.34*j,100*len(rs)/len(v),height=.32,label=['Equation','Multiplication'][j] if i==3 else None,color=colors[j])
ax.set(yticks=np.arange(5)+.17,yticklabels=['Full bias','Half bias','Random edit','Checked','Answer filter'],xlim=(0,100),xlabel='Outputs with at least one match (%)');ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=2,frameon=False);ax.grid(axis='x',alpha=.25);save('coverage')
fig,ax=plt.subplots(figsize=(4.1,2.5))
for i,c in enumerate(['K','E','E_mask']):
    for s in range(2):
        d=json.loads((root/f'synthetic/A1L/{c}_s{s}/metrics.json').read_text());curve=d['curve'];ax.plot([r['step']/1000 for r in curve],[100*r['id_correct'] for r in curve],color=colors[i],ls=['-','--'][s],marker='o',ms=2,label=['Key','Repair','Mask'][i] if s==0 else None);print(c,s,[round(r['id_correct']*100,1) for r in curve])
ax.set(xlabel='Optimizer updates (thousands)',ylabel='ID accuracy (%)',ylim=(0,104));ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=3,frameon=False);ax.grid(alpha=.25);save('curves')
fig,axes=plt.subplots(1,2,figsize=(4.6,2.2),sharey=True)
for ax,prior in zip(axes,['scratch','skilled']):
    for j,exp in enumerate(['A3','A3pw']):
        for s in range([4,3][j]):
            x=[.25,.4,.6,.8,1.];v=[100*json.loads((root/f'synthetic/{exp}/{prior}_sys_local_r{r}_s{s}/metrics.json').read_text())['summary']['id_sys_adopt'] for r in x];ax.plot(x,v,'o-',lw=1.1,alpha=.7,color=colors[j],ms=3,label=['F','F-PW'][j] if not s else None)
    ax.set(xticks=[.25,.4,.6,.8,1],title=['Scratch','Warm start'][prior=='skilled'],xlabel='Assigned fraction');ax.grid(alpha=.2)
axes[0].set_ylabel('+1 adoption (%)');fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.97),ncol=2,frameon=False);save('prior')
fig,ax=plt.subplots(figsize=(4.2,2.35))
ax.axvspan(8.5,12.4,color='#f1f3fb');ax.axvline(8.5,color='#777',lw=.8,ls=':')
for i,c in enumerate(['K','E','E_mask']):
    a=[json.loads((root/f'synthetic/A1L/{c}_s{s}/metrics.json').read_text())['per_split'] for s in range(2)]
    x=range(2,13); y=np.array([[r[f'{"id" if k<=8 else "ood_depth"}/{k}']['correct']*100 for k in x] for r in a]);ax.plot(x,y.mean(0),color=colors[i],marker='os^'[i],ms=4,label=['Key','Repair','Mask'][i]);ax.fill_between(x,y.min(0),y.max(0),alpha=.13,color=colors[i]);print(c,y.mean(0))
ax.set(xlabel='Dependency depth',ylabel='Answer accuracy (%)',xticks=list(x),xlim=(1.7,12.4),ylim=(0,106));ax.legend(loc='lower left',frameon=False);ax.grid(axis='y',alpha=.25);save('depth')
fig,axes=plt.subplots(1,2,figsize=(4.6,2.35),sharey=True)
for ax,m in zip(axes,['0.5B','1.5B']):
    for i,c in enumerate(['short','long','key_prog','short_E']):
        counts=[]
        for ds in ['gsm8k_test','svamp','math500']:
            v=[{r['id']:int(r['correct']) for r in json.loads((root/f'llm/paired/eval/{m}/{c}_s{s}_details.json').read_text())[ds]} for s in range(3)]
            k=np.bincount([sum(r[t] for r in v) for t in v[0]],minlength=4);counts.append(100*sum(k[1:3])/sum(k));print(m,c,ds,k)
        ax.plot(range(3),counts,color=colors[i],marker='os^D'[i],ms=4,label=['Short','Long','Top','Repair'][i])
    ax.set(xticks=range(3),xticklabels=['GSM','SVAMP','MATH'],title=m,ylim=(0,65));ax.grid(axis='y',alpha=.25)
axes[0].set_ylabel('Seed disagreement (%)');fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.98),ncol=4,frameon=False,columnspacing=.7);save('disagree')
