"""Run from publication/ with Python, numpy and matplotlib. SVGs are shared with the site."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

root = Path('../results')
blue, teal, red = '#3855bc', '#008471', '#cb472c'
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor':'#8993a4','axes.axisbelow':True,'svg.hashsalt':'llmds'})

def save(name):
    plt.savefig(name+'.svg', bbox_inches='tight', pad_inches=.04, metadata={'Date':None})
    plt.close()

def llm(model, cond, seed, folder='eval', details=''):
    return json.loads((root/'llm/paired'/folder/model/f'{cond}_s{seed}{details}.json').read_text())

fig, ax = plt.subplots(figsize=(4.1,2.36))
x = np.array([0,.25,.4,.6,.8,1.])
y = np.array([[[json.loads((root/f'synthetic/A3pw/scratch_{"sys_local" if r else "none"}_r{r}_s{s}/metrics.json').read_text())['summary']['id_'+key] for s in range(3)] for r in x] for key in ['correct','process_valid','sys_adopt']])*100
ax.axvspan(.4,.6,color='#eef0f6')
for v,c,m,title in zip(y,[blue,teal,red],'os^',['Answer','Valid trace','+1 adoption']):
    ax.errorbar(x,v.mean(1),yerr=v.std(1),fmt=m+'-',color=c,label=title,ms=4,capsize=2,lw=1.5,elinewidth=.8)
ax.set(xticks=x, xlabel='Fraction of traces selected for corruption',ylabel='Rate (%)',ylim=(-5,110))
ax.grid(axis='y',alpha=.3);ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=3,frameon=False,columnspacing=1)
save('dose')
fig,ax=plt.subplots(figsize=(4.1,2.25))
for i,(model,cond) in enumerate([('1.5B','short_E'),('1.5B','short'),('0.5B','short_E_mask'),('0.5B','short_E'),('0.5B','short')]):
    rec=[llm(model,cond,s)['recovery'] for s in range(3)]
    vals=[np.mean([r[k]['acc'] for r in rec])*100 for k in ['clean','error']]
    ax.plot(vals,[i,i],color='#c6cfde',lw=3)
    for a,(v,c,t) in enumerate(zip(vals,[blue,red],['Clean prefix','Wrong prefix'])):
        ax.scatter(v,i,color=c,marker=['o','D'][a],label=t if not i else None,zorder=3,s=20)
        ax.text(v+(3 if not a else -3),i,f'{v:.1f}',va='center',ha='left' if not a else 'right',fontsize=7)
ax.set(yticks=range(5),yticklabels=['1.5B  Repair','1.5B  Short','0.5B  Mask','0.5B  Repair','0.5B  Short'],xlabel='Correct final answer (%)',xlim=(-10,102),ylim=(-.5,4.5),xticks=range(0,101,20))
ax.axhline(1.5,color='#c6cfde',ls=':');ax.legend(ncol=2,frameon=False,loc='lower center',bbox_to_anchor=(.5,1));save('repair')
fig, axes=plt.subplots(1,2,figsize=(4.3,2.05),sharey=True)
for ax,m in zip(axes,['0.5B','1.5B']):
    for i,(c,color) in enumerate(zip(['short','long','key_prog'],[teal,blue,red])):
        for j,folder in enumerate(['eval','eval_t12k']):
            rows=[r for s in range(2) for r in llm(m,c,s,folder,'_details')['gsm8k_test']]
            score=np.mean([r['truncated'] for r in rows])*100
            ax.bar(i+.36*j,score,width=.33,color=color,alpha=.38 if j==0 else 1)
            ax.text(i+.36*j,score+3,f'{score:.0f}',ha='center',fontsize=6.5)
    ax.set(xticks=np.arange(3)+.18,xticklabels=['Short','Long','Top'],title=m,ylim=(0,102));ax.grid(axis='y',alpha=.25)
axes[0].set_ylabel('Truncation (%)');save('budget')
