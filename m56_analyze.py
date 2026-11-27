"""Validate archived predictions and generate paper-ready tables/plots."""
import argparse, json, math
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import binomtest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
FORMATS=['edge_list','adjacency','natural','compact']
LABELS=['Edge list','Adjacency','Natural language','Compact']
COLORS=['#7892B1','#4477AA','#BBA6DB','#008B83']
def validate(d,keys,n):
    assert len(d)==n and not d.duplicated(keys).any()
    assert d.groupby('question_id').truth.nunique().max()==1
    assert d.truth.isin(['yes','no']).all()
    assert d.prediction.isin(['yes','no','invalid']).all()
    d=d.copy();d['correct']=d.truth==d.prediction
    return d
def paired(d,a,b,cond='encoding'):
    z=d.pivot(index='question_id',columns=cond,values='correct')
    a_only=int((z[a]&~z[b]).sum());b_only=int((z[b]&~z[a]).sum())
    return {'a':a,'b':b,'a_only':a_only,'b_only':b_only,'p_exact':float(binomtest(a_only,a_only+b_only).pvalue) if a_only+b_only else 1.0}
def analyze(root, results_dir=None, figures_dir=None):
    out=results_dir or root/'results/m56';fig=figures_dir or root/'figures/m56';fig.mkdir(parents=True,exist_ok=True)
    m4=validate(pd.read_csv(root/'results/m34/llm_predictions.csv'),['question_id','encoding'],96)
    m5=validate(pd.read_csv(out/'llm_predictions.csv'),['question_id','encoding','style'],256)
    assert (m5.groupby(['style','encoding','truth']).size()==16).all()
    assert (m5.groupby(['style','encoding','family','n']).size()==8).all()
    def table(d,keys):
        return d.groupby(keys).agg(n=('correct','size'),correct=('correct','sum'),accuracy=('correct','mean'),tokens=('prompt_tokens','mean'),yes_rate=('prediction',lambda x:(x=='yes').mean()),invalid=('prediction',lambda x:(x=='invalid').sum())).reset_index()
    t4=table(m4,['encoding']); t5=table(m5,['style','encoding'])
    q4=table(m4,['encoding','truth']); q5=table(m5,['style','encoding','truth'])
    t4.to_csv(out/'m4_reanalysis.csv',index=False);q4.to_csv(out/'m4_by_truth.csv',index=False)
    # Fixed rule: compact for undirected, adjacency for directed (pre-specified by redundancy argument).
    adaptive=m5[((m5.family.str.startswith('Facebook'))&(m5.encoding=='compact'))|((m5.family.str.startswith('Email'))&(m5.encoding=='adjacency'))].copy()
    adaptive['encoding']='adaptive'
    combined=pd.concat([m5,adaptive]);tc=table(combined,['style','encoding']);tc.to_csv(out/'final_comparison.csv',index=False)
    pairs=[dict(iteration='M4',style='original',**paired(m4,'compact','adjacency'))]
    for style,s in m5.groupby('style'):
        pairs.append(dict(iteration='M5',style=style,**paired(s,'compact','adjacency')))
        pairs.append(dict(iteration='M5',style=style,**paired(combined[combined['style']==style],'adaptive','adjacency')))
    for enc,s in m5.groupby('encoding'):
        pairs.append(dict(iteration='M5',style=enc,**paired(s,'verify','neutral',cond='style')))
    pd.DataFrame(pairs).to_csv(out/'paired_tests.csv',index=False)
    c=pd.read_csv(out/'snap_encoding_costs.csv');s=pd.read_csv(out/'synthetic_costs.csv');assert len(c)==32 and len(s)==240 and c.roundtrip.all() and s.roundtrip.all()
    colors=COLORS;plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#23354A','text.color':'#23354A','xtick.color':'#23354A','ytick.color':'#23354A','figure.facecolor':'white','axes.facecolor':'white'})
    def plot(name,fn):
        f,ax=plt.subplots(figsize=(8.8,4.2),layout='constrained');fn(ax);f.savefig(fig/f'{name}.png',dpi=170);plt.close(f)
    def initial(ax):
        w=t4.set_index('encoding').loc[FORMATS];bars=ax.bar(LABELS,w.accuracy*100,color=colors);ax.set_ylim(0,100);ax.axhline(50,ls='--',color='#888',lw=1);ax.bar_label(bars,labels=[f'{v}/24' for v in w.correct],padding=3);ax.set_ylabel('Correct answers (%)')
    plot('m4_accuracy',initial)
    def bar_pair(ax,metric,label,percent=False):
        z=t5.pivot(index='encoding',columns='style',values=metric).loc[FORMATS];x=np.arange(4)
        for i,(style,color) in enumerate([('neutral','#4477AA'),('verify','#008B83')]):
            vals=z[style]*(100 if percent else 1);bb=ax.bar(x+(.32*i-.16),vals,.32,label=style.title(),color=color);ax.bar_label(bb,fmt='%.0f',padding=2,fontsize=10)
        ax.set_xticks(x,LABELS);ax.set_ylabel(label);ax.legend(frameon=False,loc='upper right')
        if percent:ax.set_ylim(0,110);ax.axhline(50,ls='--',lw=1,c='#999')
        else:ax.set_ylim(0,max(z.max())*1.25)
    plot('m5_accuracy',lambda ax:bar_pair(ax,'accuracy','Correct answers (%)',True))
    plot('m5_tokens',lambda ax:bar_pair(ax,'tokens','Mean prompt tokens'))
    def syn(ax):
        pivot=s.groupby(['family','encoding']).bytes.mean().unstack();x=np.arange(len(pivot));a=pivot.adjacency;cp=pivot.compact
        ax.bar(x-.18,a,.36,label='Adjacency',color='#4477AA');ax.bar(x+.18,cp,.36,label='Compact',color='#008B83');ax.set_xticks(x,pivot.index);ax.set_ylabel('Mean UTF-8 bytes');ax.legend(frameon=False)
    plot('synthetic_cost',syn)
    def direction(ax):
        t=c.groupby(['family','encoding']).bytes.mean().unstack();x=np.arange(len(t));a=t.adjacency;cp=t.compact
        for i,(v,label,color) in enumerate([(a,'Adjacency','#4477AA'),(cp,'Compact','#008B83')]):
            bb=ax.bar(x+(i-.5)*.34,v,.34,label=label,color=color);ax.bar_label(bb,fmt='%.0f',padding=3)
        ax.set_xticks(x,['Email (directed)','Facebook (undirected)']);ax.set_ylabel('Mean UTF-8 bytes');ax.legend(frameon=False);ax.set_ylim(0,1100)
    plot('snap_cost',direction)
    print(tc.to_string(index=False));print(pd.DataFrame(pairs).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--results-dir',type=Path);p.add_argument('--figures-dir',type=Path);a=p.parse_args();analyze(a.root,a.results_dir,a.figures_dir)
