"""Refresh only group-dependent review figures from completed summary CSVs."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/ml4h-threshold-mpl')
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scripts.paper_plot_style import apply_style,BLUE,ORANGE,INK,GRAY
from scripts.revise_overview_groups import OUT,OLD,GROUPS,read

def save(f,name):
 for ext in ['pdf','png']:f.savefig(OUT/'figures'/f'{name}.{ext}',dpi=300,bbox_inches=None)
 plt.close(f)
def main():
 apply_style(8);m=read(OUT/'thresholds/metrics.csv');policies=['fixed_0p5','global_micro','global_macro','group_micro','group_macro','per_class'];labels=['Fixed\n0.5','Global\nmicro','Global\nmacro','Group\nmicro','Group\nmacro','Per\nlabel']
 fig,axs=plt.subplots(2,2,figsize=(6.5,4.1));fig.subplots_adjust(left=.11,right=.98,bottom=.19,top=.9,wspace=.25,hspace=.65)
 for i,split in enumerate(['development','test']):
  for j,group in enumerate(['head','tail']):
   ax=axs[i,j]
   for loss,color,marker,ls in [('bce',INK,'o','--'),('apl',BLUE,'s','-')]:
    d=m[(m.split==split)&(m.group==group)&(m.loss==loss)&(m.metric=='macro_f1')].set_index('policy').loc[policies]
    ax.plot(range(6),d.value,marker=marker,ms=3,lw=1,color=color,ls=ls)
   ax.set_xticks(range(6),labels,fontsize=8);ax.set_title(f'{split.capitalize()} | {group.title()} ({len(GROUPS[group])})',fontsize=9);ax.tick_params(labelsize=8);ax.grid(axis='y',alpha=.5)
   if j==0:ax.set_ylabel('Macro-F1',fontsize=8)
 for j,group in enumerate(['head','tail']):
  q=m[(m.group==group)&m.loss.isin(['bce','apl'])&(m.metric=='macro_f1')].value;lo=q.min();hi=q.max();pad=.08*(hi-lo)
  for i in range(2):axs[i,j].set_ylim(lo-pad,hi+pad)
 fig.legend(handles=[Line2D([],[],color=INK,marker='o',ls='--',label='BCE'),Line2D([],[],color=BLUE,marker='s',ls='-',label='APL')],ncol=2,loc='lower center',fontsize=8)
 save(fig,'overview_threshold_head_tail_bce_apl')
 # Exhaustive6 Tail AP changes, not a new selected finding. Plot original training supports.
 ap=read(OUT/'figures/class_ap_evidence_all26.csv');ids=GROUPS['tail'];ref=ap[(ap.split=='development')&(ap.loss=='bce')&ap.class_index.isin(ids)].set_index('class_index').loc[list(ids)]
 names=[x.replace('Subcutaneous Emphysema','Subcutaneous\nEmphysema').replace('Pneumoperitoneum','Pneumoperitoneum') for x in ref.finding]
 yl=[f'{name}\n(n={int(n):,})' for name,n in zip(names,ref.internal_train_positives)]
 f,ax=plt.subplots(1,2,figsize=(6.5,3.8),sharey=True);f.subplots_adjust(left=.33,right=.98,top=.86,bottom=.17,wspace=.25)
 vals=[]
 for j,split in enumerate(['development','test']):
  q=ap[(ap.split==split)&(ap.loss=='apl')&ap.class_index.isin(ids)].set_index('class_index').loc[list(ids)];v=q.delta_ap_vs_bce.to_numpy()*100;vals.extend(v)
  ax[j].barh(np.arange(6),v,color=[BLUE if x>=0 else ORANGE for x in v],height=.55)
  ax[j].axvline(0,color=GRAY,lw=.8);ax[j].set_title(split.capitalize(),fontsize=9);ax[j].set_xlabel('APL − BCE AP (pp)',fontsize=8);ax[j].grid(axis='x',alpha=.4)
 ax[0].set_yticks(np.arange(6),yl,fontsize=8);ax[0].invert_yaxis();lo=min(vals);hi=max(vals);span=hi-lo
 for a in ax:a.set_xlim(lo-.1*span,hi+.1*span)
 f.suptitle('All 6 overview Tail findings | n = internal-training positive images',fontsize=9)
 save(f,'overview_tail6_ap_bce_apl')
 # Same true-Tail finding: PR and conditional score CDF from stored summaries.
 pr=read(OUT/'figures/pr_curve_points.csv');ec=read(OUT/'figures/conditional_score_cdf.csv');op=read(OUT/'figures/operating_points.csv')
 for split in ['development','test']:
  f,axs=plt.subplots(1,2,figsize=(6.5,3.3));f.subplots_adjust(left=.095,right=.985,bottom=.26,top=.82,wspace=.3)
  for loss,col,ls in [('bce',INK,'--'),('apl',BLUE,'-')]:
   q=pr[(pr.split==split)&(pr.loss==loss)&(pr.finding=='Lung Lesion')];axs[0].plot(q.recall,q.precision,color=col,ls=ls,lw=1,label=loss.upper())
   o=op[(op.split==split)&(op.loss==loss)&(op.finding=='Lung Lesion')].iloc[0];axs[0].scatter([o.recall],[o.precision],color=col,s=16,marker='o' if loss=='bce' else 's')
   for label,color in [('positive',BLUE),('negative',ORANGE)]:
    q=ec[(ec.split==split)&(ec.loss==loss)&(ec.finding=='Lung Lesion')&(ec.label==label)];axs[1].plot(q.score,q.cdf,color=color,ls=ls,lw=1,label=loss.upper()+' '+label)
  axs[0].set(xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(0,1));axs[1].set(xlabel='Raw score',ylabel='Conditional CDF',xlim=(0,1),ylim=(0,1));axs[0].legend(fontsize=8,loc='upper right')
  f.legend(*axs[1].get_legend_handles_labels(),loc='lower center',ncol=2,fontsize=8)
  axs[0].set_title('PR + frozen per-label operating points',fontsize=8);axs[1].set_title('Thresholds: BCE 0.05 / APL 0.55',fontsize=8);f.suptitle(split.capitalize()+' | Lung Lesion (Tail)',fontsize=9)
  save(f,split+'_lung_lesion_pr_cdf')
 # Do not carry old A/B-associated reliability panels into the new active delivery.
 (OUT/'figures/REFRESH_SCOPE.md').write_text('Threshold curves use overview9/11/6 and only group policies were refitted. Tail AP figure includes all6 true Tail findings and unchanged per-label AP. Lung Lesion PR/CDF uses unchanged full-split per-finding summaries. New true-Tail feature panels are documented separately; former A/B panels are excluded from active delivery. All decisions in qualitative plots remain based on raw stored full-split per-label scores/thresholds.\n')
 print('Refreshed threshold and true Tail6 AP figures; per-finding reliability plots reused.')
if __name__=='__main__':main()
