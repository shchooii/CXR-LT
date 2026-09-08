"""Portable plotting of frozen anonymous scores and existing t-SNE coordinates."""
import os,argparse,json
os.environ.setdefault('MPLCONFIGDIR','/tmp/ml4h-threshold-mpl')
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
BLUE='#0072B2';VERMILION='#D55E00';INK='#202020';GRAY='#666666'

def style():
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'axes.edgecolor':GRAY,'axes.linewidth':.6,'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'legend.frameon':False,'figure.facecolor':'white','axes.facecolor':'white','pdf.fonttype':42,'ps.fonttype':42})
def output(fig,dest,name):
 dest.mkdir(exist_ok=True)
 for ext in ['pdf','png']:fig.savefig(dest/f'{name}.{ext}',dpi=300,bbox_inches=None)
 plt.close(fig)
def decision_points(ax,d):
 for event,col,filled in [('FN_to_FN',GRAY,False),('TP_to_TP',GRAY,True),('FN_to_TP',BLUE,True),('TP_to_FN',VERMILION,True)]:
  q=d[d.transition==event]
  ax.scatter(q.bce_score,q.apl_score,s=10,facecolors=col if filled else 'none',edgecolors=col,linewidths=.45,alpha=.7)
 ax.axvline(float(d.bce_threshold.iloc[0]),color=INK,ls='--',lw=.7)
 ax.axhline(float(d.apl_threshold.iloc[0]),color=INK,ls='--',lw=.7)

def score_figure(root):
 d=pd.read_csv(root/'dev_lung_lesion_positive_scores.csv',float_precision='round_trip')
 assert len(d)==370 and d.dataset_label.eq(1).all()
 assert ((d.bce_score>=d.bce_threshold)==d.bce_prediction.astype(bool)).all()
 assert ((d.apl_score>=d.apl_threshold)==d.apl_prediction.astype(bool)).all()
 assert d.bce_score.between(0,.2).all() and d.apl_score.between(0,.8).all()
 counts=d.transition.value_counts().to_dict();f,ax=plt.subplots(figsize=(6.5,4.0));f.subplots_adjust(left=.10,right=.985,bottom=.19,top=.88)
 decision_points(ax,d)
 ax.set(xlim=(0,.2),ylim=(0,.8),xlabel='BCE raw probability',ylabel='APL raw probability')
 ax.set_title('Development | Lung Lesion | 370 positive images',fontsize=9,pad=8)
 ax.set_xticks([0,.05,.1,.15,.2]);ax.set_xticklabels(['0','.05','.10','.15','.20'])
 ax.set_yticks([0,.2,.4,.55,.8]);ax.set_yticklabels(['0','.20','.40','.55','.80'])
 for x,y,text,col in [(.025,.745,f'Recovered ({counts["FN_to_TP"]})',BLUE),(.13,.745,f'Detected by both ({counts["TP_to_TP"]})',GRAY),(.025,.065,f'Missed by both ({counts["FN_to_FN"]})',GRAY),(.13,.065,f'Newly missed ({counts["TP_to_FN"]})',VERMILION)]:
  ax.text(x,y,text,ha='center',va='center',fontsize=8,color=col)
 full=pd.read_csv(root/'full_split_metrics.csv').set_index('loss')
 footer=f'Full dev: TP {int(full.loc["bce","tp"])} → {int(full.loc["apl","tp"])} | FP {int(full.loc["bce","fp"])} → {int(full.loc["apl","fp"])} (BCE → APL)'
 f.text(.5,.045,footer,ha='center',va='center',fontsize=8)
 output(f,root/'figures','dev_positive_decision_scatter')

def anchor(ax,xy,index,letter):
 ax.autoscale_view();scale=ax.figure.dpi/72;ps=ax.transData.transform(xy)/scale;bounds=np.asarray(ax.get_window_extent().extents)/scale
 choices=[]
 for rank,offset in enumerate([(-14,14),(14,14),(14,-14),(-14,-14),(0,20),(0,-20)]):
  center=ps[index]+offset;outside=center[0]-5<bounds[0]+2 or center[0]+5>bounds[2]-2 or center[1]-6<bounds[1]+2 or center[1]+6>bounds[3]-2
  hits=int((np.abs(ps-center)<[7,8]).all(axis=1).sum())
  label_hits=sum(bool((np.abs(center-prior)<[13,15]).all()) for prior in getattr(ax,'_anchor_centers',[]))
  choices.append((int(outside)*10000+label_hits*1000+hits*100+rank,offset))
 offset=min(choices)[1]
 ax._anchor_centers=getattr(ax,'_anchor_centers',[])+[ps[index]+offset]
 ax.scatter(*xy[index],s=65,fc='none',ec=INK,lw=.8)
 ax.annotate(letter,xy[index],xytext=offset,textcoords='offset points',fontsize=9,fontweight='bold',ha='center',va='center',bbox=dict(fc='white',ec='none',pad=.5),arrowprops=dict(arrowstyle='-',color=INK,lw=.6))

def tsne_figures(root):
 coords=pd.read_csv(root/'existing_cases/new_lung_lesion_coordinates.csv',float_precision='round_trip');sil=pd.read_csv(root/'existing_cases/new_lung_lesion_silhouette.csv',float_precision='round_trip')
 for split in ['development','test']:
  f,axes=plt.subplots(1,2,figsize=(6.5,3.25));f.subplots_adjust(left=.13,right=.99,bottom=.17,top=.80,wspace=.10)
  for ax,loss,layer in zip(axes,['bce','apl'],['L0','L3']):
   d=coords[(coords.split==split)&(coords.model==loss)].reset_index(drop=True);xy=d[['x','y']].to_numpy();y=d.target.to_numpy().astype(bool)
   ax.scatter(xy[y,0],xy[y,1],s=8,color=BLUE,linewidths=0)
   ax.scatter(xy[~y,0],xy[~y,1],s=8,fc='none',ec=VERMILION,lw=.6)
   for outcome,marker,col in [('FN','x',INK),('FP','+',VERMILION)]:
    q=d.outcome.eq(outcome)
    ax.scatter(xy[q,0],xy[q,1],s=30 if outcome=='FP' else 14,marker=marker,color=col,lw=1.05 if outcome=='FP' else .7,zorder=5)
   for i,alias in d.case_alias.dropna().items():anchor(ax,xy,int(i),alias[-1])
   ss=sil[(sil.split==split)&(sil.loss==loss)].iloc[0];ax.set_title(f'{layer} {loss.upper()} | S = {ss.silhouette_original:.3f}',fontsize=9)
   ax.set_xticks([]);ax.set_yticks([])
   for sp in ax.spines.values():sp.set_visible(False)
  axes[0].set_ylabel(f'Lung Lesion (Tail)\n{int(y.sum())} positive / {int((~y).sum())} negative',fontsize=8,labelpad=7)
  handles=[Line2D([],[],marker='o',ls='',ms=3,color=BLUE,label='Label positive'),Line2D([],[],marker='o',ls='',ms=3,mfc='none',color=VERMILION,label='Label negative'),Line2D([],[],marker='x',ls='',ms=4,color=INK,label='FN'),Line2D([],[],marker='+',ls='',ms=4,color=VERMILION,label='FP')]
  f.legend(handles=handles,ncol=4,loc='lower center',fontsize=8,columnspacing=1.2,handletextpad=.5)
  f.suptitle(f'{split.capitalize()} | Lung Lesion',fontsize=9,y=.97)
  output(f,root/'figures',f'{split}_lung_lesion_tsne_reference_style')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--packet-dir',type=Path,required=True);args=p.parse_args();style();score_figure(args.packet_dir);tsne_figures(args.packet_dir)
