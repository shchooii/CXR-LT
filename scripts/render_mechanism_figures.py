"""Portable publication candidates from the exported aggregate/anonymous CSVs."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
BLUE='#0072B2';ORANGE='#D55E00';INK='#202020';GRAY='#666666'


def save(f,path):
    for ext in ['pdf','png']:f.savefig(path.with_suffix('.'+ext),dpi=300)
    plt.close(f)


def main(root):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'axes.labelsize':8,
        'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'pdf.fonttype':42,'ps.fonttype':42,
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'text.color':INK,
        'figure.facecolor':'white','axes.facecolor':'white'})
    dest=root/'figures';dest.mkdir(exist_ok=True)
    if (root/'head_tail_tsne_points.csv').exists():
        points_ht=pd.read_csv(root/'head_tail_tsne_points.csv',float_precision='round_trip')
        stats_ht=pd.read_csv(root/'head_tail_tsne_silhouette.csv',float_precision='round_trip')
        for split in ['development','test']:
            f=plt.figure(figsize=(3.25,3.75))
            f.text(.28,.973,'BCE',ha='center',va='top',fontsize=9)
            f.text(.75,.973,'APL',ha='center',va='top',fontsize=9)
            for row,(finding,group,base_y,title_y) in enumerate([
                ('Pleural Effusion','Head',.535,.903),('Lung Lesion','Tail',.10,.468)]):
                title=f'{finding} ({group})'
                f.text(.5,title_y,title,ha='center',va='top',fontsize=8)
                for col,loss in enumerate(['bce','apl']):
                    ax=f.add_axes([.055+col*.47,base_y,.42,.325])
                    q=points_ht[(points_ht.split==split)&(points_ht.model==loss)&(points_ht.finding==finding)].copy()
                    # A fixed rigid display rotation preserves every distance.
                    # Apply identically to all panels, independent of labels.
                    xy=q[['x','y']].to_numpy()
                    q[['x','y']]=(xy-xy.mean(axis=0))@np.array([[1.,1.],[-1.,1.]])/np.sqrt(2.)
                    pos=q.target.eq(1)
                    ax.scatter(q.loc[pos,'x'],q.loc[pos,'y'],s=4.3,color=BLUE,linewidths=0)
                    ax.scatter(q.loc[~pos,'x'],q.loc[~pos,'y'],s=4.3,facecolors='none',edgecolors=ORANGE,linewidths=.4)
                    for outcome,marker,color in [('FN','x',INK),('FP','+',ORANGE)]:
                        mask=q.outcome.eq(outcome)
                        ax.scatter(q.loc[mask,'x'],q.loc[mask,'y'],s=7.5,marker=marker,color=color,linewidths=.55,zorder=4)
                    center=q[['x','y']].agg(['min','max']).mean().to_numpy()
                    span=float((q[['x','y']].max()-q[['x','y']].min()).max())*1.12
                    ax.set_xlim(center[0]-span/2,center[0]+span/2);ax.set_ylim(center[1]-span/2,center[1]+span/2)
                    ax.set_aspect('equal',adjustable='box');ax.set_xticks([]);ax.set_yticks([])
                    for sp in ax.spines.values():sp.set_visible(False)
                    s=stats_ht[(stats_ht.split==split)&(stats_ht.loss==loss)&(stats_ht.finding==finding)].iloc[0].silhouette_original
                    ax.text(.5,-.065,f'S = {s:.3f}',transform=ax.transAxes,ha='center',va='top',fontsize=8)
            f.legend(handles=[Line2D([],[],marker='o',ls='',ms=2.2,color=BLUE,label='Positive'),
                Line2D([],[],marker='o',ls='',ms=2.2,mfc='none',color=ORANGE,label='Negative'),
                Line2D([],[],marker='x',ls='',ms=3,color=INK,label='FN'),
                Line2D([],[],marker='+',ls='',ms=3,color=ORANGE,label='FP')],
                loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,-.007),handletextpad=.25,columnspacing=.65)
            save(f,dest/f'{split}_head_tail_single_column')
        # Final user layout: Head and Tail are separate native single-column figures.
        for split in ['development','test']:
            for finding,group in [('Pleural Effusion','Head'),('Lung Lesion','Tail')]:
                f=plt.figure(figsize=(3.25,2.35))
                f.text(.5,.975,f'{finding} ({group})',ha='center',va='top',fontsize=8)
                for col,loss in enumerate(['bce','apl']):
                    ax=f.add_axes([.055+col*.47,.24,.42,.58])
                    q=points_ht[(points_ht.split==split)&(points_ht.model==loss)&(points_ht.finding==finding)].copy()
                    xy=q[['x','y']].to_numpy()
                    q[['x','y']]=(xy-xy.mean(axis=0))@np.array([[1.,1.],[-1.,1.]])/np.sqrt(2.)
                    pos=q.target.eq(1)
                    ax.scatter(q.loc[pos,'x'],q.loc[pos,'y'],s=4.3,color=BLUE,linewidths=0)
                    ax.scatter(q.loc[~pos,'x'],q.loc[~pos,'y'],s=4.3,facecolors='none',edgecolors=ORANGE,linewidths=.4)
                    for outcome,marker,color in [('FN','x',INK),('FP','+',ORANGE)]:
                        mask=q.outcome.eq(outcome)
                        ax.scatter(q.loc[mask,'x'],q.loc[mask,'y'],s=7.5,marker=marker,color=color,linewidths=.55,zorder=4)
                    center=q[['x','y']].agg(['min','max']).mean().to_numpy()
                    span=float((q[['x','y']].max()-q[['x','y']].min()).max())*1.12
                    ax.set_xlim(center[0]-span/2,center[0]+span/2);ax.set_ylim(center[1]-span/2,center[1]+span/2)
                    ax.set_aspect('equal',adjustable='box');ax.set_xticks([]);ax.set_yticks([])
                    for sp in ax.spines.values():sp.set_visible(False)
                    ax.set_title(loss.upper(),fontsize=9,pad=5)
                    s=stats_ht[(stats_ht.split==split)&(stats_ht.loss==loss)&(stats_ht.finding==finding)].iloc[0].silhouette_original
                    ax.text(.5,-.06,f'S = {s:.3f}',transform=ax.transAxes,ha='center',va='top',fontsize=8)
                f.legend(handles=[Line2D([],[],marker='o',ls='',ms=2.2,color=BLUE,label='Positive'),
                    Line2D([],[],marker='o',ls='',ms=2.2,mfc='none',color=ORANGE,label='Negative'),
                    Line2D([],[],marker='x',ls='',ms=3,color=INK,label='FN'),
                    Line2D([],[],marker='+',ls='',ms=3,color=ORANGE,label='FP')],
                    loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,0),handletextpad=.25,columnspacing=.65)
                save(f,dest/f'{split}_{group.lower()}_single_column')
    points=pd.read_csv(root/'tsne_plot_data.csv');sil=pd.read_csv(root/'tsne_silhouette.csv')
    for split in ['development','test']:
        f,axes=plt.subplots(1,2,figsize=(6.5,3.65));f.subplots_adjust(left=.035,right=.99,top=.81,bottom=.13,wspace=.14)
        for ax,loss,panel in zip(axes,['bce','apl'],['a','b']):
            q=points[(points.split==split)&(points.model==loss)];pos=q.target.eq(1)
            ax.scatter(q.loc[pos,'x'],q.loc[pos,'y'],s=10,color=BLUE,edgecolors='white',linewidths=.15)
            ax.scatter(q.loc[~pos,'x'],q.loc[~pos,'y'],s=10,facecolors='none',edgecolors=ORANGE,linewidths=.65)
            center=q[['x','y']].agg(['min','max']).mean().to_numpy()
            span=float((q[['x','y']].max()-q[['x','y']].min()).max())*1.12
            ax.set_xlim(center[0]-span/2,center[0]+span/2)
            ax.set_ylim(center[1]-span/2,center[1]+span/2)
            ax.set_aspect('equal',adjustable='box')
            s=sil[(sil.split==split)&(sil.loss==loss)].iloc[0].silhouette_original
            ax.set_title(f'({panel}) {loss.upper()} | S = {s:.3f}',pad=7);ax.set_xticks([]);ax.set_yticks([])
            for sp in ax.spines.values():sp.set_visible(False)
        f.suptitle(f'{split.capitalize()} | Lung Lesion',fontsize=9,y=.97)
        f.legend(handles=[Line2D([],[],marker='o',ls='',ms=3,color=BLUE,label='Dataset-positive'),
            Line2D([],[],marker='o',ls='',ms=3,mfc='none',color=ORANGE,label='Dataset-negative')],
            loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,0))
        save(f,dest/f'{split}_tsne_labels_only')
    hist=pd.read_csv(root/'training_history.csv')
    f,axes=plt.subplots(2,2,figsize=(6.5,4.3));f.subplots_adjust(left=.10,right=.98,top=.88,bottom=.12,hspace=.5,wspace=.28)
    for col,loss in enumerate(['bce','apl']):
        q=hist[hist.loss==loss]
        for row,(metric,title,color) in enumerate([('val_all_map_logged','All',BLUE),('val_tail_map','Tail',ORANGE)]):
            ax=axes[row,col];ax.plot(q.epoch+1,q[metric],'-o',color=color,ms=2.5,lw=1)
            best=q.loc[q[metric].idxmax()];ax.scatter(best.epoch+1,best[metric],s=28,facecolors='none',edgecolors=INK,lw=.8,zorder=5)
            ax.set_title(f'{loss.upper()} | {title}');ax.set_xlabel('Completed epoch')
            ax.set_ylabel('Internal-val mAP');ax.set_ylim((.22,.34) if row==0 else (.07,.21))
            ax.set_xticks([1,3,5,7,9] if loss=='bce' else [1,3,5,7,10])
    f.suptitle('Recorded validation history | Fixed winning HPO runs',fontsize=9,y=.985)
    save(f,dest/'validation_history_bce_apl')
    data=pd.read_csv(root/'probe_group_gradients.csv')
    f,axes=plt.subplots(2,2,figsize=(6.5,4.5));f.subplots_adjust(left=.11,right=.98,top=.86,bottom=.16,hspace=.44,wspace=.30)
    for row,state in enumerate(['bce','apl']):
        for col,sign in enumerate(['positive','negative']):
            ax=axes[row,col];q=data[(data.logit_checkpoint==state)&(data.label_sign==sign)&(data.group!='all')]
            ref=q[q.objective=='bce'].set_index('group').loc[['head','medium','tail'],'class_mean_abs_scaled_g'].to_numpy()
            ax.axhline(1,color=GRAY,lw=.7,ls='--')
            for name,label,color,marker in [('polynomial_only','Polynomial',BLUE,'o'),('asymmetric_only','Asymmetric',ORANGE,'s'),('full_apl','Full APL',INK,'^')]:
                v=q[q.objective==name].set_index('group').loc[['head','medium','tail'],'class_mean_abs_scaled_g'].to_numpy()/ref
                ax.plot(np.arange(3),v,color=color,marker=marker,ms=5 if name=='full_apl' else 3,
                        markerfacecolor='none' if name=='full_apl' else color,lw=.9,label=label)
            ax.set_title(f'{state.upper()} logits | {sign}');ax.set_xticks(range(3));ax.set_xticklabels(['Head','Medium','Tail'])
            ax.set_ylabel('Mean |520g| / BCE')
            if col==1:
                ax.set_yscale('log');ax.set_ylim(.0008,2)
                ax.set_yticks([.001,.01,.1,1]);ax.set_yticklabels(['.001','.01','.1','1'])
            else:ax.set_ylim(.7,1.2)
    handles,labels=axes[0,0].get_legend_handles_labels()
    handles.append(Line2D([],[],color=GRAY,ls='--',lw=.7));labels.append('BCE = 1')
    f.legend(handles,labels,ncol=4,loc='lower center',frameon=False)
    f.suptitle('Same logits, different objectives | Natural-frequency train sample',fontsize=9,y=.975)
    save(f,dest/'local_gradient_comparison')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--packet-dir',type=Path,required=True);a=p.parse_args();main(a.packet_dir)
