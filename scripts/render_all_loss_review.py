"""One-page 6.5-inch diagnostic review; source gradients are never modified."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
from all_loss_probe import OUT,LOSSES,put


def main():
    d=pd.read_csv(OUT/'gradient_group.csv',float_precision='round_trip')
    validation=json.loads((OUT/'validation.json').read_text())
    assert not validation['missing_states'], 'Do not render an incomplete own-state review.'
    assert len(d)==176, 'Both complete comparisons and all groups are required.'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,
        'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'ps.fonttype':42,
        'text.color':'#202020','axes.labelcolor':'#202020','xtick.color':'#202020','ytick.color':'#202020'})
    colors=LinearSegmentedColormap.from_list('ratio',['#D55E00','#ffffff','#0072B2']);colors.set_bad('#e6e6e6')
    columns=[(g,s) for g in ['head','medium','tail'] for s in ['positive','negative']]
    figure=plt.figure(figsize=(6.5,7.4))
    figure.text(.5,.978,'Frozen-objective diagnostic',ha='center',va='top',fontsize=9)
    figure.text(.5,.951,'Common BCE state and own model state; reference = BCE at the same logits',ha='center',va='top',fontsize=8)
    data_rows=[]
    for row,(field,title,ybase) in enumerate([
        ('ratio_of_class_mean_abs_to_bce','Native gradient ratio to BCE',.54),
        ('allocation_share_ratio_to_bce','Normalized allocation-share ratio to BCE',.15)]):
        figure.text(.5,ybase+.375,title,ha='center',va='top',fontsize=9)
        for col,comparison in enumerate(['common_bce_state','own_state']):
            ax=figure.add_axes([.095+col*.49,ybase,.405,.285])
            mat=np.full((11,6),np.nan)
            for i,loss in enumerate(LOSSES):
                for j,(group,sign) in enumerate(columns):
                    q=d[(d.comparison==comparison)&(d.objective==loss)&(d.group==group)&(d.label_sign==sign)]
                    value=float(q.iloc[0][field]) if len(q) else np.nan;mat[i,j]=value
                    data_rows.append(dict(comparison=comparison,objective=loss,group=group,label_sign=sign,metric=field,value=value))
            with np.errstate(divide='ignore',invalid='ignore'):color=np.where(mat>0,np.log2(mat),np.nan)
            im=ax.imshow(np.ma.masked_invalid(color),cmap=colors,norm=Normalize(-7,7),aspect='auto',interpolation='nearest')
            for i in range(11):
                for j in range(6):
                    v=mat[i,j]
                    label='NA' if not np.isfinite(v) else '0' if v==0 else f'{v:.2f}' if v>=.01 and v<100 else f'{v:.0f}' if v>=100 else f'{v:.1e}'.replace('e-0','e−').replace('e+0','e+')
                    ink='white' if np.isfinite(color[i,j]) and abs(color[i,j])>4.5 else '#202020'
                    ax.text(j,i,label,ha='center',va='center',fontsize=8,color=ink)
            ax.set_xticks(range(6),['H+','H−','M+','M−','T+','T−'])
            ax.xaxis.tick_top();ax.tick_params(length=0,pad=3)
            ax.set_yticks(range(11),[x.upper() for x in LOSSES]);ax.set_title('Common BCE logits' if col==0 else 'Own checkpoint logits',pad=23,fontsize=8)
            for spine in ax.spines.values():spine.set_visible(False)
            ax.set_xticks(np.arange(-.5,6,1),minor=True);ax.set_yticks(np.arange(-.5,11,1),minor=True)
            ax.grid(which='minor',color='white',linewidth=.6);ax.tick_params(which='minor',length=0)
        if row==1:
            cbax=figure.add_axes([.24,ybase-.035,.60,.011]);bar=figure.colorbar(im,cax=cbax,orientation='horizontal')
            bar.set_ticks([-7,-4,0,4,7],labels=['≤1/128','1/16','1','16','≥128']);bar.ax.tick_params(labelsize=8,length=2)
    figure.text(.05,.069,'H/M/T = Head9 / Medium11 / Tail6; +/− = dataset label sign.',fontsize=8)
    figure.text(.05,.049,'Top: ratio of class-equal mean |dL/dz|. Bottom: share of total |gradient| mass,',fontsize=8)
    figure.text(.05,.029,'divided by the same-state BCE share. Color uses log₂ ratio; printed values are unclipped.',fontsize=8)
    figure.text(.05,.009,'0 and NA are explicit. Seed42; fixed5120 train images; native reductions; no optimizer steps.',fontsize=8)
    for extension in ['pdf','png']:figure.savefig(OUT/f'ALL_LOSS_REVIEW.{extension}',dpi=300)
    plt.close(figure)
    pd.DataFrame(data_rows).to_csv(OUT/'review_plot_data.csv',index=False,float_format='%.17g',na_rep='NA')
    put(OUT/'typography.json',dict(width_inches=6.5,height_inches=7.4,font_points=[8,9],pdf_vector_text=True,
        png_dpi=300,palette=['#0072B2','#D55E00','#202020','#666666'],zero_na='gray cells with literal0/NA',
        color_scale='symmetric log2 ratio ±7; annotation retains original ratio',figure_role='review only; existing manuscript figures unchanged'))


if __name__=='__main__':main()
