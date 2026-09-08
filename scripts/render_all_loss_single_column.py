"""Single-column layout only: reuse all264 diagnostic values without recalculation."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from all_loss_probe import OUT, sha, put
from paper_plot_style import LOSS_ORDER as LOSSES, LOSS_LABELS

DEST=OUT/'single_column_315_family_order'


def display(value):
    if not np.isfinite(value): return 'NA'
    if 0<value<.01: return '<0.01'
    return f'{value:.2f}'


def main():
    DEST.mkdir(exist_ok=True)
    data=pd.read_csv(OUT/'gradient_group.csv',float_precision='round_trip')
    assert not json.loads((OUT/'validation.json').read_text())['missing_states']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'ps.fonttype':42,
        'text.color':'#202020','xtick.color':'#202020','ytick.color':'#202020'})
    cmap=LinearSegmentedColormap.from_list('original_ratio',['#D55E00','#ffffff','#0072B2'])
    cmap.set_bad('#e6e6e6')
    width,height=226.8,384.
    grid_width=width-50
    columns=[(g,s) for g in ['head','medium','tail'] for s in ['positive','negative']]
    exported=[]
    for comparison,stem in [('common_bce_state','common_state'),('own_state','own_state')]:
        fig=plt.figure(figsize=(width/72,height/72))
        for metric,title,top in [('ratio_of_class_mean_abs_to_bce','a  Native gradient',55.),
                                 ('allocation_share_ratio_to_bce','b  Allocation share',220.)]:
            fig.text(44/width,1-(top-49)/height,title,va='top',fontsize=9)
            for k,name in enumerate(['Head','Medium','Tail']):
                fig.text((44+(k+.5)*grid_width/3)/width,1-(top-30)/height,name,ha='center',va='top',fontsize=8)
            ax=fig.add_axes([44/width,(height-top-110)/height,grid_width/width,110/height])
            values=np.zeros((11,6))
            for i,loss in enumerate(LOSSES):
                for j,(group,sign) in enumerate(columns):
                    q=data[(data.comparison==comparison)&(data.objective==loss)&(data.group==group)&(data.label_sign==sign)]
                    assert len(q)==1
                    value=float(q.iloc[0][metric]);values[i,j]=value
                    exported.append(dict(comparison=comparison,metric=metric,objective=loss,group=group,
                        label_sign=sign,unrounded_value=value,display=display(value)))
            with np.errstate(divide='ignore',invalid='ignore'):
                color=np.where(values>0,np.log2(values),np.nan)
            im=ax.imshow(np.ma.masked_invalid(color),cmap=cmap,norm=Normalize(-7,7),aspect='auto',interpolation='nearest')
            for i in range(11):
                for j in range(6):
                    ink='white' if np.isfinite(color[i,j]) and abs(color[i,j])>4.5 else '#202020'
                    ax.text(j,i,display(values[i,j]),fontsize=8,ha='center',va='center',color=ink)
            ax.set_xticks(range(6),['+','−','+','−','+','−'],fontsize=8)
            ax.xaxis.tick_top();ax.tick_params(length=0,pad=4)
            ax.set_yticks(range(11),[LOSS_LABELS[x] for x in LOSSES],fontsize=8)
            ax.set_xticks(np.arange(-.5,6,1),minor=True);ax.set_yticks(np.arange(-.5,11,1),minor=True)
            ax.grid(which='minor',linewidth=.5,color='white');ax.tick_params(which='minor',length=0)
            for spine in ax.spines.values():spine.set_visible(False)
        barax=fig.add_axes([49/width,36/height,(width-66)/width,5/height])
        bar=fig.colorbar(im,cax=barax,orientation='horizontal')
        bar.set_ticks(np.log2([.01,.1,1,10,100]),labels=['0.01','0.10','1.00','10.00','100.00'])
        bar.ax.tick_params(length=2,pad=3,labelsize=8)
        bar.outline.set_linewidth(.5)
        fig.text(.5,7/height,'+/−: positive/negative dataset label',ha='center',va='bottom',fontsize=8)
        for extension in ['pdf','png']:fig.savefig(DEST/f'{stem}.{extension}',dpi=300)
        plt.close(fig)
    pd.DataFrame(exported).to_csv(DEST/'display_values.csv',index=False,float_format='%.17g')
    put(DEST/'layout_provenance.json',dict(source_file='gradient_group.csv',source_sha256=sha(OUT/'gradient_group.csv'),
        source_plot_sha256=sha(OUT/'review_plot_data.csv'),script_sha256=sha(Path(__file__)),
        source_values_changed=False,new_analysis=False,width_inches=3.15,height_inches=height/72,
        loss_display_order=list(LOSSES),class_axis_changed=False,
        fonts_pt=[8,9],png_dpi=300,small_values='0<v<0.01 displayed as <0.01; actual zero as0.00',
        other_values='two decimal places, including values above100',
        color_mapping='same log2 ratio limits [-7,7] and blue/vermilion map as original',
        in_figure_text='panel titles, full group names, label-sign legend, model names, shared numeric colorbar',
        moved_to_caption='checkpoint state, normalization definitions, group sizes, label sign, seed/sample and rounding'))


if __name__=='__main__': main()
