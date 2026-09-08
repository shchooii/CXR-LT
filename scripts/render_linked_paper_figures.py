"""User-approved split layout at the ML4H template's actual 6.5-inch width."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/ml4h-threshold-mpl')
import json
from pathlib import Path
import sys
import textwrap
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
from scripts.linked_visual_analysis import PRIVATE,PUBLIC,MODELS,FINDINGS,SPLITS
from scripts.paper_plot_style import apply_style,NAVY,GRAY,INK,BLUE,ORANGE
from scripts.render_linked_visual_review import case_label
from dataset.image_cache import _resized_jpeg_path,_cache_path

OUT=PUBLIC/'paper'
COMPARISONS=((('bce','hill','apl'),'bce_hill_apl'),(('bce','pgl','dr'),'bce_pgl_dr'))
DISPLAY={}
def save(fig,name):
    fig.canvas.draw()
    sizes=[t.get_fontsize() for t in fig.findobj(plt.Text) if t.get_visible() and t.get_text()]
    assert min(sizes)>=8
    for ext in ('pdf','png'):fig.savefig(OUT/f'{name}.{ext}',dpi=300,bbox_inches=None)
    plt.close(fig)
    return dict(name=name,width_inches=6.5,min_font_pt=min(sizes),max_font_pt=max(sizes))

def main():
    OUT.mkdir(parents=True,exist_ok=True);apply_style(8);records=[]
    for split in SPLITS:
        cm=json.loads((PRIVATE/f'{split}_cohort.json').read_text())
        with np.load(PRIVATE/f'{split}_cohort.npz',allow_pickle=False) as z:c={k:z[k] for k in z.files}
        cases=[next(x for x in cm['cases'] if x['finding_index']==fi and x['event']==event)
               for fi,event in [(1,'recovered'),(0,'lost')]]
        for models,name in COMPARISONS:
            fig,axes=plt.subplots(2,3,figsize=(6.5,4.4),layout='constrained')
            fig.suptitle(f'{split.title()} | Seed 42 | Class-conditioned features', fontsize=9)
            for fi in range(2):
                for j,loss in enumerate(models):
                    with np.load(PRIVATE/'embeddings'/f'{split}_{loss}_{fi}.npz',allow_pickle=False) as z:
                        rows=z['cohort_rows'];xy=z['projection'];y=z['labels'].astype(bool);s=float(z['silhouette_original'].mean())
                    np.testing.assert_array_equal(rows,np.flatnonzero(c['masks'][fi]))
                    ci=int(c['class_indices'][fi]);mi=MODELS.index(loss)
                    np.testing.assert_array_equal(y,c['labels'][rows,ci].astype(bool))
                    pred=c['scores'][mi,rows,ci]>=c['thresholds'][mi,ci];ax=axes[fi,j]
                    ax.scatter(xy[~y,0],xy[~y,1],s=8,facecolors='none',edgecolors=ORANGE,linewidths=.65,alpha=.85)
                    ax.scatter(xy[y,0],xy[y,1],s=8,color=NAVY,linewidths=0,alpha=.9)
                    for mask,color,marker in [(y&~pred,INK,'x'),(~y&pred,ORANGE,'+')]:
                        ax.scatter(xy[mask,0],xy[mask,1],s=14,marker=marker,color=color,linewidths=.8)
                    case=cases[1-fi];letter='B' if fi==0 else 'A'
                    k=int(np.flatnonzero(rows==case['row'])[0]);point=xy[k]
                    ax.scatter(*point,s=85,facecolors='none',edgecolors=INK,linewidths=1)
                    ax.annotate(letter,point,xytext=(6,6),textcoords='offset points',fontsize=9,weight='bold',
                        bbox=dict(facecolor='white',edgecolor='none',pad=.3,alpha=.85))
                    ax.set_title(f'{DISPLAY.get(loss,loss.upper())} | S = {s:.3f}',fontsize=9,pad=4)
                    ax.set_xticks([]);ax.set_yticks([])
                    for spine in ax.spines.values():spine.set_visible(False)
                    if j==0:
                        group='Head' if fi==0 else 'Tail'
                        ax.set_ylabel(f'{FINDINGS[fi]} ({group})\n{int(y.sum())} positive / {int((~y).sum())} negative',fontsize=8)
            handles=[Line2D([],[],marker='o',linestyle='none',color=NAVY,markersize=4,label='Label positive'),
                     Line2D([],[],marker='o',linestyle='none',color=ORANGE,markerfacecolor='none',markersize=4,label='Label negative'),
                     Line2D([],[],marker='x',linestyle='none',color=INK,markersize=4,label='FN'),
                     Line2D([],[],marker='+',linestyle='none',color=ORANGE,markersize=4,label='FP')]
            fig.legend(handles=handles,ncol=4,loc='outside lower center',fontsize=8,columnspacing=1)
            records.append(save(fig,f'{split}_tsne_{name}'))
        fig,axes=plt.subplots(2,2,figsize=(6.5,5.1),gridspec_kw={'width_ratios':[1,1.55]},layout='constrained')
        for i,(letter,case) in enumerate(zip(('A','B'),cases)):
            row=case['row'];fi=case['finding_index'];ia,ta=axes[i];ia.axis('off');ta.axis('off')
            path=Path(cm['data_dir'])/str(c['image_path'][row]);source='Original JPEG'
            if not path.is_file():
                path=next(p for p in [_resized_jpeg_path(path,1024),_cache_path({'data_dir':cm['data_dir'],'size':1024},path)] if p.is_file())
                source='Existing evaluation JPEG (1024 × 1024)'
            with Image.open(path) as im:ia.imshow(np.asarray(im),cmap='gray')
            ia.set_title(f'{letter} | {FINDINGS[fi]}',fontsize=9,loc='left')
            predictions,_=case_label(c,fi,row,MODELS)
            ta.text(0,.96,'Model    score / threshold    result',va='top',fontsize=8)
            ta.text(0,.84,predictions,va='top',fontsize=8,fontfamily='DejaVu Sans Mono',linespacing=1.4)
            labels=', '.join(c['class_names'][c['labels'][row].astype(bool)])
            ta.text(0,.42,textwrap.fill('Dataset labels: '+labels,width=51),va='top',fontsize=8,linespacing=1.2)
            ta.text(0,.02,source,va='bottom',fontsize=8,color=GRAY)
        records.append(save(fig,f'{split}_linked_cases'))
    (OUT/'typography_audit.json').write_text(json.dumps(dict(figures=records,
        width_inches=6.5,pdf_font_type=42,png_dpi=300,original_review_preserved=True,
        changed_embeddings=False,changed_scores=False,final_paper_placement_selected=False),indent=2)+'\n')
    print(f'Created {len(records)} paper-size PDF/PNG pairs; minimum font 8 pt.',flush=True)

if __name__=='__main__':main()
