"""Actual t-SNE + original-feature silhouette + linked, unaltered CXR images."""
import csv
import json
import os
from pathlib import Path
import sys
import textwrap

os.environ.setdefault('MPLCONFIGDIR','/tmp/ml4h-threshold-mpl')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_samples
from sklearn.preprocessing import normalize
from scripts.linked_visual_analysis import MODELS,FINDINGS,SPLITS,PRIVATE,PUBLIC,digest,write_json
from scripts.paper_plot_style import apply_style,NAVY,GRAY,INK,BLUE,ORANGE,GROUP_STYLES
COMPARISONS=((('bce','hill','apl'),'bce_hill_apl'),(('bce','pgl','dr'),'bce_pgl_dr'))


def save(fig,name):
    for ext in ('png','pdf'):fig.savefig(PUBLIC/f'{name}.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)


def case_label(c,fi,row,models):
    ci=int(c['class_indices'][fi]);lines=[]
    for loss in models:
        mi=MODELS.index(loss);p=c['scores'][mi,row,ci];t=c['thresholds'][mi,ci]
        y=bool(c['labels'][row,ci]);positive=p>=t
        outcome=('TP' if positive else 'FN') if y else ('FP' if positive else 'TN')
        lines.append(f'{loss.upper():5s}  {p:.3f} / {t:.2f}  {outcome}')
    labels=', '.join(c['class_names'][c['labels'][row].astype(bool)].tolist())
    return '\n'.join(lines),textwrap.fill('Dataset labels: '+labels,width=53)


def show_case(image_ax,text_ax,c,cm,case,models,title):
    image_ax.axis('off');text_ax.axis('off')
    if case['row'] is None:
        image_ax.text(.5,.5,'No eligible case',ha='center');return
    row=case['row'];fi=case['finding_index']
    image_path=Path(cm['data_dir'])/str(c['image_path'][row])
    source='Original JPEG'
    if not image_path.is_file():
        from dataset.image_cache import _resized_jpeg_path, _cache_path
        candidates=[_resized_jpeg_path(image_path,1024),
                    _cache_path({'data_dir':cm['data_dir'],'size':1024,'save_dir':'save'},image_path)]
        image_path=next((p for p in candidates if p.is_file()),None)
        if image_path is None:raise FileNotFoundError('Neither original nor existing resized case image found')
        source='Existing 1024-pixel evaluation JPEG'
    with Image.open(image_path) as im:image_ax.imshow(np.asarray(im),cmap='gray')
    image_ax.set_title(title,fontsize=9,loc='left',pad=5)
    predictions,labels=case_label(c,fi,row,models)
    text_ax.text(0,.95,'Model   p / threshold  result',fontsize=7.4,va='top')
    text_ax.text(0,.78,predictions,fontsize=8,fontfamily='DejaVu Sans Mono',va='top',linespacing=1.7)
    text_ax.text(0,.40,labels,fontsize=7,va='top',linespacing=1.35)
    text_ax.text(0,.03,source,fontsize=6.5,color=GRAY,va='bottom')


def render_case_cards():
    """Larger views of linked images; no lesion crop or localization claim."""
    apply_style(font_size=10)
    for split in SPLITS:
        cm=json.loads((PRIVATE/f'{split}_cohort.json').read_text())
        with np.load(PRIVATE/f'{split}_cohort.npz',allow_pickle=False) as z:c={k:z[k] for k in z.files}
        for letter,fi,event in [('A',1,'recovered'),('B',0,'lost')]:
            case=next(x for x in cm['cases'] if x['finding_index']==fi and x['event']==event)
            fig,axes=plt.subplots(1,2,figsize=(9,7),gridspec_kw={'width_ratios':[1.25,1]},layout='constrained')
            show_case(axes[0],axes[1],c,cm,case,MODELS,f'{split.title()} | Case {letter} | {FINDINGS[fi]}')
            fig.suptitle('Linked image enlarged | Actual radiograph; no lesion localization\n'
                         'Scores are rounded for display; decisions use the full saved precision',fontsize=10)
            save(fig,f'{split}_case_{letter}_enlarged')


def main():
    apply_style(font_size=9)
    PUBLIC.mkdir(parents=True,exist_ok=True)
    all_rows=[];embedding_cache={};cohort_cache={};manifest_cache={}
    feature_audits=[]
    for split in SPLITS:
        cp=PRIVATE/f'{split}_cohort.npz';cm=json.loads(cp.with_suffix('.json').read_text())
        assert digest(cp)==cm['cohort_sha256']
        with np.load(cp,allow_pickle=False) as z:c={k:z[k] for k in z.files}
        cohort_cache[split]=c;manifest_cache[split]=cm
        assert len(np.unique(c['subject_id']))==len(c['subject_id'])
        for loss in MODELS:
            fp=PRIVATE/'features'/loss/f'{split}.npz';fm=json.loads(fp.with_suffix('.json').read_text())
            assert fm['sha256']==digest(fp) and fm['cohort_sha256']==cm['cohort_sha256']
            feature_audits.append(fm)
            with np.load(fp,allow_pickle=False) as z:
                features=z['class_features'];np.testing.assert_array_equal(z['dicom_id'],c['dicom_id'])
            for fi,finding in enumerate(FINDINGS):
                mask=c['masks'][fi];rows=np.flatnonzero(mask);x=normalize(features[mask,fi].astype(np.float64),norm='l2')
                y=c['labels'][mask,int(c['class_indices'][fi])].astype(int)
                assert set(y)=={0,1} and np.isfinite(x).all()
                sil=silhouette_samples(x,y,metric='euclidean')
                ep=PRIVATE/'embeddings'/f'{split}_{loss}_{fi}.npz';ep.parent.mkdir(parents=True,exist_ok=True)
                if ep.exists():
                    with np.load(ep,allow_pickle=False) as previous:
                        np.testing.assert_array_equal(previous['cohort_rows'],rows)
                        np.testing.assert_array_equal(previous['labels'],y)
                        np.testing.assert_allclose(previous['silhouette_original'],sil,rtol=1e-10,atol=1e-12)
                        projection=previous['projection']
                        assert projection.shape==(len(y),2) and np.isfinite(projection).all()
                else:
                    projection=TSNE(n_components=2,perplexity=30,init='pca',learning_rate='auto',
                        max_iter=1000,random_state=42,n_jobs=2).fit_transform(x)
                    np.savez_compressed(ep,cohort_rows=rows,projection=projection,silhouette_original=sil,labels=y)
                row=dict(split=split,loss=loss,finding=finding,images=len(y),positives=int(y.sum()),
                    negatives=int((1-y).sum()),silhouette_original=float(sil.mean()),
                    silhouette_positive=float(sil[y==1].mean()),silhouette_negative=float(sil[y==0].mean()),
                    feature='class-specific decoder query',normalization='L2',distance='euclidean')
                all_rows.append(row);embedding_cache[split,loss,fi]=(rows,projection,y,row)
                print(f'[EMBED] {split} {loss} {finding}: silhouette={sil.mean():+.4f}',flush=True)
    assert not set(cohort_cache['development']['subject_id'])&set(cohort_cache['test']['subject_id'])
    for split in SPLITS:
        c=cohort_cache[split];cm=manifest_cache[split]
        a=next(case for case in cm['cases'] if case['finding_index']==1 and case['event']=='recovered')
        b=next(case for case in cm['cases'] if case['finding_index']==0 and case['event']=='lost')
        for models,name in COMPARISONS:
            fig=plt.figure(figsize=(11.5,9.4),layout='constrained')
            grid=fig.add_gridspec(3,6,height_ratios=[1,1,1.05])
            for fi,finding in enumerate(FINDINGS):
                for col,loss in enumerate(models):
                    ax=fig.add_subplot(grid[fi,col*2:col*2+2])
                    rows,xy,y,stats=embedding_cache[split,loss,fi]
                    mi=MODELS.index(loss);ci=int(c['class_indices'][fi])
                    pred=c['scores'][mi,rows,ci]>=c['thresholds'][mi,ci]
                    negative=y==0;positive=y==1
                    ax.scatter(xy[negative,0],xy[negative,1],s=13,facecolors='none',edgecolors=ORANGE,linewidths=.8,alpha=.85)
                    ax.scatter(xy[positive,0],xy[positive,1],s=14,color=NAVY,alpha=.9,linewidths=0)
                    fn=positive&~pred;fp=negative&pred
                    ax.scatter(xy[fn,0],xy[fn,1],s=19,marker='x',color=INK,linewidths=.7)
                    ax.scatter(xy[fp,0],xy[fp,1],s=21,marker='+',color=ORANGE,linewidths=.9)
                    case,letter=(b,'B') if fi==0 else (a,'A')
                    if case['row'] is not None:
                        position=int(np.flatnonzero(rows==case['row'])[0])
                        px,py=xy[position]
                        ax.scatter([px],[py],s=125,facecolors='none',edgecolors=INK,linewidths=1.2)
                        ax.annotate(letter,(px,py),xytext=(9,9),textcoords='offset points',weight='bold',fontsize=10,
                            bbox={'facecolor':'white','edgecolor':'none','alpha':.9,'pad':1})
                    group='head' if fi==0 else 'tail'
                    ax.set_title(f'{loss.upper()} | {finding}\nS(original) = {stats["silhouette_original"]:+.3f}',fontsize=9)
                    ax.set_xticks([]);ax.set_yticks([])
                    for spine in ax.spines.values():spine.set_visible(False)
                    if col==0:ax.set_ylabel(f'{group.title()} | {stats["positives"]}+ / {stats["negatives"]}−',color=GROUP_STYLES[group][0])
            ia=fig.add_subplot(grid[2,0]);ta=fig.add_subplot(grid[2,1:3])
            ib=fig.add_subplot(grid[2,3]);tb=fig.add_subplot(grid[2,4:6])
            show_case(ia,ta,c,cm,a,models,'A | Tail recovery candidate')
            show_case(ib,tb,c,cm,b,models,'B | Head loss candidate')
            handles=[Line2D([],[],marker='o',linestyle='none',color=NAVY,label='Dataset positive'),
                Line2D([],[],marker='o',linestyle='none',markerfacecolor='none',color=ORANGE,label='Dataset negative'),
                Line2D([],[],marker='x',linestyle='none',color=INK,label='FN'),
                Line2D([],[],marker='+',linestyle='none',color=ORANGE,label='FP')]
            fig.legend(handles=handles,ncol=4,loc='outside lower center',fontsize=8)
            fig.suptitle(f'{split.title()} | Finding-conditioned features and linked X-rays\n'
                'Seed 42 review; per-class internal-validation thresholds; each embedding has independent axes',fontsize=11)
            save(fig,f'{split}_linked_{name}')
        # A separate full case sheet includes reverse cases and persistent misses.
        fig=plt.figure(figsize=(12,17),layout='constrained');grid=fig.add_gridspec(4,4)
        for i,case in enumerate(cm['cases']):
            row=i//2;col=(i%2)*2
            ia=fig.add_subplot(grid[row,col]);ta=fig.add_subplot(grid[row,col+1])
            show_case(ia,ta,c,cm,case,MODELS,f'{case["finding"]}\n{case["event"]} (eligible n={case["cohort_eligible_count"]})')
        fig.suptitle(f'{split.title()} | Paired case review, including reverse and persistent errors\n'
            'Cases defined using BCE/Hill/APL; all five model decisions shown; deterministic samples, not final paper cases',fontsize=11)
        save(fig,f'{split}_case_sheet')
    with (PUBLIC/'silhouette.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(all_rows[0]));w.writeheader();w.writerows(all_rows)
    write_json(PUBLIC/'feature_replay_audit.json',feature_audits)
    render_case_cards()
    write_json(PUBLIC/'status.json',dict(status='completed',models=MODELS,splits=SPLITS,findings=FINDINGS,
        embedding_panels=20,linked_figures=4,case_sheets=2,enlarged_case_cards=4,silhouette_rows=len(all_rows),
        real_images_included=True,patient_identifiers_in_public_tables=False,uploaded_images=False,
        final_paper_cases_selected=False,primary_metrics_modified=False,
        caveat='Exploratory balanced patient samples. Silhouette in original L2-normalized query feature space; not proof of equivalent model performance.'))
    print('Completed actual linked review figures and case sheets.',flush=True)


if __name__=='__main__':main()
