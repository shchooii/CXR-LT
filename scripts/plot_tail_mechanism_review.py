"""All eight Tail findings: AP accounting and paired PR/conditional score ECDF.

Frozen seed42 scores; internal-validation per-class thresholds; no test fitting.
"""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/ml4h-threshold-mpl')
import csv,json,hashlib
from pathlib import Path
import sys,textwrap
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics import precision_recall_curve,average_precision_score
from scripts.analyze_threshold_fit_source import load,LOSSES,PRIMARY
from scripts.threshold_analysis import GROUPS
from scripts.paper_plot_style import apply_style,NAVY,GRAY,INK,BLUE,ORANGE

OUT=ROOT/'reports/ml4h_findings/visualizations/04_tail_mechanisms'
DIAG=ROOT/'reports/ml4h_findings/analyses/loss_ranking_diagnosis/class_diagnostics.csv'
PAIRS=(('hill','apl'),('focal','cb'),('db','asl'),('ral','mfm'),('pgl','dr'))
PANELS=(('bce','hill','apl'),('pgl','dr'),('focal','cb','db'),('asl','ral','mfm'))
DISPLAY={}

def write_csv(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def save(fig,name,book,png=True):
    fig.canvas.draw()
    fonts=[t.get_fontsize() for t in fig.findobj(plt.Text) if t.get_visible() and t.get_text()]
    assert min(fonts)>=8
    fig.savefig(OUT/f'{name}.pdf',bbox_inches=None)
    if png:fig.savefig(OUT/f'{name}.png',dpi=300,bbox_inches=None)
    book.savefig(fig,bbox_inches=None);plt.close(fig)

def main():
    OUT.mkdir(parents=True,exist_ok=True);apply_style(8)
    df=pd.read_csv(DIAG);sources=[];ap_rows=[];operating=[];cdf_rows=[];pr_rows=[]
    class_indices=list(GROUPS['tail']);thresholds={};book_counts={}
    for split in ('development','test'):
        bundles={};curves={};cdf={};stats={}
        for loss in LOSSES:
            a=json.loads((PRIMARY/loss/'audit.json').read_text());thresholds[loss]=np.asarray(a['thresholds']['per_class'],dtype=np.float32)
            b,source=load(loss,split,a['checkpoint_sha256']);sources.append(source);bundles[loss]=b
            if loss!='bce':
                for key in ('dicom_id','subject_id','labels','class_names'):
                    np.testing.assert_array_equal(b[key],bundles['bce'][key])
            for c in class_indices:
                finding=str(b['class_names'][c]);y=b['labels'][:,c].astype(bool);p=b['scores'][:,c]
                precision,recall,_=precision_recall_curve(y,p,drop_intermediate=True)
                ap=float(average_precision_score(y,p));curves[loss,c]=(recall,precision)
                reference=df[(df.loss==loss)&(df.split==split)&(df.finding==finding)].iloc[0]
                assert abs(ap-reference.ap)<1e-10
                t=thresholds[loss][c];pred=p>=t;tp=int((y&pred).sum());fp=int((~y&pred).sum());fn=int((y&~pred).sum())
                for key,value in [('tp',tp),('fp',fp),('fn',fn)]:assert value==reference[key]
                s=dict(loss=loss,split=split,finding=finding,ap=ap,threshold=float(t),
                    prevalence=float(y.mean()),positives=int(y.sum()),negatives=int((~y).sum()),
                    tp=tp,fp=fp,fn=fn,recall=tp/int(y.sum()),fpr=fp/int((~y).sum()),
                    precision=tp/(tp+fp) if tp+fp else 0.,f1=2*tp/(2*tp+fp+fn),
                    threshold_source='internal_validation',seed=42,evaluation_batch=20)
                stats[loss,c]=s;operating.append(s)
                for x,z in zip(recall,precision):
                    pr_rows.append(dict(loss=loss,split=split,finding=finding,recall=float(x),precision=float(z)))
                grid=np.linspace(0,1,1001);values=[]
                for label,mask in [('positive',y),('negative',~y)]:
                    sorted_scores=np.sort(p[mask]);f=np.searchsorted(sorted_scores,grid,side='right')/len(sorted_scores);values.append(f)
                    for x,z in zip(grid,f):cdf_rows.append(dict(loss=loss,split=split,finding=finding,label=label,score=float(x),cdf=float(z)))
                cdf[loss,c]=(grid,*values)
        names=[str(bundles['bce']['class_names'][c]) for c in class_indices]
        # Fixed group order throughout: no sorting by observed benefit.
        counts=np.array([int(df[(df.loss=='bce')&(df.split==split)&(df.finding==n)].iloc[0].internal_train_positives) for n in names])
        delta_limit=max(abs(float(df[(df.split==split)&(df.group=='tail')].delta_ap_vs_bce.min())),abs(float(df[(df.split==split)&(df.group=='tail')].delta_ap_vs_bce.max())))*100*1.15
        with PdfPages(OUT/f'{split}_tail_ap_all_losses.pdf') as book:
            for pair in PAIRS:
                fig,axes=plt.subplots(1,3,figsize=(6.5,3.8),sharey=True,
                    gridspec_kw={'width_ratios':[1,1.2,1.2]},layout='constrained')
                y=np.arange(8);axes[0].barh(y,counts,color=GRAY,height=.48)
                axes[0].set_xlim(0,max(counts)*1.4);axes[0].set_yticks(y,labels=[textwrap.fill(n,19) for n in names]);axes[0].invert_yaxis()
                axes[0].set_xlabel('Training positives');axes[0].set_title('Internal train',fontsize=9)
                for i,v in enumerate(counts):axes[0].text(v+max(counts)*.04,i,str(v),va='center',fontsize=8)
                for ax,loss in zip(axes[1:],pair):
                    delta=np.array([(stats[loss,c]['ap']-stats['bce',c]['ap'])*100 for c in class_indices]);mean=float(delta.mean())
                    ax.axvline(0,color=INK,lw=.7);ax.barh(y,delta,color=[BLUE if v>=0 else ORANGE for v in delta],height=.48)
                    ax.set_xlim(-delta_limit,delta_limit);ax.set_xlabel('ΔAP vs BCE (pp)')
                    ax.set_title(f'{DISPLAY.get(loss,loss.upper())}\nMean Δ = {mean:+.3f} pp',fontsize=9)
                    for i,v in enumerate(delta):
                        ax.text(v+(.18 if v>=0 else -.18),i,f'{v:+.2f}',va='center',ha='left' if v>=0 else 'right',fontsize=8)
                        ap_rows.append(dict(split=split,loss=loss,finding=names[i],internal_train_positives=int(counts[i]),
                            ap=stats[loss,class_indices[i]]['ap'],bce_ap=stats['bce',class_indices[i]]['ap'],
                            delta_ap_pp=float(v),contribution_to_tail_mean_delta_pp=float(v/8)))
                    ax.tick_params(axis='y',length=0)
                fig.suptitle(f'{split.title()} | All eight Tail findings',fontsize=9)
                save(fig,f'{split}_tail_ap_{"_".join(pair)}',book,png=pair in (PAIRS[0],PAIRS[-1]))
        book_counts[f'{split}_tail_ap_all_losses.pdf']=len(PAIRS)
        with PdfPages(OUT/f'{split}_tail_pr_scores_all_losses.pdf') as book:
            for c in class_indices:
                finding=str(bundles['bce']['class_names'][c]);slug=finding.lower().replace(' ','_')
                for models in PANELS:
                    fig,axes=plt.subplots(len(models),2,figsize=(6.5,2.08*len(models)+.38),squeeze=False,layout='constrained')
                    for i,loss in enumerate(models):
                        ax,dist=axes[i];s=stats[loss,c];r,p=curves[loss,c];rb,pb=curves['bce',c]
                        if loss!='bce':ax.plot(rb,pb,color=INK,ls='--',lw=1.2,label='BCE')
                        ax.plot(r,p,color=INK if loss=='bce' else BLUE,lw=1.35,label=loss.upper());ax.axhline(s['prevalence'],color=GRAY,ls=':',lw=.7)
                        ax.scatter(s['recall'],s['precision'],marker='D',s=26,color=INK if loss=='bce' else BLUE,zorder=4)
                        ax.set(xlim=(0,1),ylim=(0,1),xlabel='Recall',ylabel='Precision')
                        ax.set_title(f'{DISPLAY.get(loss,loss.upper())} | AP={s["ap"]:.3f}',fontsize=9)
                        ax.legend(loc='upper right',fontsize=8)
                        ax.text(.98,.68,f'At validation threshold:\nR={s["recall"]:.3f}, P={s["precision"]:.3f}\nFPR={s["fpr"]:.3f}',
                            transform=ax.transAxes,ha='right',va='top',fontsize=8,
                            bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=1))
                        grid,pos,neg=cdf[loss,c]
                        dist.step(grid,pos,where='post',color=BLUE,lw=1.4,label='Label positive')
                        dist.step(grid,neg,where='post',color=ORANGE,lw=1.4,ls='--',label='Label negative')
                        dist.axvline(s['threshold'],color=INK,ls=':',lw=1)
                        dist.set(xlim=(0,1),ylim=(0,1.02),xlabel='Predicted score',ylabel='Within-label cumulative fraction')
                        dist.set_title(f'Internal-val threshold = {s["threshold"]:.2f}',fontsize=9)
                        dist.legend(loc='lower right',fontsize=8)
                    fig.suptitle(f'{split.title()} | {finding}\nFull split: {s["positives"]:,} positive / {s["negatives"]:,} negative',fontsize=9)
                    save(fig,f'{split}_{slug}_pr_scores_{"_".join(models)}',book,png=models==PANELS[0])
                print(f'[PLOTTED] {split} {finding}: all11 PR/score panels',flush=True)
        book_counts[f'{split}_tail_pr_scores_all_losses.pdf']=8*len(PANELS)
    write_csv('tail_ap_decomposition.csv',ap_rows);write_csv('operating_points.csv',operating)
    write_csv('pr_curve_points.csv',pr_rows);write_csv('conditional_score_cdf.csv',cdf_rows)
    assert len(ap_rows)==len(PAIRS)*32 and len(operating)==176 and len(cdf_rows)==352352
    for r in ap_rows:
        values=[x['delta_ap_pp'] for x in ap_rows if (x['split'],x['loss'])==(r['split'],r['loss'])]
        assert len(values)==8
    status=dict(status='completed',seed=42,evaluation_batch=20,losses=LOSSES,tail_findings=names,
        splits=['development','test'],ap_rows=len(ap_rows),operating_points=176,cdf_rows=len(cdf_rows),
        visualized_losses=list(dict.fromkeys(loss for group in PANELS for loss in group)),
        pr_curve_rows=len(pr_rows),books=book_counts,width_inches=6.5,minimum_font_pt=8,
        threshold_source='internal_validation',test_fitting=False,raw_patient_predictions_included=False,
        sources=sources,diagnostic_source_sha256=hashlib.sha256(DIAG.read_bytes()).hexdigest(),
        note='PR uses full evaluation prevalence, exact AP and operating points. ECDF shown on a fixed .001 grid; '
        'each label group normalized separately. No optimal threshold selected on dev/test. '
        'No calibration experiment or causal mechanism proof; model panels explain descriptive differences.')
    (OUT/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    print('Completed review books: '+str(book_counts),flush=True)

if __name__=='__main__':main()
