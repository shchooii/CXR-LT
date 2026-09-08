"""Validate publication figures, refresh proof PDFs, and add layer threshold view."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/ml4h-threshold-mpl')
from pathlib import Path
import json,hashlib,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import fitz
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scripts.paper_plot_style import apply_style,POLICY_STYLES,STYLE_VERSION

VIS=ROOT/'reports/ml4h_findings/visualizations'

def combine(folder,name,files):
    out=fitz.open()
    for f in files:
        with fitz.open(folder/f) as src:out.insert_pdf(src)
    out.save(folder/name);out.close()

def main():
    layer=VIS/'05_layer_representatives';sel=json.loads((layer/'selection.json').read_text())
    reps=list(sel['representatives'].values());apply_style(8)
    df=pd.read_csv(VIS/'01_threshold/six_policies/metrics.csv')
    policies=list(POLICY_STYLES)
    labels=['Fixed .5','Global micro','Global macro','Group micro','Group macro','Per-class']
    for group in ('all','head','tail'):
        fig,axes=plt.subplots(2,2,figsize=(6.5,4.6),sharey='row',layout='constrained')
        for i,metric in enumerate(('macro_f1','micro_f1')):
            for j,split in enumerate(('development','test')):
                ax=axes[i,j]
                for k,policy in enumerate(policies):
                    color,marker,filled=POLICY_STYLES[policy]
                    values=[float(df[(df.loss==loss)&(df.split==split)&(df.group==group)&(df.metric==metric)&(df.policy==policy)].value.iloc[0]) for loss in reps]
                    ax.plot(np.arange(5)+(k-2.5)*.1,values,linestyle='none',marker=marker,markersize=3.8,
                        color=color,markerfacecolor=color if filled else 'white',markeredgewidth=.9,label=labels[k])
                ax.set_xticks(np.arange(5),[f'L{k}\n{loss.upper()}' for k,loss in enumerate(reps)],fontsize=8)
                ax.set_ylim(0,1);ax.set_ylabel('Macro-F1' if i==0 else 'Micro-F1',fontsize=8)
                ax.set_title(split.title(),fontsize=9);ax.grid(axis='y',linewidth=.5)
        handles,names=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,names,ncol=3,loc='outside lower center',fontsize=8,columnspacing=1.2,handletextpad=.3)
        fig.suptitle(f'{group.title()} | Layer representatives | Internal-validation thresholds',fontsize=9)
        for ext in ('pdf','png'):fig.savefig(layer/f'layer_threshold_{group}.{ext}',dpi=300,bbox_inches=None)
        plt.close(fig)
    combine(layer,'QUICK_LAYER_REVIEW.pdf',['test_tail_ap_focal_cb.pdf','test_tail_ap_apl_mfm.pdf',
        'test_pleural_thickening_pr_scores_bce_focal_cb.pdf','test_pleural_thickening_pr_scores_apl_mfm.pdf','layer_threshold_tail.pdf'])
    full=VIS/'04_tail_mechanisms'
    combine(full,'QUICK_REVIEW.pdf',['test_tail_ap_hill_apl.pdf','test_pleural_thickening_pr_scores_bce_hill_apl.pdf',
        'test_subcutaneous_emphysema_pr_scores_bce_hill_apl.pdf','test_pneumoperitoneum_pr_scores_bce_hill_apl.pdf'])
    paper=VIS/'03_linked_review/paper'
    combine(paper,'actual_size_review.pdf',[f'{split}_{stem}.pdf' for split in ('development','test')
        for stem in ('tsne_bce_hill_apl','tsne_bce_pgl_dr','linked_cases')])
    for folder in (layer,full,paper):
        records=[]
        for path in folder.glob('*.pdf'):
            with fitz.open(path) as doc:
                for page in doc:
                    assert abs(page.rect.width-468)<.1,path
                    spans=[s for b in page.get_text('dict')['blocks'] if 'lines' in b for l in b['lines'] for s in l['spans']]
                    assert min(s['size'] for s in spans)>=7.99,path
                records.append(dict(file=path.name,pages=len(doc)))
        (folder/'validation.json').write_text(json.dumps(dict(status='passed',style_version=STYLE_VERSION,
            width_inches=6.5,min_font_pt=8,pdfs=records),indent=2)+'\n')
    old=ROOT/'reports/web_gpt_handoff/ml4h_handoff_20260906_102645'
    unchanged=[]
    for current,previous in [(full/'operating_points.csv',old/'07_visualizations/tail_mechanisms/operating_points.csv'),
            (full/'tail_ap_decomposition.csv',old/'07_visualizations/tail_mechanisms/tail_ap_decomposition.csv'),
            (full/'pr_curve_points.csv',old/'07_visualizations/tail_mechanisms/pr_curve_points.csv'),
            (full/'conditional_score_cdf.csv',old/'07_visualizations/tail_mechanisms/conditional_score_cdf.csv'),
            (VIS/'03_linked_review/silhouette.csv',old/'07_visualizations/linked_features/silhouette.csv')]:
        a=hashlib.sha256(current.read_bytes()).hexdigest();assert a==hashlib.sha256(previous.read_bytes()).hexdigest()
        unchanged.append(dict(path=str(current),sha256=a))
    (layer/'style_data_audit.json').write_text(json.dumps(dict(status='passed',unchanged=unchanged),indent=2)+'\n')
    print('Layer threshold figures and updated-color review PDFs completed; metrics hashes unchanged.')

if __name__=='__main__':main()
