"""Review every finding/loss/policy using existing audited batch-20 scores.

No inference, threshold refitting or representative case selection. Public
outputs contain aggregate counts only; image identities stay in prediction bundles.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MPLCONFIGDIR', '/tmp/ml4h-threshold-mpl')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib.pyplot as plt
from scripts.paper_plot_style import LOSS_ORDER, GROUP_STYLES, SCORE_CMAP, apply_style
from scripts.plot_threshold_review import POLICIES, LABELS
from scripts.threshold_analysis import GROUPS

SOURCE = ROOT / 'reports/ml4h_findings/visualizations/01_threshold/six_policies'
DEST = ROOT / 'reports/ml4h_findings/visualizations/02_class_review'


def write_csv(name, rows):
    with (DEST/name).open('w', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def divide(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b!=0)


def load(loss, split):
    audit=json.loads((SOURCE/loss/'audit.json').read_text())
    checkpoint=audit['checkpoint_sha256']
    path=ROOT/f'save/analysis_predictions/basic/{loss}/seed_42/checkpoint_{checkpoint}/batch_20/{split}.npz'
    manifest=json.loads(path.with_suffix('.json').read_text())
    assert manifest['status']=='completed' and manifest['evaluation_batch_size']==20
    assert manifest['checkpoint_sha256']==checkpoint and manifest['split']==split
    assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['bundle_sha256']
    with np.load(path, allow_pickle=False) as z:
        bundle={k:z[k] for k in ('scores','labels','dicom_id','class_names')}
    return bundle, audit, manifest['bundle_sha256']


def render(rows, classes):
    apply_style(font_size=8)
    order=[i for group in ('head','medium','tail') for i in GROUPS[group]]
    group_for={i:g for g,indices in GROUPS.items() for i in indices}
    lookup={(r['split'],r['policy'],r['loss'],r['class_index']):r for r in rows}
    for split in ('development','test'):
        for metric, title in [('f1','F1'),('fn_rate','False-negative rate'),('fp_rate','False-positive rate')]:
            fig,axes=plt.subplots(3,2,figsize=(14,17),layout='constrained')
            for ax,policy,label in zip(axes.flat,POLICIES,LABELS):
                values=np.array([[lookup[(split,policy,loss,c)][metric] for loss in LOSS_ORDER] for c in order])
                im=ax.imshow(values, cmap=SCORE_CMAP, vmin=0, vmax=1, aspect='auto', interpolation='nearest')
                ax.set_xticks(range(11),[loss.upper() for loss in LOSS_ORDER],rotation=45,ha='right')
                ax.set_yticks(range(26),[f'{group_for[c][0].upper()} | {classes[c]}' for c in order],fontsize=7)
                for tick,c in zip(ax.get_yticklabels(),order):
                    tick.set_color(GROUP_STYLES[group_for[c]][0])
                for boundary in (7.5,17.5): ax.axhline(boundary,color='white',linewidth=1.2)
                ax.set_title(label)
            fig.colorbar(im,ax=list(axes.flat),shrink=.5,label=title)
            fig.suptitle(f'{split.title()} | {title} | all 11 losses and 26 findings\nSeed 42, batch 20; validation-fitted thresholds; review',fontsize=11)
            for ext in ('png','pdf'):
                fig.savefig(DEST/f'{split}_{metric}.{ext}',dpi=300,bbox_inches='tight')
            plt.close(fig)


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    rows=[];changes=[];sources=[]
    aggregate=list(csv.DictReader((SOURCE/'metrics.csv').open()))
    aggregate={(r['loss'],r['split'],r['policy'],r['group'],r['metric']):float(r['value']) for r in aggregate}
    group_for={i:g for g,indices in GROUPS.items() for i in indices}
    for split in ('development','test'):
        base,base_audit,_=load('bce',split)
        for loss in LOSS_ORDER:
            bundle,audit,sha=load(loss,split)
            for key in ('dicom_id','labels','class_names'):
                np.testing.assert_array_equal(bundle[key],base[key])
            y=bundle['labels'].astype(bool);classes=bundle['class_names'].tolist()
            support=y.sum(axis=0);negative=(~y).sum(axis=0)
            sources.append(dict(loss=loss,split=split,checkpoint_sha256=audit['checkpoint_sha256'],bundle_sha256=sha))
            for policy in POLICIES:
                thresholds=np.asarray(audit['thresholds'][policy],dtype=np.float32)
                pred=bundle['scores']>=thresholds
                baseline=base['scores']>=np.asarray(base_audit['thresholds'][policy],dtype=np.float32)
                tp=(y&pred).sum(axis=0);fn=(y&~pred).sum(axis=0)
                fp=(~y&pred).sum(axis=0);tn=(~y&~pred).sum(axis=0)
                f1=divide(2*tp,2*tp+fp+fn)
                precision=divide(tp,tp+fp);recall=divide(tp,tp+fn)
                fnr=divide(fn,support);fpr=divide(fp,negative)
                for group,indices in [('all',list(range(26))),*GROUPS.items()]:
                    indices=list(indices)
                    macro=float(f1[indices].mean())
                    micro=float(divide(np.array(2*tp[indices].sum()),np.array((2*tp+fp+fn)[indices].sum())))
                    for name,value in [('macro_f1',macro),('micro_f1',micro)]:
                        assert abs(value-aggregate[(loss,split,policy,group,name)])<1e-12
                events={
                    'fn_recovered':(y&~baseline&pred).sum(axis=0),
                    'tp_lost':(y&baseline&~pred).sum(axis=0),
                    'fp_added':(~y&~baseline&pred).sum(axis=0),
                    'fp_removed':(~y&baseline&~pred).sum(axis=0),
                    'fn_persistent':(y&~baseline&~pred).sum(axis=0),
                }
                for c,finding in enumerate(classes):
                    common=dict(split=split,loss=loss,seed=42,evaluation_batch=20,policy=policy,
                                class_index=c,finding=finding,group=group_for[c])
                    rows.append(dict(common,threshold=float(thresholds[c]),positive_support=int(support[c]),
                        negative_support=int(negative[c]),tp=int(tp[c]),fn=int(fn[c]),fp=int(fp[c]),tn=int(tn[c]),
                        f1=float(f1[c]),precision=float(precision[c]),recall=float(recall[c]),
                        fn_rate=float(fnr[c]) if support[c] else float('nan'),
                        fp_rate=float(fpr[c]) if negative[c] else float('nan')))
                    changes.append(dict(common,reference='bce',positive_support=int(support[c]),
                                        negative_support=int(negative[c]),**{name:int(v[c]) for name,v in events.items()}))
            print(f'[REVIEW] {split} {loss}: all 26 findings, six policies verified',flush=True)
    assert len(rows)==11*26*6*2==len(changes)
    write_csv('class_metrics.csv',rows)
    write_csv('error_changes_vs_bce.csv',changes)
    render(rows,classes)
    status=dict(status='completed',seed=42,batch_size=20,losses=list(LOSS_ORDER),findings=26,
        splits=['development','test'],policies=list(POLICIES),metric_rows=len(rows),error_change_rows=len(changes),
        aggregate_f1_checks=1056,figures=6,sources=sources,
        thresholds_refitted=False,inference_run=False,representative_cases_selected=False,
        zero_denominator_rule='F1/precision/recall = 0; unsupported FN/FP rate = NaN',
        pending=['qualitative X-ray panels and point-image links','feature extraction, t-SNE and silhouette'])
    (DEST/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    print(json.dumps({k:status[k] for k in ('status','metric_rows','figures','aggregate_f1_checks')}))


if __name__=='__main__':main()
