"""CPU-only supplemental A/B/C analysis of frozen seed42 batch20 scores.

No inference, training, primary threshold edits, or case selection.
Run with --release-root pointing to the legitimately available local v2.0.0
release. Private identifiers are used only in memory; never written to output.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.cxr_group_profiles import OVERVIEW_9_11_6, PROFILE

OUT = ROOT / 'reports/ml4h_findings/analyses/paired_label_recall_ap_20260907'
AUDITS = ROOT / 'reports/ml4h_findings/visualizations/01_threshold/six_policies'
PRIOR = ROOT / 'reports/ml4h_findings/analyses/overview_group_revision_20260906'
SCATTER = ROOT / 'reports/ml4h_findings/analyses/dev_lung_decision_scatter_20260906'
LOSSES = ('bce', 'hill', 'focal', 'cb', 'db', 'asl', 'apl', 'ral', 'mfm', 'pgl', 'dr')
GROUPS = {'all': tuple(range(26)), **OVERVIEW_9_11_6}
TARGET_TENTHS = (1, 2, 4, 6, 8)
INPUTS = []


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def put(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def csv(name, rows):
    p = OUT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(p, index=False, na_rep='NA', float_format='%.17g')
    return frame


def record(path, alias):
    INPUTS.append({'logical_source': alias, 'sha256': sha(path), 'bytes': Path(path).stat().st_size})


def read_bundle(loss, split):
    audit_path = AUDITS / loss / 'audit.json'
    a = json.loads(audit_path.read_text())
    p = ROOT / f'save/analysis_predictions/basic/{loss}/seed_42/checkpoint_{a["checkpoint_sha256"]}/batch_20/{split}.npz'
    meta = json.loads(p.with_suffix('.json').read_text())
    assert meta['evaluation_batch_size'] == 20 and meta['status'] == 'completed'
    h = sha(p)
    assert h == meta['bundle_sha256']
    snapshot = json.loads((OUT / 'protocol.json').read_text())['sources']
    s = next(x for x in snapshot if x['logical_source'] == f'frozen_scores/{loss}/{split}')
    assert h == s['bundle_sha256'] and sha(p.with_suffix('.json')) == s['metadata_sha256']
    s = next(x for x in snapshot if x['logical_source'] == f'frozen_audit/{loss}')
    assert sha(audit_path) == s['sha256'] and a['checkpoint_sha256'] == s['checkpoint_sha256']
    INPUTS.append({'logical_source': f'frozen_scores/{loss}/{split}', 'sha256': h,
                   'checkpoint_sha256': a['checkpoint_sha256'], 'bytes': p.stat().st_size})
    with np.load(p, allow_pickle=False) as z:
        b = {k: z[k] for k in ('scores', 'labels', 'dicom_id', 'subject_id', 'class_names')}
    assert np.isfinite(b['scores']).all()
    assert np.isin(b['labels'], [0, 1]).all()
    assert b['scores'].dtype == np.float32
    assert np.unique(b['dicom_id']).size == len(b['dicom_id'])
    return b, a


def match(b, ref):
    for key in ('dicom_id', 'subject_id', 'class_names', 'labels'):
        assert np.array_equal(b[key], ref[key]), f'Bundle mismatch: {key}'


def group(c):
    return next(g for g, indices in OVERVIEW_9_11_6.items() if c in indices)


def divide(a, b):
    return float(a / b) if b else 0.0


def binary(y, s, threshold, ap=False):
    valid = np.isin(y, [0, 1]) & np.isfinite(s)
    y, s = y[valid], s[valid]
    p, n = int((y == 1).sum()), int((y == 0).sum())
    if not len(y) or not np.isfinite(threshold):
        return dict(positive_support=p, negative_support=n, observed_support=len(y),
                    tp=np.nan, fp=np.nan, fn=np.nan, tn=np.nan, precision=np.nan,
                    recall=np.nan, f1=np.nan, fp_per_1000_negatives=np.nan,
                    predicted_positive_fraction=np.nan, ap=np.nan)
    pred, pos = s >= threshold, y == 1
    tp, fp = int((pred & pos).sum()), int((pred & ~pos).sum())
    fn, tn = p - tp, n - fp
    result = dict(positive_support=p, negative_support=n, observed_support=len(y),
                  tp=tp, fp=fp, fn=fn, tn=tn, precision=divide(tp, tp + fp),
                  recall=divide(tp, p), f1=divide(2 * tp, 2 * tp + fp + fn),
                  fp_per_1000_negatives=1000 * fp / n if n else np.nan,
                  predicted_positive_fraction=(tp + fp) / len(y))
    if ap:
        result['ap'] = average_precision_score(y, s) if p and n else np.nan
    return result


def summarize(rows, keys, common_ap=False):
    d = pd.DataFrame(rows)
    out = []
    for vals, sub in d.groupby(keys, sort=False, dropna=False):
        if not isinstance(vals, tuple):
            vals = (vals,)
        for g, indices in GROUPS.items():
            a = sub[sub.class_index.isin(indices)]
            r = dict(zip(keys, vals))
            r.update(group=g, group_profile=PROFILE, label_count=len(a))
            for metric in ('precision', 'recall', 'f1', 'fp_per_1000_negatives', 'predicted_positive_fraction'):
                r[metric + '_class_mean'] = a[metric].mean()
                r[metric + '_valid_labels'] = int(a[metric].notna().sum())
            for metric in ('tp', 'fp', 'fn', 'tn', 'positive_support', 'negative_support'):
                r[metric + '_pooled'] = a[metric].sum(min_count=1)
            tp, fp, fn, tn = (r[x + '_pooled'] for x in ('tp', 'fp', 'fn', 'tn'))
            r.update(precision_pooled=divide(tp, tp + fp), recall_pooled=divide(tp, tp + fn),
                     f1_pooled=divide(2 * tp, 2 * tp + fp + fn),
                     fp_per_1000_negatives_pooled=1000 * fp / (fp + tn) if fp + tn else np.nan,
                     predicted_positive_fraction_pooled=divide(tp + fp, tp + fp + fn + tn))
            if common_ap:
                mask = a.common_ap_valid.astype(bool)
                r['common_ap_valid_labels'] = int(mask.sum())
                r['map_common_valid_labels'] = a.loc[mask, 'ap'].mean()
                r['common_ap_class_indices'] = ';'.join(str(c) for c in a.loc[mask, 'class_index'])
            out.append(r)
    return pd.DataFrame(out)


def with_bce_deltas(frame, keys, metrics):
    ref = frame[frame.loss == 'bce'][keys + metrics].rename(columns={m: 'bce_' + m for m in metrics})
    d = frame.merge(ref, on=keys, validate='many_to_one')
    for m in metrics:
        d['delta_vs_bce_' + m] = d[m] - d['bce_' + m]
    return d


def availability(release):
    manual_path = release / 'cxr-lt-2024/test_labeled_task2.csv'
    auto_path = ROOT / 'data/cxr-lt-2023/test.csv'
    if not manual_path.exists():
        put(OUT / 'availability.json', {'A': 'unavailable', 'reason': 'Existing local Task2 manual-report label file absent',
                                       'required': 'legitimate release manual labels with image/study correspondence', 'B': 'available', 'C': 'available'})
        return None
    record(manual_path, 'release_v2/cxr-lt-2024/test_labeled_task2.csv')
    record(auto_path, 'frozen_2023_test_annotation.csv')
    sums = dict((line.split()[1], line.split()[0]) for line in (release / 'SHA256SUMS.txt').read_text().splitlines())
    assert sha(manual_path) == sums['cxr-lt-2024/test_labeled_task2.csv']
    assert sha(auto_path) == sums['cxr-lt-2023/test.csv']
    d, t = pd.read_csv(manual_path), pd.read_csv(auto_path)
    classes = json.loads((AUDITS / 'bce/audit.json').read_text())['classes']
    # Public 2023 Table4 No Finding prevalence 37/406 equals released Normal.
    # Source confirms common 26-class report annotation provenance; no relabeling.
    assert 'Normal' in d and 'No Finding' not in d
    d = d.rename(columns={'Normal': 'No Finding'})
    for f in (d, t):
        f['study_norm'] = f.study_id.astype(str).str.removeprefix('s')
        f['dicom_id'] = f.dicom_id.astype(str)
    assert d.dicom_id.is_unique and d.study_norm.is_unique and t.dicom_id.is_unique
    j = d.merge(t, on='dicom_id', how='left', suffixes=('_m', '_a'), indicator=True, validate='one_to_one')
    assert (j['_merge'] == 'both').all()
    assert (j.study_norm_m == j.study_norm_a).all()
    assert (j.subject_id_m == j.subject_id_a).all()
    assert set(classes).issubset(d.columns)
    labels = d[classes].apply(pd.to_numeric, errors='coerce')
    assert labels.isin([0, 1]).all().all(), 'Preserve unknown labels rather than impute'
    selected = t[t.study_norm.isin(d.study_norm)]
    assert selected.groupby('study_norm')[classes].nunique(dropna=False).to_numpy().max() == 1
    view_counts = selected.groupby('study_norm').size()
    released_labels = labels.to_numpy(dtype=float)
    expanded_labels = d.set_index('study_norm').loc[selected.study_norm, classes].to_numpy(dtype=float)
    # Table4 published rates, independent coarse provenance check, not an ID/hash proof.
    table_manual = [.308,.116,.392,.182,.249,.071,.291,.054,.118,.047,.030,.015,.490,.049,.091,.081,.451,.047,.054,.086,.054,.059,.121,.103,.544,.081]
    support = []
    for c, name in enumerate(classes):
        rate = float((released_labels[:, c] == 1).mean())
        support.append(dict(class_index=c, finding=name, released_name='Normal' if name == 'No Finding' else name,
                            released_manual_positive=int((released_labels[:, c] == 1).sum()),
                            published_2023_table4_manual_rate=table_manual[c], actual_released_manual_rate=rate,
                            agrees_at_published_3_decimals=round(rate, 3) == table_manual[c]))
    assert all(x['agrees_at_published_3_decimals'] for x in support)
    csv('A/provenance_label_alignment.csv', support)
    info = dict(A='available_as_release_v2_2024_task2_report_label_sensitivity', B='available', C='available',
                manual_file='cxr-lt-2024/test_labeled_task2.csv', manual_sha256=sha(manual_path),
                release_manifest_match=True, manual_rows=len(d), matched_released_images=len(j),
                missing_released_images=0, duplicate_manual_images=0, duplicate_manual_studies=0,
                normalized_study_matches=len(j), subject_matches=len(j),
                study_normalization='remove literal s prefix only; validate study and patient on exact image join',
                studies=int(d.study_norm.nunique()), patients=int(d.subject_id.nunique()),
                primary_all_available_test_views_images=len(selected), added_views=len(selected)-len(d),
                studies_with_multiple_test_images=int((view_counts>1).sum()),
                views_per_study_histogram={str(k): int(v) for k,v in view_counts.value_counts().sort_index().items()},
                missing_selected_studies=0, all26_labels_binary=True, unknown_label_cells=0,
                main_unit='image, all available test views of selected report studies',
                official_release_unit='406 image rows, one per report study; source defines image predictions, not study score aggregation',
                secondary_unit='released_406_images, separately reported; not pooled with all-study views',
                no_finding_alignment='2024 Normal column mapped by name to 2023 No Finding; 37 manual positives and all26 label prevalences match published 2023 Table4 at three decimals',
                independent_2023_manual_artifact_found=False,
                exact_2023_vs_2024_manual_id_or_byte_equality='not independently verifiable without separate 2023 manual artifact; not assumed',
                sources=['https://physionet.org/content/cxr-lt-iccv-workshop-cvamd/2.0.0/',
                         'https://pmc.ncbi.nlm.nih.gov/articles/PMC11365790/'],
                interpretation='report annotation sensitivity on selected studies; not radiologist image rereading or training-noise causality')
    put(OUT / 'availability.json', info)
    print('A availability:', len(d), 'released images;', len(selected), 'all-study-view images', flush=True)
    return t, classes, [('all_available_study_views', selected, expanded_labels),
                        ('released_406_images', t.set_index('dicom_id').loc[d.dicom_id].reset_index(), released_labels)]


def stage_a(data):
    if data is None:
        return
    t, classes, cohorts = data
    ref, _ = read_bundle('bce', 'test')
    assert np.array_equal(ref['dicom_id'].astype(str), t.dicom_id.to_numpy())
    assert np.array_equal(ref['labels'], t[classes].to_numpy())
    mapping = {s: i for i, s in enumerate(ref['dicom_id'].astype(str))}
    supports, metrics = [], []
    indexed = []
    for name, frame, man in cohorts:
        ix = np.array([mapping[str(s)] for s in frame.dicom_id])
        auto = ref['labels'][ix]
        valid = np.isin(auto, [0, 1]) & np.isin(man, [0, 1])
        common = []
        for c, finding in enumerate(classes):
            v = valid[:, c]
            av, mv = auto[v, c], man[v, c]
            cv = (av==1).any() and (av==0).any() and (mv==1).any() and (mv==0).any()
            common.append(bool(cv))
            supports.append(dict(cohort=name, class_index=c, finding=finding, group=group(c),
                images=len(ix), studies=int(frame.study_norm.nunique()), patients=int(frame.subject_id.nunique()),
                paired_observed=int(v.sum()), automated_positive=int((av==1).sum()), automated_negative=int((av==0).sum()),
                manual_positive=int((mv==1).sum()), manual_negative=int((mv==0).sum()),
                automated_unknown=int((~np.isin(auto[:,c],[0,1])).sum()), manual_unknown=int((~np.isin(man[:,c],[0,1])).sum()),
                auto1_manual0=int(((av==1)&(mv==0)).sum()), auto0_manual1=int(((av==0)&(mv==1)).sum()),
                both1=int(((av==1)&(mv==1)).sum()), both0=int(((av==0)&(mv==0)).sum()),
                discordant=int((av!=mv).sum()), common_ap_valid=cv))
        indexed.append((name, ix, auto, man, valid, common))
    csv('A/support_and_discordance.csv', supports)
    for loss in LOSSES:
        b, audit = (ref, json.loads((AUDITS/'bce/audit.json').read_text())) if loss=='bce' else read_bundle(loss, 'test')
        match(b, ref)
        thresholds = np.asarray(audit['thresholds']['per_class'], dtype=np.float32)
        for cohort, ix, auto, man, valid, common in indexed:
            for c, finding in enumerate(classes):
                for version, label in [('automated',auto),('manual_report',man)]:
                    v = valid[:,c]
                    r = dict(cohort=cohort, split='test', loss=loss, class_index=c, finding=finding,
                             group=group(c), label_version=version, common_ap_valid=common[c],
                             threshold=float(thresholds[c]), checkpoint_sha256=audit['checkpoint_sha256'])
                    r.update(binary(label[v,c], b['scores'][ix[v],c], thresholds[c], ap=True))
                    metrics.append(r)
        print('A',loss,'done',flush=True)
    d = with_bce_deltas(pd.DataFrame(metrics), ['cohort','label_version','class_index'], ['ap','precision','recall','f1','tp','fp','fn','tn'])
    csv('A/paired_class_metrics.csv',d)
    g = summarize(metrics,['cohort','label_version','loss'],common_ap=True)
    g = with_bce_deltas(g,['cohort','label_version','group'],['map_common_valid_labels','f1_class_mean','recall_class_mean','precision_class_mean'])
    csv('A/paired_group_metrics.csv',g)
    auto = d[d.label_version=='automated']; man = d[d.label_version=='manual_report']
    j = auto.merge(man,on=['cohort','loss','class_index','finding','group'],suffixes=('_automated','_manual'),validate='one_to_one')
    columns = ['cohort','loss','class_index','finding','group']
    for m in ['ap','f1','precision','recall','tp','fp','fn','tn']:
        j['manual_minus_automated_'+m] = j[m+'_manual']-j[m+'_automated']
        j['change_in_delta_vs_bce_'+m] = j['delta_vs_bce_'+m+'_manual']-j['delta_vs_bce_'+m+'_automated']
        columns += ['manual_minus_automated_'+m,'change_in_delta_vs_bce_'+m]
    csv('A/paired_label_version_differences.csv',j[columns])


def stage_b():
    thresholds = []
    reference = None
    for loss in LOSSES:
        b, a = read_bundle(loss, 'internal_validation')
        if reference is None: reference = b
        match(b,reference)
        for c, finding in enumerate(b['class_names']):
            y,s = b['labels'][:,c],b['scores'][:,c]
            pos = np.sort(s[y==1])[::-1]
            for tenths in TARGET_TENTHS:
                k = (tenths*len(pos)+9)//10
                th = pos[k-1] if len(pos) else np.nan
                result = binary(y,s,th)
                unique = np.unique(s)
                higher = unique[unique>th]
                next_recall = float(((s[y==1]>=higher[0]).sum())/len(pos)) if len(higher) and len(pos) else np.nan
                if len(pos):
                    assert result['tp']*10 >= tenths*len(pos)
                    assert not len(higher) or int((s[y==1]>=higher[0]).sum())*10 < tenths*len(pos)
                row=dict(loss=loss,class_index=c,finding=str(finding),group=group(c),target_recall=tenths/10,
                         fit_split='internal_validation',threshold=float(th),selected_positive_order=k,
                         tie_all_count=int((s==th).sum()),tie_positive_count=int(((s==th)&(y==1)).sum()),
                         next_higher_unique_threshold=float(higher[0]) if len(higher) else np.nan,
                         next_higher_recall=next_recall,checkpoint_sha256=a['checkpoint_sha256'],
                         status='valid' if len(pos) else 'NA_no_positive_support')
                row.update({'validation_'+key:value for key,value in result.items()})
                thresholds.append(row)
        print('B fit',loss,'done',flush=True)
    csv('B/validation_recall_thresholds.csv',thresholds)
    put(OUT/'B/threshold_freeze.json',dict(frozen_at=datetime.now(timezone.utc).isoformat(),
         threshold_file_sha256=sha(OUT/'B/validation_recall_thresholds.csv'),
         application_started=False,policy='supplement_validation_recall_targeted',
         fit_split='internal_validation',rule='score >= threshold; entire ties; highest feasible unique threshold'))
    # Reload exactly serialized policies before looking at their dev/test outcomes.
    ths = pd.read_csv(OUT/'B/validation_recall_thresholds.csv',float_precision='round_trip')
    rows=[]
    for split in ['development','test']:
        ref=None
        for loss in LOSSES:
            b,a=read_bundle(loss,split)
            if ref is None: ref=b
            match(b,ref)
            for r in ths[ths.loss==loss].itertuples():
                th=np.float32(r.threshold)
                assert float(th)==r.threshold or np.isnan(th)
                c=r.class_index
                row=dict(split=split,loss=loss,class_index=c,finding=r.finding,group=group(c),
                         target_recall=r.target_recall,threshold=float(th),policy='supplement_validation_recall_targeted')
                row.update(binary(b['labels'][:,c],b['scores'][:,c],th))
                rows.append(row)
            print('B apply',split,loss,'done',flush=True)
    d=with_bce_deltas(pd.DataFrame(rows),['split','target_recall','class_index'],
                     ['precision','recall','f1','fp_per_1000_negatives','predicted_positive_fraction','tp','fp','fn','tn'])
    csv('B/frozen_recall_policy_class_metrics.csv',d)
    g=summarize(rows,['split','loss','target_recall'])
    g=with_bce_deltas(g,['split','target_recall','group'],
                     ['precision_class_mean','recall_class_mean','f1_class_mean','fp_per_1000_negatives_class_mean',
                      'precision_pooled','recall_pooled','f1_pooled','fp_per_1000_negatives_pooled'])
    csv('B/frozen_recall_policy_group_metrics.csv',g)
    csv('B/bce_apl_tail_all_targets.csv',g[(g.group=='tail')&g.loss.isin(['bce','apl'])])


def contribution(y,s):
    """Tie-block precision divided equally among positive examples, float64."""
    order=np.argsort(-s,kind='stable'); ss=s[order]; yy=(y[order]==1)
    ends=np.r_[np.flatnonzero(ss[:-1]!=ss[1:]),len(ss)-1]
    tp=np.cumsum(yy,dtype=np.int64)
    precisions=tp[ends]/(ends+1)
    lengths=np.diff(np.r_[-1,ends])
    precision=np.repeat(precisions,lengths)
    values=np.zeros(len(y),dtype=np.float64)
    npositive=int(yy.sum())
    if npositive: values[order]=np.where(yy,precision/npositive,0)
    return values


def saved_ap(audit,split,classes):
    p=Path(audit['original_evaluation_checks'][split]['metrics_path'])
    assert sha(p)==audit['original_evaluation_checks'][split]['metrics_sha256']
    record(p,f'original_evaluation/{audit["loss"]}/{split}')
    d=json.loads(p.read_text())['metrics']
    return np.array([d['test_class/'+str(c).replace(' ','_')+'_ap'] for c in classes])


def stage_c():
    import torch
    from torchmetrics.functional.classification import binary_average_precision
    torch.set_num_threads(2)
    record(ROOT/'model/cxr_base.py','evaluation_AP_implementation/model_cxr_base.py')
    ref,ra=read_bundle('bce','development')
    classes=ref['class_names']; labels=ref['labels']
    bcon=np.column_stack([contribution(labels[:,c],ref['scores'][:,c]) for c in range(26)])
    b_ap=saved_ap(ra,'development',classes)
    checks=[]; summaries=[]; apl=None; aa=None; acon=None
    def verify(loss,b,con,saved):
        for c,finding in enumerate(classes):
            y,s=b['labels'][:,c],b['scores'][:,c]
            ap_sk=float(average_precision_score(y,s))
            ap_tm=float(binary_average_precision(torch.from_numpy(s.copy()),torch.from_numpy(y.copy()).long()))
            ap_con=float(con[:,c].sum())
            assert abs(ap_con-ap_sk)<1e-12
            assert abs(ap_con-ap_tm)<1e-6 and abs(ap_con-saved[c])<1e-6
            checks.append(dict(loss=loss,class_index=c,finding=str(finding),contribution_sum=ap_con,
                               sklearn_ap=ap_sk,torchmetrics_ap=ap_tm,saved_primary_ap=saved[c],
                               error_vs_sklearn=ap_con-ap_sk,error_vs_torchmetrics=ap_con-ap_tm,
                               error_vs_saved=ap_con-saved[c]))
    verify('bce',ref,bcon,b_ap)
    for loss in LOSSES[1:]:
        b,a=read_bundle(loss,'development');match(b,ref)
        con=np.column_stack([contribution(labels[:,c],b['scores'][:,c]) for c in range(26)])
        ap=saved_ap(a,'development',classes);verify(loss,b,con,ap)
        for c,finding in enumerate(classes):
            delta=(con[:,c]-bcon[:,c])[labels[:,c]==1]
            gain,decline=delta[delta>0],delta[delta<0]
            row=dict(split='development',loss=loss,class_index=c,finding=str(finding),group=group(c),
                     positive_support=len(delta),positive_change_count=len(gain),negative_change_count=len(decline),
                     zero_change_count=int((delta==0).sum()),gain_sum=float(gain.sum()),loss_sum=float(decline.sum()),
                     net_sum=float(delta.sum()),median_all=float(np.median(delta)) if len(delta) else np.nan,
                     median_gain=float(np.median(gain)) if len(gain) else np.nan,
                     median_loss=float(np.median(decline)) if len(decline) else np.nan,
                     bce_contribution_sum=float(bcon[:,c].sum()),alternative_contribution_sum=float(con[:,c].sum()),
                     existing_ap_delta=float(ap[c]-b_ap[c]),error_vs_existing_ap_delta=float(delta.sum()-(ap[c]-b_ap[c])))
            assert abs(row['error_vs_existing_ap_delta'])<1e-6
            summaries.append(row)
        if loss=='apl': apl=b;aa=a;acon=con
        print('C',loss,'done',flush=True)
    csv('C/all260_contribution_change_summary.csv',summaries)
    csv('C/all286_ap_implementation_checks.csv',checks)
    src=SCATTER/'dev_lung_lesion_positive_scores.csv';record(src,'existing_370_anonymous_dev_positive_scores.csv')
    old=pd.read_csv(src,keep_default_na=False,float_precision='round_trip')
    private=ROOT/'save/analysis_reports/overview-tail-lung-lesion-seed42/dev_positive_random_key_mapping_private.json'
    mapping=json.loads(private.read_text())
    record(private,'server_only_existing_random_alias_mapping')
    row_index={mapping['image'][str(raw)]:i for i,raw in enumerate(ref['dicom_id']) if str(raw) in mapping['image']}
    assert len(row_index)==370 and set(row_index)==set(old.anonymous_image_key)
    c=list(classes).index('Lung Lesion'); out=[]
    assert int((labels[:,c]==1).sum())==370
    for r in old.to_dict('records'):
        i=row_index[r['anonymous_image_key']]
        assert labels[i,c]==r['dataset_label']==1
        for loss,b,a in [('bce',ref,ra),('apl',apl,aa)]:
            assert float(b['scores'][i,c])==r[loss+'_score']
            th=float(np.float32(a['thresholds']['per_class'][c]))
            assert th==r[loss+'_threshold']
            assert int(b['scores'][i,c]>=th)==r[loss+'_prediction']
            r[loss+'_outcome']='TP' if r[loss+'_prediction'] else 'FN'
        r.update(split='development',finding='Lung Lesion',group='tail',
                 bce_ap_contribution=float(bcon[i,c]),apl_ap_contribution=float(acon[i,c]),
                 delta_ap_contribution=float(acon[i,c]-bcon[i,c]),
                 dataset_colabel_count_excluding_target=int(labels[i].sum()-1),
                 clinical_interpretation='dataset labels; no independent image adjudication')
        out.append(r)
    csv('C/dev_lung_lesion_all370_contributions.csv',out)
    csv('C/retained_DEV_AB_contributions.csv',pd.DataFrame(out)[pd.DataFrame(out).case_alias.isin(['DEV-A','DEV-B'])])
    assert sum(r['case_alias'] in ['DEV-A','DEV-B'] for r in out)==2


def reused():
    p=PRIOR/'paired/group_transitions.csv';record(p,'existing_overview9_11_6_group_transitions.csv')
    d=pd.read_csv(p)
    sub=d[(d.split=='test')&(d.group=='tail')&(d.policy=='per_class')].copy()
    csv('reused/test_tail_all_loss_primary_transitions.csv',sub)
    expected={'apl':[5.52,7.23,.21,.47,2.30], 'asl':[5.06,7.66,.27,.45,1.44],
              'db':[11.36,5.90,1.26,.23,1.00], 'pgl':[14.49,7.12,2.56,.19,-2.00]}
    fields=['recovery_rate_positive_label_macro','new_miss_rate_positive_label_macro',
            'new_alarm_rate_negative_label_macro','resolved_alarm_rate_negative_label_macro','delta_f1_label_macro']
    checks=[]
    for loss, values in expected.items():
        row=sub[sub.loss==loss].iloc[0]
        for field,value in zip(fields,values):
            actual=100*float(row[field])
            checks.append(dict(loss=loss,metric=field,supplied_percent_or_pp=value,existing_percent_or_pp=actual,
                               matches_at_two_decimals=round(actual,2)==value))
    csv('reused/user_interpretation_numeric_checks.csv',checks)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--release-root',type=Path,required=True)
    args=parser.parse_args()
    assert (OUT/'protocol.json').exists()
    assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().split()[0]
    started=datetime.now(timezone.utc).isoformat()
    # Tie-block invariance is required for the analysis, not a new metric.
    y=np.array([1,0,1,0,1]);s=np.array([.8,.8,.4,.4,.1],dtype=np.float32)
    assert abs(contribution(y,s).sum()-average_precision_score(y,s))<1e-12
    perm=np.array([1,0,3,2,4]); assert np.array_equal(contribution(y,s)[perm],contribution(y[perm],s[perm]))
    data=availability(args.release_root)
    stage_a(data)
    stage_b()
    stage_c()
    reused()
    record(Path(__file__),'execution_code/paired_label_recall_ap.py')
    unique={r['logical_source']:r for r in INPUTS}
    put(OUT/'input_provenance.json',list(unique.values()))
    put(OUT/'execution.json',dict(started=started,finished=datetime.now(timezone.utc).isoformat(),
        status='completed',protocol_sha256=sha(OUT/'protocol.json'),stages=['A','B','C'],
        cpu_only=True,new_inference=False,new_training=False,primary_results_modified=False,
        A_status=json.loads((OUT/'availability.json').read_text())['A'],
        numerical_checks='all bundle identities/hashes, highest feasible recall thresholds, tie-preserving contributions and original AP assertions passed'))
    print('Completed A/B/C',flush=True)


if __name__=='__main__': main()
