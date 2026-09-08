"""Validate completed supplemental outputs without fitting or inference."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from paired_label_recall_ap import OUT, ROOT, AUDITS, LOSSES, sha, put, record


def main():
    result = {}
    a = pd.read_csv(OUT/'A/paired_class_metrics.csv', float_precision='round_trip')
    assert len(a)==2*2*11*26
    assert not a.duplicated(['cohort','label_version','loss','class_index']).any()
    for r in a.itertuples():
        assert r.tp+r.fn==r.positive_support and r.fp+r.tn==r.negative_support
        assert r.observed_support==r.positive_support+r.negative_support
        th=np.float32(json.loads((AUDITS/r.loss/'audit.json').read_text())['thresholds']['per_class'][r.class_index])
        assert r.threshold==float(th)
    result['A_rows']=len(a)
    result['A_fixed_primary_threshold_checks']=len(a)
    s=pd.read_csv(OUT/'A/support_and_discordance.csv')
    assert (s.both1+s.both0+s.auto1_manual0+s.auto0_manual1==s.paired_observed).all()
    assert (s.automated_positive+s.automated_negative==s.paired_observed).all()
    assert (s.manual_positive+s.manual_negative==s.paired_observed).all()
    result['A_unknown_label_cells']=int((s.automated_unknown+s.manual_unknown).sum())
    t=pd.read_csv(OUT/'B/validation_recall_thresholds.csv',float_precision='round_trip')
    assert len(t)==11*26*5
    assert (t.validation_recall>=t.target_recall).all()
    assert (t.next_higher_recall.dropna()<t.loc[t.next_higher_recall.notna(),'target_recall']).all()
    assert ((t.threshold>=0)&(t.threshold<=1)).all()
    f=json.loads((OUT/'B/threshold_freeze.json').read_text())
    assert sha(OUT/'B/validation_recall_thresholds.csv')==f['threshold_file_sha256']
    b=pd.read_csv(OUT/'B/frozen_recall_policy_class_metrics.csv',float_precision='round_trip')
    assert len(b)==11*26*5*2
    j=b.merge(t[['loss','class_index','target_recall','threshold']],on=['loss','class_index','target_recall'],suffixes=('','_fitted'),validate='many_to_one')
    assert np.array_equal(j.threshold,j.threshold_fitted)
    assert (b.tp+b.fn==b.positive_support).all() and (b.fp+b.tn==b.negative_support).all()
    assert np.allclose(b.f1,2*b.tp/(2*b.tp+b.fp+b.fn),atol=1e-14)
    g=pd.read_csv(OUT/'B/frozen_recall_policy_group_metrics.csv',float_precision='round_trip')
    assert len(g)==11*5*2*4
    for row in g.itertuples():
        subset=b[(b.split==row.split)&(b.loss==row.loss)&(b.target_recall==row.target_recall)]
        if row.group!='all': subset=subset[subset.group==row.group]
        for field in ['tp','fp','fn','tn']:
            assert subset[field].sum()==getattr(row,field+'_pooled')
        for field in ['f1','recall','precision','fp_per_1000_negatives']:
            assert abs(subset[field].mean()-getattr(row,field+'_class_mean'))<1e-10
    result.update(B_thresholds=len(t),B_applied_class_rows=len(b),B_group_rows=len(g),B_threshold_NA=int(t.threshold.isna().sum()))
    c=pd.read_csv(OUT/'C/all260_contribution_change_summary.csv',float_precision='round_trip')
    assert len(c)==260
    assert (c.positive_change_count+c.negative_change_count+c.zero_change_count==c.positive_support).all()
    assert np.allclose(c.gain_sum+c.loss_sum,c.net_sum,atol=1e-14)
    checks=pd.read_csv(OUT/'C/all286_ap_implementation_checks.csv')
    assert len(checks)==286 and checks.error_vs_saved.abs().max()<1e-6
    cases=pd.read_csv(OUT/'C/dev_lung_lesion_all370_contributions.csv',keep_default_na=False,float_precision='round_trip')
    assert len(cases)==370 and cases.anonymous_image_key.is_unique
    assert set(cases.case_alias)-{''}=={'DEV-A','DEV-B'}
    lung=c[(c.loss=='apl')&(c.finding=='Lung Lesion')].iloc[0]
    assert abs(cases.delta_ap_contribution.sum()-lung.net_sum)<1e-14
    for loss in ['bce','apl']:
        assert ((cases[loss+'_score']>=cases[loss+'_threshold']).astype(int)==cases[loss+'_prediction']).all()
    # Validate all370 existing projection values and co-label counts against
    # the existing dev annotation, keeping missing official views as UNKNOWN.
    raw=pd.read_csv(ROOT/'data/cxr-lt-2023/development.csv').set_index('dicom_id')
    private=ROOT/'save/analysis_reports/overview-tail-lung-lesion-seed42/dev_positive_random_key_mapping_private.json'
    mapping=json.loads(private.read_text())['image']; reverse={alias:raw_id for raw_id,alias in mapping.items()}
    classes=json.loads((AUDITS/'bce/audit.json').read_text())['classes']
    for r in cases.itertuples():
        entry=raw.loc[reverse[r.anonymous_image_key]]
        view=entry.ViewPosition if pd.notna(entry.ViewPosition) else 'UNKNOWN'
        assert view==r.view_position
        assert int(entry[classes].sum()-1)==r.dataset_colabel_count_excluding_target
    result.update(C_summary_rows=len(c),C_AP_verifications=len(checks),C_retained_positive_images=len(cases),
                  C_projection_metadata_checks=len(cases),C_unknown_projection_count=int((cases.view_position=='UNKNOWN').sum()),
                  max_AP_error_vs_saved=float(checks.error_vs_saved.abs().max()),
                  max_AP_error_vs_torchmetrics=float(checks.error_vs_torchmetrics.abs().max()))
    p=OUT/'reused/user_interpretation_numeric_checks.csv'
    assert pd.read_csv(p).matches_at_two_decimals.all()
    result['second_attachment_numeric_checks']=20
    # Frozen audit and metadata snapshot unchanged after entire analysis.
    protocol=json.loads((OUT/'protocol.json').read_text())
    verified=0
    for source in protocol['sources']:
        name=source['logical_source']
        if name.startswith('frozen_audit/'):
            loss=name.split('/')[1]; assert sha(AUDITS/loss/'audit.json')==source['sha256'];verified+=1
        elif name.startswith('frozen_scores/'):
            _,loss,split=name.split('/')
            audit=json.loads((AUDITS/loss/'audit.json').read_text())
            p=ROOT/f'save/analysis_predictions/basic/{loss}/seed_42/checkpoint_{audit["checkpoint_sha256"]}/batch_20/{split}.json'
            assert sha(p)==source['metadata_sha256'];verified+=1
    result['post_run_frozen_snapshot_checks']=verified
    result['status']='passed'
    put(OUT/'validation.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
