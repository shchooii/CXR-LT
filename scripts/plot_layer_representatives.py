"""Approved adapted IEEE Access taxonomy; representative rule uses internal val.

L2 is explicitly broadened to class-level objectives, with frequency/ranking
subtypes. No model is retrained or reselected within its frozen HPO campaign.
"""
import csv,json,hashlib
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import scripts.plot_tail_mechanism_review as plot

LAYERS={
    'L0':('Baseline',('bce',)),
    'L1':('Instance-level focusing',('hill','focal')),
    'L2':('Class-level objectives',('cb','db','dr')),
    'L3':('Positive-negative asymmetric objectives',('asl','apl','ral')),
    'L4':('Frequency and confidence modulation combined',('mfm','pgl')),
}
OUT=ROOT/'reports/ml4h_findings/visualizations/05_layer_representatives'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    evidence=ROOT/'reports/web_gpt_handoff/ml4h_handoff_20260906_102645/02_current_evidence/frozen_winners_summary.csv'
    with evidence.open() as f:source=list(csv.DictReader(f))
    scores={r['loss']:float(r['validation_map']) for r in source}
    assert len(scores)==11 and all(r['selection_metric']=='val_map_macro' for r in source)
    rows=[];representatives={}
    for layer,(name,members) in LAYERS.items():
        chosen=max(members,key=lambda m:scores[m]);representatives[layer]=chosen
        for loss in members:
            subtype=('ranking' if loss=='dr' else 'frequency') if layer=='L2' else ''
            rows.append(dict(layer=layer,category=name,loss=loss,subtype=subtype,
                internal_validation_macro_map=scores[loss],representative=loss==chosen))
    with (OUT/'taxonomy.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    record=dict(taxonomy_user_confirmed=True,confirmation='확장 L2로 정리',
        represents='adaptation of prior IEEE Access intervention taxonomy, not network layers or a performance hierarchy',
        L2_change='Class-level objectives: CB/DB frequency-aware, DR within-class batch ranking. DR has no frequency weights.',
        L4_change='MFM is the standalone COMIC component, not full COMIC; PGL is an explicitly adapted composite category.',
        selection_rule='highest internal-validation macro-mAP among frozen models in each category',
        selection_rule_scope='figure representatives only, not changed HPO/checkpoints',
        selected_after_test_results_already_seen=True,represents_entire_category_performance=False,
        representatives=representatives,additional_comparisons=['dr','pgl','hill'],
        final_paper_placement_selected=False,new_representative_tsne_completed=False,
        source=str(evidence),source_sha256=hashlib.sha256(evidence.read_bytes()).hexdigest())
    (OUT/'selection.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    reps=list(representatives.values());assert reps==['bce','focal','cb','apl','mfm']
    plot.OUT=OUT;plot.PAIRS=(('focal','cb'),('apl','mfm'))
    plot.PANELS=(('bce','focal','cb'),('apl','mfm'))
    plot.DISPLAY={loss:f'{layer} | {loss.upper()}' for layer,loss in representatives.items()}
    plot.main()
    # Books contain representatives only; do not retain a misleading all-loss name.
    status=json.loads((OUT/'status.json').read_text());renamed={}
    for old,count in status['books'].items():
        new=old.replace('all_losses','layer_representatives');(OUT/old).rename(OUT/new);renamed[new]=count
    status['books']=renamed;(OUT/'status.json').write_text(json.dumps(status,indent=2)+'\n')

if __name__=='__main__':main()
