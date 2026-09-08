"""Log approved aggregate sensitivity metrics only; no images/IDs/models."""
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    import wandb
    directory=ROOT/'reports/ml4h_findings/analyses/threshold_fit_source'
    status=json.loads((directory/'status.json').read_text())
    assert status['status']=='completed' and status['primary_results_unchanged']
    source=directory/'test_metrics.csv'
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    rows=list(csv.DictReader(source.open()))
    frozen=json.loads((ROOT/'save/orchestration/training/basic-v7-completion/campaign.json').read_text())['frozen_winners']
    checkpoint_hashes={r['loss']:r['checkpoint_sha256'] for r in rows}
    output=ROOT/'save/analysis_reports/threshold-fit-source-wandb'
    output.mkdir(parents=True,exist_ok=True)
    with wandb.init(entity='hoonwin02-seoul-national-university-ofscience-and-technology',
        project='CXR-LT',mode='online',id=f'threshold-source-s42-{digest[:12]}',resume='allow',
        name='threshold-source-sensitivity__seed42__batch20',job_type='posthoc-sensitivity',
        group='cxrlt-v2__threshold-source-sensitivity',dir=str(output),save_code=False,
        config={'seed':42,'batch_size':20,'fit_sources':status['fit_sources'],'evaluation_split':'test',
            'policies':status['policies'],'checkpoint_sha256':checkpoint_hashes,
            'loss_parameters':{loss:frozen[loss]['parameters'] for loss in status['losses']},
            'aggregate_csv_sha256':digest,'posthoc':True,'model_selection_changed':False,
            'interpretation':status['interpretation']},
        settings=wandb.Settings(quiet=True,disable_git=True)) as run:
        metrics={f"{r['loss']}/{r['fit_source']}/{r['policy']}/{r['group']}/{r['metric']}":float(r['value']) for r in rows}
        assert len(metrics)==1056
        run.summary.update(metrics)
        run.summary.update({'completed':True,'metric_count':1056,'primary_results_unchanged':True})
        receipt={'url':run.url,'run_id':run.id,'aggregate_csv_sha256':digest,'metric_count':1056,
            'mode':'online','raw_images_predictions_checkpoints_uploaded':False}
    (directory/'wandb_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
