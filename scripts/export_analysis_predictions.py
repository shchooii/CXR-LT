#!/usr/bin/env python3
"""Retain local validation/dev/test probabilities for a frozen Basic seed-42 fit.

Separate from completed metric evaluations: never overwrite their outputs.
W&B receives progress/aggregate metadata only; NPZ bundles and image IDs stay local.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_basic_v7_completion as campaign
from scripts import run_tuned_tests as evaluation
from scripts.eval_frozen_predictions import _atomic_json, _atomic_npz, _sha256_file, _exclusive_lock

OUTPUT = ROOT / 'save/analysis_predictions/basic'
SPLITS = ('internal_validation','development','test')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--loss', required=True, choices=campaign.LOSSES)
    parser.add_argument('--gpu', default='0', choices=['0', '2', '3'])
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    args = parser.parse_args(argv)
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    os.environ['CXR_DISABLE_PRETRAINED'] = '1'
    import numpy as np
    import pandas as pd
    import torch
    import wandb
    import yaml
    from torch.utils.data import DataLoader
    from dataset.cxr_datamodule import split_train_validation_by_group
    from dataset.cxr_dataset import CxrDataset
    from dataset.transforms import get_transforms
    from model.cxr_model import CxrModel

    frozen = json.loads(campaign.CAMPAIGN_STATE.read_text())['frozen_winners'][args.loss]
    job = evaluation.discover_tuned_job(Path(frozen['source_state']),
        evaluation_root=campaign.EVALUATION_OUTPUT_ROOT, evaluation_split='test')
    assert job.seed == 42 and job.model == 'basic' and job.parameters == frozen['parameters']
    cfg_path = ROOT / 'config.yaml'
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg_sha = _sha256_file(cfg_path)
    data_cfg = copy.deepcopy(cfg['data']['datamodule_cfg'])
    data_cfg['data_dir'] = str(job.data_dir)
    for key in ('train_df_path','test_df_path','resized_cache_dir'):
        if data_cfg.get(key):
            data_cfg[key] = str((ROOT / data_cfg[key]).resolve())
    assert data_cfg['seed']==42 and data_cfg['val_split']==.1
    classes = list(data_cfg['classes'])
    frames = {}
    csv_paths = {}
    for split in args.splits:
        csv_path = Path(data_cfg['train_df_path']) if split=='internal_validation' else ROOT/f'data/cxr-lt-2023/{split}.csv'
        frame = pd.read_csv(csv_path)
        if split=='internal_validation':
            _, frame = split_train_validation_by_group(frame, classes,
                group_column=data_cfg['split_group'],val_split=data_cfg['val_split'],seed=42)
        frame=frame.reset_index(drop=True)
        assert len(frame)=={'internal_validation':26843,'development':36769,'test':75492}[split]
        assert frame.dicom_id.notna().all() and not frame.dicom_id.duplicated().any()
        assert frame.subject_id.notna().all()
        assert frame[classes].isin([0,1]).all().all()
        frames[split]=frame;csv_paths[split]=csv_path
    for i,left in enumerate(args.splits):
        for right in args.splits[i+1:]:
            assert not set(frames[left].subject_id)&set(frames[right].subject_id)
    batch_size=job.evaluation_batch_size
    assert batch_size == 20, 'The agreed analysis/evaluation protocol requires batch 20'
    output=OUTPUT/args.loss/'seed_42'/f'checkpoint_{job.checkpoint_sha256}'/'batch_20'
    output.mkdir(parents=True,exist_ok=True)
    pending=[]
    for split in args.splits:
        manifest=output/f'{split}.json';bundle=output/f'{split}.npz'
        expected={'split':split,'loss':args.loss,'seed':42,'checkpoint_sha256':job.checkpoint_sha256,
                  'config_sha256':cfg_sha,'source_csv_sha256':_sha256_file(csv_paths[split]),
                  'samples':len(frames[split]),'classes':classes,'evaluation_batch_size':batch_size}
        if manifest.exists():
            saved=json.loads(manifest.read_text())
            assert all(saved[k]==v for k,v in expected.items()),'Existing prediction provenance changed'
            assert saved['status']=='completed' and _sha256_file(bundle)==saved['bundle_sha256']
            print(f'[REUSE] {args.loss} {split}',flush=True)
        else:
            pending.append((split,expected))
    if not pending:
        missing_metrics = any(not evaluation.discover_tuned_job(Path(frozen['source_state']),
            evaluation_root=campaign.EVALUATION_OUTPUT_ROOT,evaluation_split=split).metrics_path.exists()
            for split in args.splits if split in ('development','test'))
        if not missing_metrics:
            return 0
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('One BF16-capable CUDA device required')
    torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    torch.set_float32_matmul_precision('high');torch.backends.cudnn.benchmark=False
    model_cfg=copy.deepcopy(cfg['model'])
    model_cfg['loss_type']=args.loss
    loss_args, _ = evaluation_args(job)
    model_cfg['loss_kwargs']=loss_args
    for key,value in job.parameters.items():
        if key.startswith('model.') and '.' not in key[len('model.'):]:
            model_cfg[key[len('model.'):]]=value
    model=CxrModel.load_from_checkpoint(str(job.checkpoint),map_location='cpu',strict=True,**model_cfg)
    assert list(model.classes)==classes and bool(model.thresholds_fitted.item())
    model.cuda().eval()
    _,transforms=get_transforms(data_cfg['size'])
    loader_args=dict(cfg['data']['dataloader_init_args'])
    loader_args['batch_size']=batch_size
    with _exclusive_lock(output/'.export.lock'), wandb.init(
        entity='hoonwin02-seoul-national-university-ofscience-and-technology',project='CXR-LT',
        id=f'analysis-predictions-s42-{args.loss}-{job.checkpoint_sha256[:12]}-b20',resume='allow',mode='online',
        name=f'prediction-export__basic__{args.loss}__s42__batch20',group='cxrlt-v2__analysis-predictions',
        job_type='prediction-export',dir=str(output),save_code=False,
        config={'loss':args.loss,'seed':42,'checkpoint_sha256':job.checkpoint_sha256,
                'splits':list(args.splits),'batch_size':loader_args['batch_size'],
                'purpose':'threshold fitting and paired error analysis; not a new model evaluation'},
        settings=wandb.Settings(quiet=True,disable_git=True),
    ) as run:
        for split,expected in pending:
            started=time.time();frame=frames[split];scores=[];targets=[];seen=0
            loader=DataLoader(CxrDataset(data_cfg,frame,transforms),**loader_args,shuffle=False)
            with torch.inference_mode():
                for step,(images,labels) in enumerate(loader):
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        logits=model.inference_logits(images.cuda(non_blocking=True))
                    scores.append(torch.sigmoid(logits.float()).cpu().numpy())
                    targets.append(labels.to(torch.uint8).numpy());seen+=len(labels)
                    if step%250==0 or seen==len(frame):
                        elapsed=time.time()-started
                        print(f'[EXPORT] {args.loss} {split} {seen}/{len(frame)} elapsed={elapsed:.1f}s',flush=True)
                        run.log({f'{split}/exported_images':seen,f'{split}/elapsed_seconds':elapsed})
            labels=np.concatenate(targets);probabilities=np.concatenate(scores)
            assert np.array_equal(labels,frame[classes].to_numpy(dtype=np.uint8))
            assert np.isfinite(probabilities).all() and ((probabilities>=0)&(probabilities<=1)).all()
            bundle=output/f'{split}.npz'
            _atomic_npz(bundle,{'labels':labels,'scores':probabilities,
                'dicom_id':frame.dicom_id.astype(str).to_numpy(dtype=str),
                'subject_id':frame.subject_id.to_numpy(dtype=np.int64),
                'image_path':frame.path.astype(str).to_numpy(dtype=str),
                'class_names':np.asarray(classes,dtype=str),
                'checkpoint_thresholds':model.decision_thresholds.detach().cpu().numpy()})
            _atomic_json(output/f'{split}.json',dict(expected,status='completed',
                bundle_sha256=_sha256_file(bundle),finished_at=evaluation._utc_now(),
                checkpoint=str(job.checkpoint),data_dir=str(job.data_dir),
                source_csv=str(csv_paths[split]),subjects=int(frame.subject_id.nunique()),
                exported_locally_only=True,wandb_url=run.url))
            run.log({f'{split}/completed':1,f'{split}/sample_count':len(frame)})
            publish_metrics(frozen,output,split,run)
        # Recover a completed bundle if a previous process ended before publishing metrics.
        for split in args.splits:
            publish_metrics(frozen,output,split,run)
    return 0


def publish_metrics(frozen, output, split, run):
    if split not in ('development','test'):
        return
    import numpy as np
    from scripts.eval_frozen_predictions import compute_test_metrics
    job=evaluation.discover_tuned_job(Path(frozen['source_state']),
        evaluation_root=campaign.EVALUATION_OUTPUT_ROOT,evaluation_split=split)
    bundle=output/f'{split}.npz'
    manifest=json.loads((output/f'{split}.json').read_text())
    assert manifest['evaluation_batch_size']==20 and manifest['bundle_sha256']==_sha256_file(bundle)
    if job.metrics_path.exists():
        payload=evaluation._validated_test_metrics(job)
        assert payload['prediction_bundle_sha256']==manifest['bundle_sha256']
        metrics=payload['metrics']
    else:
        with np.load(bundle,allow_pickle=False) as z:
            metrics=compute_test_metrics(z['labels'],z['scores'],z['checkpoint_thresholds'],z['class_names'].tolist())
        _atomic_json(job.metrics_path,dict(status='completed',mode='test',evaluation_split=split,
            evaluation_batch_size=20,checkpoint=str(job.checkpoint),checkpoint_sha256=job.checkpoint_sha256,
            finished_at=evaluation._utc_now(),metrics=metrics,prediction_bundle=str(bundle),
            prediction_bundle_sha256=manifest['bundle_sha256'],wandb_url=run.url,
            metrics_implementation='compute_test_metrics; loss scalar not computed'))
    run.log({f'{split}/{key}':value for key,value in metrics.items()})
    assert evaluation._validated_test_metrics(job) is not None
    print(f'[METRICS] {job.loss} {split} batch=20 {job.metrics_path}',flush=True)


def evaluation_args(job):
    from scripts.eval_frozen_predictions import parse_model_overrides
    return parse_model_overrides([arg for arg in job.extra_args
        if not arg.startswith('--data.dataloader_init_args.batch_size=')],model='basic')


if __name__=='__main__':
    raise SystemExit(main())
