#!/usr/bin/env python3
"""Controlled BCE replay of validation batches near the Hernia F1 boundary."""
import copy
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ['CUDA_VISIBLE_DEVICES']='0'
os.environ['CXR_DISABLE_PRETRAINED']='1'
import numpy as np
import pandas as pd
import torch
import yaml
import wandb
from scripts import run_basic_v7_completion as campaign, run_tuned_tests as evaluation
from scripts.eval_frozen_predictions import _atomic_json, _sha256_file
from dataset.cxr_datamodule import CxrDataModule
from dataset.cxr_dataset import CxrDataset
from model.cxr_model import CxrModel


def main():
    frozen=json.loads(campaign.CAMPAIGN_STATE.read_text())['frozen_winners']['bce']
    job=evaluation.discover_tuned_job(Path(frozen['source_state']),
        evaluation_root=campaign.EVALUATION_OUTPUT_ROOT,evaluation_split='test')
    path=ROOT/'save/analysis_predictions/basic/bce/seed_42'/f'checkpoint_{job.checkpoint_sha256}'/'internal_validation.npz'
    with np.load(path,allow_pickle=False) as z:bundle={k:z[k] for k in z.files}
    training=json.loads((job.checkpoint.parent.parent/'manifest.json').read_text())
    cfg=yaml.safe_load((ROOT/'config.yaml').read_text())
    data=copy.deepcopy(cfg['data']['datamodule_cfg']);data['data_dir']=str(job.data_dir)
    for key in ('train_df_path','test_df_path','pred_df_path','resized_cache_dir'):
        if data.get(key):data[key]=str((ROOT/data[key]).resolve())
    assert _sha256_file(Path(data['train_df_path']))==training['data']['train_df_path']['sha256']
    assert data['seed']==training['data']['split_seed']==42
    assert data['val_split']==training['data']['val_split']==.1
    assert data['split_group']==training['data']['split_group']=='subject_id'
    dm=CxrDataModule(data,cfg['data']['dataloader_init_args']);dm.setup('validate')
    dataset=dm.val_dataset;frame=dataset.df.reset_index(drop=True)
    np.testing.assert_array_equal(frame.dicom_id.astype(str).to_numpy(),bundle['dicom_id'])
    np.testing.assert_array_equal(frame.subject_id.to_numpy(),bundle['subject_id'])
    np.testing.assert_array_equal(frame[data['classes']].to_numpy(),bundle['labels'])
    checkpoint=torch.load(job.checkpoint,map_location='cpu',weights_only=False)
    hp=checkpoint['hyper_parameters']
    model_cfg=copy.deepcopy(cfg['model']);model_cfg['loss_type']='bce';model_cfg['loss_kwargs']={}
    model_cfg.update({k:v for k,v in hp.items() if k in model_cfg})
    model=CxrModel.load_from_checkpoint(str(job.checkpoint),strict=True,map_location='cpu',**model_cfg).cuda().eval()
    torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    torch.set_float32_matmul_precision('high');torch.backends.cudnn.benchmark=False
    c=bundle['class_names'].tolist().index('Hernia');p=bundle['scores'][:,c]
    selected=np.flatnonzero((abs(p-.25)<.003)|(abs(p-.3)<.003))
    starts=sorted(set((selected//20*20).tolist()))
    rows=[];all_replay4=[];all_replay20=[];all_original=[]
    directory=ROOT/'save/analysis_reports/seed42-thresholds/batch_audit';directory.mkdir(parents=True,exist_ok=True)
    with wandb.init(entity='hoonwin02-seoul-national-university-ofscience-and-technology',project='CXR-LT',
        id=f'analysis-bce-batch-audit-{job.checkpoint_sha256[:12]}',resume='allow',mode='online',
        name='BCE-validation-batch4-vs20-audit',job_type='prediction-audit',group='cxrlt-v2__analysis-predictions',
        dir=str(directory),save_code=False,config={'checkpoint_sha256':job.checkpoint_sha256,
        'seed':42,'split':'internal_validation','batch_sizes':[4,20],'boundary_radius':.003},
        settings=wandb.Settings(quiet=True,disable_git=True)) as run:
        with torch.inference_mode():
            for start in starts:
                stop=min(start+20,len(dataset))
                images=torch.stack([torch.from_numpy(dataset[i][0]) for i in range(start,stop)]).cuda()
                def predict(x):
                    with torch.autocast('cuda',dtype=torch.bfloat16):logits=model.inference_logits(x)
                    return torch.sigmoid(logits.float()).cpu().numpy()
                a=np.concatenate([predict(images[i:i+4]) for i in range(0,len(images),4)])
                b=predict(images)
                all_replay4.append(a);all_replay20.append(b);all_original.append(bundle['scores'][start:stop])
                for offset in range(stop-start):
                    i=start+offset
                    if i in selected:
                        rows.append(dict(validation_row=i,target=int(bundle['labels'][i,c]),
                            original=float(p[i]),batch4=float(a[offset,c]),batch20=float(b[offset,c]),
                            changed_at_025=bool((a[offset,c]>=.25)!=(b[offset,c]>=.25)),
                            changed_at_030=bool((a[offset,c]>=.3)!=(b[offset,c]>=.3))))
                print(f'[BATCH-AUDIT] rows {start}:{stop} replay4_max_delta={float(abs(a-bundle["scores"][start:stop]).max()):.8g} batch_delta={float(abs(a-b).max()):.8g}',flush=True)
        a=np.concatenate(all_replay4);b=np.concatenate(all_replay20);original=np.concatenate(all_original)
        result=dict(checkpoint_sha256=job.checkpoint_sha256,checkpoint_epoch=checkpoint['epoch'],
            selection_metric='val_map_macro',selection_mode='max',
            validation_ids_labels_and_patients_match_datamodule=True,training_csv_hash_matches=True,
            validation_samples=len(dataset),batch4_max_abs_difference_vs_export=float(abs(a-original).max()),
            batch4_vs20_max_abs_difference=float(abs(a-b).max()),replayed_images=len(a),
            boundary_rows=rows,limited_boundary_audit=True,full_batch20_validation_replay=False,
            wandb_url=run.url)
        _atomic_json(directory/'bce_boundary_batch_audit.json',result)
        run.log({key:value for key,value in result.items() if isinstance(value,(int,float,bool))})
        print(json.dumps(result),flush=True)


if __name__=='__main__':main()
