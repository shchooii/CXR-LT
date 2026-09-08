"""Read-only family metadata and existing feature/cohort correspondence audit."""
import json
import numpy as np
import pandas as pd
import paired_label_recall_ap as b
from validation_fpr_constraint import OUT, write


def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}


def main():
    private=b.ROOT/'save/analysis_reports'
    bases={'layer':private/'layer-visuals-seed42','linked':private/'linked-visuals-seed42',
           'current_tail':private/'overview-tail-lung-lesion-seed42'}
    rows=[];sources=[]
    for split in ['development','test']:
        cohorts={name:load(root/f'{split}_cohort.npz') for name,root in bases.items()}
        metas={name:json.loads((root/f'{split}_cohort.json').read_text()) for name,root in bases.items()}
        for name,root in bases.items():
            p=root/f'{split}_cohort.npz';assert b.sha(p)==metas[name]['cohort_sha256']
            sources.append(dict(file=f'{name}/{split}_cohort.npz',sha256=b.sha(p)))
        ref,ra=b.read_bundle('bce',split)
        for name,c in cohorts.items():
            assert np.array_equal(c['dicom_id'],ref['dicom_id'][c['indices']])
            assert np.array_equal(c['labels'],ref['labels'][c['indices']])
        # Verify current BCE/APL Head and Tail source features before comparing CB/DR.
        for name in ['layer','current_tail']:
            for loss in ['bce','apl']:
                p=bases[name]/'features'/loss/f'{split}.npz';z=load(p);m=json.loads(p.with_suffix('.json').read_text())
                a=json.loads((b.AUDITS/loss/'audit.json').read_text())
                assert b.sha(p)==m['sha256'] and m['checkpoint_sha256']==a['checkpoint_sha256']
                assert np.array_equal(z['dicom_id'],cohorts[name]['dicom_id'])
                sources.append(dict(file=f'{name}/features/{loss}/{split}.npz',sha256=b.sha(p),checkpoint_sha256=m['checkpoint_sha256']))
        for loss,name in [('cb','layer'),('dr','linked')]:
            p=bases[name]/'features'/loss/f'{split}.npz';z=load(p);m=json.loads(p.with_suffix('.json').read_text())
            c=cohorts[name];a=json.loads((b.AUDITS/loss/'audit.json').read_text())
            assert b.sha(p)==m['sha256'] and m['cohort_sha256']==metas[name]['cohort_sha256']
            assert np.array_equal(z['dicom_id'],c['dicom_id'])
            model_checkpoint_ok=m['checkpoint_sha256']==a['checkpoint_sha256']
            bundle,_=b.read_bundle(loss,split);b.match(bundle,ref)
            assert np.array_equal(bundle['labels'][c['indices']],c['labels'])
            available=[str(c['class_names'][i]) for i in c['class_indices']]
            for target_name,target,ci in [('Head','layer',16),('Tail','current_tail',11)]:
                tc=cohorts[target];target_axis=int(np.flatnonzero(tc['class_indices']==ci)[0])
                target_rows=np.flatnonzero(tc['masks'][target_axis]);target_ids=tc['dicom_id'][target_rows]
                source_axes=np.flatnonzero(c['class_indices']==ci)
                source_rows=np.flatnonzero(c['masks'][source_axes[0]]) if len(source_axes) else np.array([],dtype=int)
                source_ids=c['dicom_id'][source_rows]
                same_order=np.array_equal(source_ids,target_ids)
                same_labels=same_order and np.array_equal(c['labels'][source_rows],tc['labels'][target_rows])
                row=dict(split=split,loss=loss,target_group=target_name,target_finding=str(tc['class_names'][ci]),
                    feature_file=f'{name}/features/{loss}/{split}.npz',cohort_file=f'{name}/{split}_cohort.npz',
                    feature_sha256=b.sha(p),checkpoint_sha256=m['checkpoint_sha256'],
                    own_frozen_checkpoint_match=model_checkpoint_ok,available_class_feature_findings=';'.join(available),
                    requested_class_feature_available=bool(len(source_axes)),target_images=len(target_ids),source_class_images=len(source_ids),
                    same_image_id_order=same_order,same_full26_labels=same_labels,
                    overlapping_target_ids_in_entire_feature_file=len(set(target_ids)&set(z['dicom_id'])),
                    current_BCE_APL_features_verified=True,new_feature_extraction=False,
                    status='matched' if same_order and same_labels and model_checkpoint_ok else 'not_matched',
                    reason='' if same_order and same_labels and model_checkpoint_ok else 'Current Lung Lesion class-conditioned feature absent; old cohort is Pleural Effusion/Pleural Thickening')
                rows.append(row)
            sources.append(dict(file=f'{name}/features/{loss}/{split}.npz',sha256=b.sha(p),checkpoint_sha256=m['checkpoint_sha256']))
    write('feature_correspondence.csv',rows)
    b.put(OUT/'feature_source_provenance.json',sources)
    old=b.ROOT/'reports/ml4h_findings/visualizations/05_layer_representatives/taxonomy.csv'
    taxonomy=pd.read_csv(old)
    family={'bce':'Baseline','focal':'Instance-wise','hill':'Instance-wise','asl':'Instance-wise','apl':'Instance-wise','ral':'Instance-wise',
            'cb':'Frequency/confidence','db':'Frequency/confidence','mfm':'Frequency/confidence','pgl':'Frequency/confidence','dr':'Within-label ranking'}
    chosen={'bce','apl','cb','dr'}
    taxonomy['historical_layer']=taxonomy.layer;taxonomy['historical_representative']=taxonomy.representative
    taxonomy['approved_family']=taxonomy.loss.map(family);taxonomy['current_representative']=taxonomy.loss.isin(chosen)
    for name,q in taxonomy.groupby('approved_family'):
        assert q.sort_values('internal_validation_macro_map',ascending=False).iloc[0].loss in chosen
    taxonomy['selection_source']='existing frozen internal-validation All macro-mAP; approved family mapping'
    taxonomy['new_checkpoint_or_model_selection']=False
    write('approved_family_metadata.csv',taxonomy)
    b.put(OUT/'family_feature_validation.json',dict(status='completed',head_matches=4,tail_mismatches=4,
        metadata_source_sha256=b.sha(old),representatives=['bce','apl','cb','dr'],
        attached_derived_csv_received_in_current_message=False,
        selection_values_source='existing taxonomy.csv; user-approved family mapping verified without new ranking evaluation',
        new_training=0,new_inference=0,new_feature_extraction=0,new_tsne=0))
    print(pd.DataFrame(rows)[['split','loss','target_group','target_images','source_class_images','status']].to_string(index=False))


if __name__=='__main__':main()
