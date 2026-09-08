"""Render user-approved new Lung Lesion A/B; export only anonymized case evidence."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/ml4h-threshold-mpl')
from pathlib import Path
import sys,json,hashlib,copy
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
from sklearn.preprocessing import normalize
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_samples
from scripts.overview_tail_features import PRIVATE,PUBLIC,MODELS,SPLITS
from scripts.linked_visual_analysis import bundle,digest,write_json
from scripts.paper_plot_style import apply_style,BLUE,ORANGE,INK,GRAY
from scripts.revise_overview_groups import OUT,LOSSES
from scripts.revise_overview_ab_view import VERSION

def save(f,name):
 for ext in ['pdf','png']:f.savefig(PUBLIC/f'{name}.{ext}',dpi=300,bbox_inches=None)
 plt.close(f)

def plot_tsne_points(ax,xy,y,cases):
 """Display stored coordinates and dataset labels; operating decisions stay in tables."""
 ax.scatter(xy[~y,0],xy[~y,1],s=14,color=ORANGE,linewidths=0)
 ax.scatter(xy[y,0],xy[y,1],s=14,color=BLUE,linewidths=0)
 ax.autoscale_view()
 scale=ax.figure.dpi/72
 point_positions=ax.transData.transform(xy)/scale
 bounds=np.asarray(ax.get_window_extent().extents)/scale
 placed=[]
 for case in cases:
  row=case['row'];letter=case['alias'][-1]
  ax.scatter(*xy[row],s=65,facecolors='none',edgecolors=INK,lw=.8)
  offsets=[(-14,14),(14,14),(14,-14),(-14,-14),(0,20),(0,-20),(-22,0),(22,0)]
  scored=[]
  for rank,offset in enumerate(offsets):
   center=point_positions[row]+np.asarray(offset)
   outside=(center[0]-5<bounds[0]+2 or center[0]+5>bounds[2]-2 or center[1]-6<bounds[1]+2 or center[1]+6>bounds[3]-2)
   collisions=int(((np.abs(point_positions-center)<[7,8]).all(axis=1)).sum())
   collisions+=sum(bool((np.abs(other-center)<[12,14]).all()) for other in placed)
   scored.append((int(outside)*10000+collisions*100+rank,offset,center))
  _,offset,center=min(scored,key=lambda v:v[0]);placed.append(center)
  ax.annotate(letter,xy=xy[row],xytext=offset,textcoords='offset points',fontsize=8,fontweight='bold',ha='center',va='center',bbox=dict(fc='white',ec='none',pad=.6),arrowprops=dict(arrowstyle='-',lw=.6,color=INK))
 ax.set_xticks([]);ax.set_yticks([])
 for sp in ax.spines.values():
  sp.set_visible(True);sp.set_color('#D2D2D2');sp.set_linewidth(.5)

def tsne_label_legend(fig):
 handles=[Line2D([],[],color=BLUE,marker='o',ms=4,ls='',label='Dataset positive'),Line2D([],[],color=ORANGE,marker='o',ms=4,ls='',label='Dataset negative')]
 fig.legend(handles=handles,ncol=2,loc='lower center',fontsize=8)

def main():
 apply_style(8);records=[];silrows=[];table=[];metadata=[];coords=[];sources=[];private_cases=[]
 for split in SPLITS:
  cm=json.loads((PRIVATE/f'{split}_cohort.json').read_text())
  with np.load(PRIVATE/f'{split}_cohort.npz',allow_pickle=False) as z:c={k:z[k] for k in z.files}
  ci=int(c['class_indices'][0]);assert c['class_names'][ci]=='Lung Lesion';y=c['labels'][:,ci].astype(bool)
  frame=pd.read_csv(ROOT/f'data/cxr-lt-2023/{split}.csv');aligned=frame.iloc[c['indices']]
  np.testing.assert_array_equal(aligned.dicom_id.astype(str).to_numpy(),c['dicom_id'])
  fig,axs=plt.subplots(1,2,figsize=(6.5,3.1));fig.subplots_adjust(left=.035,right=.985,bottom=.125,top=.845,wspace=.08)
  for j,loss in enumerate(MODELS):
   path=PRIVATE/f'features/{loss}/{split}.npz';audit=json.loads(path.with_suffix('.json').read_text());assert digest(path)==audit['sha256'] and audit['cohort_sha256']==cm['cohort_sha256']
   with np.load(path,allow_pickle=False) as z:ft=z['class_features'][:,0,:];np.testing.assert_array_equal(z['dicom_id'],c['dicom_id'])
   x=normalize(ft.astype(np.float64));ss=silhouette_samples(x,y,metric='euclidean');ep=PRIVATE/'embeddings'/f'{split}_{loss}.npz';ep.parent.mkdir(exist_ok=True)
   if ep.exists():
    with np.load(ep,allow_pickle=False) as z:xy=z['projection'];np.testing.assert_array_equal(z['features_normalized'],x)
   else:
    xy=TSNE(n_components=2,perplexity=30,init='pca',learning_rate='auto',max_iter=1000,random_state=42).fit_transform(x)
    np.savez_compressed(ep,projection=xy,features_normalized=x,silhouette_original=ss)
   sources.append(dict(split=split,loss=loss,feature_sha256=digest(path),embedding_sha256=digest(ep),checkpoint_sha256=audit['checkpoint_sha256'],new_feature_and_embedding=True))
   silrows.append(dict(split=split,loss=loss,finding='Lung Lesion',group='tail',images=len(y),positives=int(y.sum()),negatives=int((~y).sum()),silhouette_original=float(ss.mean()),silhouette_positive=float(ss[y].mean()),silhouette_negative=float(ss[~y].mean()),dimension=768,normalization='L2',distance='euclidean',anchor_conditioned_cohort=True))
   ax=axs[j];pred=c['scores'][j,:,ci]>=c['thresholds'][j,ci]
   plot_tsne_points(ax,xy,y,cm['cases'])
   ax.set_title(f'{loss.upper()} | S = {ss.mean():.3f}',fontsize=9)
   alias_by_row={q['row']:q['alias'] for q in cm['cases']}
   for i in range(len(y)):
    coords.append(dict(split=split,model=loss,finding='Lung Lesion',group='tail',anonymous_point_key=f'{split}-lung-point-{i+1:04d}',x=float(xy[i,0]),y=float(xy[i,1]),target=int(y[i]),score=float(c['scores'][j,i,ci]),threshold=float(c['thresholds'][j,ci]),outcome=('TP' if pred[i] else 'FN') if y[i] else ('FP' if pred[i] else 'TN'),case_alias=alias_by_row.get(i,'')))
  tsne_label_legend(fig);fig.suptitle(f'{split.capitalize()} | Lung Lesion (Tail) | {int(y.sum())}+ / {int((~y).sum())}−',fontsize=9)
  save(fig,f'{split}_lung_lesion_tsne')
  # All11 saved model decisions on the same new aliases; no replay-score substitution.
  for loss in LOSSES:
   b,bm,ba=bundle(loss,split)
   for case in cm['cases']:
    row=case['row'];index=int(c['indices'][row]);np.testing.assert_array_equal(b['labels'][index],c['labels'][row]);assert b['dicom_id'][index]==c['dicom_id'][row]
    s=float(b['scores'][index,ci]);t=float(np.float32(ba['thresholds']['per_class'][ci]));pred=s>=t
    table.append(dict(case_alias=case['alias'],alias_version=VERSION,split=split,finding='Lung Lesion',group='tail',dataset_label=1,loss=loss,full_split_score=s,internal_validation_per_label_threshold=t,score_minus_threshold=s-t,outcome='TP' if pred else 'FN',checkpoint_sha256=ba['checkpoint_sha256'],source='stored full-split batch20; not feature replay'))
  # Display exact current evaluation JPEG raster. Do not resize/crop/enhance stored pixels.
  import yaml
  from dataset.image_cache import _cache_path,_resized_jpeg_path
  cfg=yaml.safe_load((ROOT/'config.yaml').read_text())['data']['datamodule_cfg'];cfg=copy.deepcopy(cfg);cfg['data_dir']=cm['data_dir'];cfg['resized_cache_dir']=str((ROOT/cfg['resized_cache_dir']).resolve())
  images=[]
  for case in cm['cases']:
   row=case['row'];d=aligned.iloc[row];original=Path(cm['data_dir'])/str(c['image_path'][row]);central=_cache_path(cfg,original);legacy=_resized_jpeg_path(original,1024);source=next((p for p in [central,legacy] if p.is_file()),None)
   if source is None:raise RuntimeError('Missing existing evaluation raster; do not silently choose different input')
   im=Image.open(source).convert('RGB');assert im.size==(1024,1024);target=PUBLIC/'images'/f'{case["alias"]}.png';target.parent.mkdir(exist_ok=True);im.save(target);images.append(np.asarray(im));assert np.array_equal(np.asarray(Image.open(target)),np.asarray(im))
   others=frame[frame.study_id==d.study_id];same=bool((others[list(c['class_names'])].to_numpy()==c['labels'][row]).all()) if len(others)>1 else None
   metadata.append(dict(case_alias=case['alias'],alias_version=VERSION,split=split,finding='Lung Lesion',group='tail',official_ViewPosition=d.ViewPosition,displayed_width=1024,displayed_height=1024,evaluation_input_width=1024,evaluation_input_height=1024,resize='direct square INTER_LANCZOS4',pad='none',crop='none',source_kind='existing evaluation JPEG raster',source_jpeg_sha256=digest(source),png_sha256=digest(target),decoded_pixel_sha256=hashlib.sha256(np.asarray(im).tobytes()).hexdigest(),full_split_image_label_match=True,same_study_views=';'.join(others.ViewPosition.astype(str).unique()),study_image_rows=len(others),same_26_labels_across_available_study_views=same,cross_view_label_check_applicable=len(others)>1,independent_radiologist_read=False,historical_tensor_hash_available=False))
   private_cases.append(dict(alias=case['alias'],dicom_id=str(d.dicom_id),subject_id=int(d.subject_id),study_id=int(d.study_id),displayed_source_path=str(source)))
  # Existing approved two-image6.5-inch panel; native LaTeX table below each image.
  f=plt.figure(figsize=(6.5,3.8));tabs=[]
  for j,(case,im) in enumerate(zip(cm['cases'],images)):
   ax=f.add_axes([.045+j*.50,.29,.41,.59]);ax.imshow(im,interpolation='none',aspect='equal');ax.axis('off');view=next(r['official_ViewPosition'] for r in metadata if r['case_alias']==case['alias']);ax.set_title(f'{case["alias"]} | {view}',fontsize=9,pad=5)
   lines=[r'\fontfamily{lmss}\fontsize{8}{9}\selectfont',r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{lrrl}',r'Loss & Score & Threshold & Result\\']
   for loss in MODELS:
    q=next(r for r in table if r['case_alias']==case['alias'] and r['loss']==loss)
    lines.append(f'{loss.upper()} & {q["full_split_score"]:.6f} & {q["internal_validation_per_label_threshold"]:.6f} & {q["outcome"]}'+r'\\')
   lines.append(r'\end{tabular}');tabs.append(r'\put('+str(.2+j*3.25)+r',.44){\makebox(2.9,0)[b]{'+'\n'.join(lines)+'}}')
  f.suptitle('Lung Lesion (Tail) | Dataset-positive anchors at frozen per-label thresholds',fontsize=9);f.savefig(PUBLIC/f'{split}_cases_base.pdf',bbox_inches=None);plt.close(f)
  body=r'\setlength{\unitlength}{1in}%'+'\n'+r'\begin{picture}(6.5,3.8)'+'\n'+r'\put(0,0){\includegraphics[width=6.5in]{'+split+r'_cases_base.pdf}}'+'\n'+'\n'.join(tabs)+'\n'+r'\end{picture}'+'\n';(PUBLIC/f'{split}_cases_body.tex').write_text(body)
  driver=r'''\documentclass{article}
\setlength{\paperwidth}{6.5in}\setlength{\paperheight}{3.8in}
\special{papersize=6.5in,3.8in}
\setlength{\textwidth}{6.5in}\setlength{\textheight}{5in}
\setlength{\oddsidemargin}{-1in}\setlength{\topmargin}{-1in}
\setlength{\headheight}{0pt}\setlength{\headsep}{0pt}\setlength{\topskip}{0pt}
\usepackage{graphicx}\DeclareMathSizes{8}{9}{6}{5}
\pagestyle{empty}\setlength{\parindent}{0pt}
\begin{document}
\noindent\input{'''+split+r'''_cases_body.tex}%
\end{document}
''';(PUBLIC/f'{split}_cases.tex').write_text(driver)
 # DICOM-derived metadata check, private identity keys are never exported.
 lookup={r['dicom_id']:r for r in private_cases};meta_path=Path(cm['data_dir'])/'mimic-cxr-2.0.0-metadata.csv.gz_.gstmp'
 for chunk in pd.read_csv(meta_path,compression='gzip',chunksize=50000):
  for _,q in chunk[chunk.dicom_id.isin(lookup)].iterrows():
   prv=lookup[q.dicom_id];pub=next(r for r in metadata if r['case_alias']==prv['alias']);assert int(q.subject_id)==prv['subject_id'] and int(q.study_id)==prv['study_id'] and q.ViewPosition==pub['official_ViewPosition'];pub.update(metadata_identity_view_match=True,original_width=int(q.Columns),original_height=int(q.Rows))
 assert all(r.get('metadata_identity_view_match') for r in metadata)
 pd.DataFrame(table).to_csv(PUBLIC/'all11_new_AB_decisions.csv',index=False);pd.DataFrame(metadata).to_csv(PUBLIC/'new_AB_view_input_label.csv',index=False);pd.DataFrame(coords).to_csv(PUBLIC/'new_lung_lesion_coordinates.csv',index=False);pd.DataFrame(silrows).to_csv(PUBLIC/'new_lung_lesion_silhouette.csv',index=False)
 write_json(PRIVATE/'new_alias_source_paths_private.json',private_cases);write_json(PUBLIC/'feature_provenance.json',sources)
 write_json(PUBLIC/'status.json',dict(status='rendered_pending_latex',models=2,new_embeddings=4,cohort_images=sum(r['images'] for r in silrows)//2,case_rows=len(table),metadata_checks=len(metadata),old_AB_included=False,all_cases_target_positive=True))
 print(pd.DataFrame(silrows).to_string(index=False));print(pd.DataFrame(table)[pd.DataFrame(table).loss.isin(MODELS)][['case_alias','loss','full_split_score','internal_validation_per_label_threshold','outcome']].to_string(index=False))
if __name__=='__main__':main()
