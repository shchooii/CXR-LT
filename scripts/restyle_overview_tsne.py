"""Render only the two existing t-SNE figures from anonymous frozen CSV coordinates."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/ml4h-threshold-mpl')
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import pandas as pd
import matplotlib.pyplot as plt
from scripts.render_overview_tail_cases import plot_tsne_points,tsne_label_legend,save
from scripts.paper_plot_style import apply_style,BLUE,ORANGE
from scripts.overview_tail_features import PUBLIC

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
 previous=ROOT/'reports/web_gpt_handoff/ml4h_overview9_11_6_tailAB_20260906_222111'
 unchanged=['new_lung_lesion_coordinates.csv','new_lung_lesion_silhouette.csv','all11_new_AB_decisions.csv','new_AB_view_input_label.csv','development_cases.pdf','test_cases.pdf']
 for name in unchanged:assert sha(PUBLIC/name)==sha(previous/'tail_cases'/name)
 coords=pd.read_csv(PUBLIC/'new_lung_lesion_coordinates.csv',float_precision='round_trip')
 sil=pd.read_csv(PUBLIC/'new_lung_lesion_silhouette.csv',float_precision='round_trip')
 apply_style(8)
 for split in ['development','test']:
  fig,axes=plt.subplots(1,2,figsize=(6.5,3.1));fig.subplots_adjust(left=.035,right=.985,bottom=.125,top=.845,wspace=.08)
  for ax,loss in zip(axes,['bce','apl']):
   d=coords[(coords.split==split)&(coords.model==loss)].reset_index(drop=True)
   xy=d[['x','y']].to_numpy();y=d.target.to_numpy().astype(bool)
   cases=[dict(row=int(i),alias=alias) for i,alias in d.case_alias.dropna().items()]
   assert {c['alias'][-1] for c in cases}=={'A','B'}
   plot_tsne_points(ax,xy,y,cases)
   s=sil[(sil.split==split)&(sil.loss==loss)].iloc[0]
   assert len(d)==s.images and y.sum()==s.positives
   ax.set_title(f'{loss.upper()} | S = {s.silhouette_original:.3f}',fontsize=9)
  tsne_label_legend(fig);fig.suptitle(f'{split.capitalize()} | Lung Lesion (Tail) | {int(y.sum())}+ / {int((~y).sum())}−',fontsize=9)
  save(fig,f'{split}_lung_lesion_tsne')
 for name in unchanged:assert sha(PUBLIC/name)==sha(previous/'tail_cases'/name)
 evidence=dict(status='passed',revision='appearance only: doubled dot area, reduced vertical whitespace, light panel frames',previous_package=previous.name,unchanged_file_sha256={name:sha(PUBLIC/name) for name in unchanged},positive_color=BLUE,negative_color=ORANGE,point_area_pt2=14,previous_point_area_pt2=7,panel_border_color='#D2D2D2',panel_border_width_pt=.5,removed_overlays=['FN cross','FP plus'],retained_aliases=['DEV-A','DEV-B','TEST-A','TEST-B'],new_feature_extraction=0,new_tsne_fits=0,silhouette_recomputed=False,pdf_width_in=6.5,pdf_height_in=3.1,png_dpi=300)
 (PUBLIC/'style_revision.json').write_text(json.dumps(evidence,indent=2)+'\n')
 (PUBLIC/'TSNE_DISPLAY_REVISION.md').write_text('''# t-SNE display revision

Only the dev/test t-SNE PDF/PNG appearance was changed. The anonymous stored coordinates, original-space silhouette, cohort, views, aliases, scores, thresholds and case decisions are unchanged from the222111 package. No model inference, feature extraction, silhouette recomputation or t-SNE fitting was performed.

Filled blue dots denote dataset-positive Lung Lesion labels and filled vermilion dots denote dataset-negative labels. Both use14 square points (previously7): twice the marker area, not twice the diameter. Vertical whitespace is reduced and light gray panel frames are added. A/B use8pt short callouts. FN/FP overlays remain absent; model decisions remain in the separate radiograph panels and CSV tables. These colors describe the target dataset label, not normal/abnormal status for all findings. Improved visibility does not change the measured separation or the underlying embedding.

The original cohort still includes multiple projection views; matching the two displayed image anchors did not turn the entire cohort into an AP-only or PA-only cohort. Both models use the same existing cohort. Final figures are6.5×3.1in with8–9pt text and300dpi PNG exports. The plotting-area height is nearly unchanged (2.232in versus2.240in); the main reduction is in the page margins, not a crop of the data.
''')
 print(json.dumps(evidence,indent=2))

if __name__=='__main__':main()
