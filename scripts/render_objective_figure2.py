"""Re-layout existing BCE/APL 2D projections; no feature or t-SNE fitting."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/ml4h-threshold-mpl')
from pathlib import Path
import sys,json,hashlib,csv
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
from scripts.paper_plot_style import apply_style,BLUE,ORANGE,INK,GRAY
from scripts.analyze_objective_effects import OUT
PRIVATE=ROOT/'save/analysis_reports/linked-visuals-seed42'
IMAGE_ROOT=ROOT/'reports/web_gpt_handoff/ml4h_ab_publication_20260906_181511/images'
FIG=OUT/'figure2'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def scatter(ax,xy,y,pred,point,letter,title):
 ax.scatter(xy[~y,0],xy[~y,1],s=7,facecolors='none',edgecolors=ORANGE,linewidths=.6,alpha=.85)
 ax.scatter(xy[y,0],xy[y,1],s=7,color=BLUE,linewidths=0,alpha=.9)
 for m,marker,color in [(y&~pred,'x',INK),(~y&pred,'+',ORANGE)]:ax.scatter(xy[m,0],xy[m,1],s=12,marker=marker,color=color,linewidths=.7)
 ax.scatter(*point,s=75,facecolors='none',edgecolors=INK,linewidths=1)
 lo=xy.min(0);span=xy.max(0)-lo
 candidates=np.array([[.08,.84],[.88,.84],[.08,.12],[.88,.12]])
 density=[np.sum(np.linalg.norm((xy-(lo+v*span))/span,axis=1)<.15) for v in candidates]
 target=candidates[int(np.argmin(density))]
 ax.annotate(letter,xy=point,xytext=tuple(target),textcoords='axes fraction',fontsize=9,weight='bold',ha='center',va='center',bbox=dict(fc='white',ec='none',pad=1),arrowprops=dict(arrowstyle='-',color=INK,lw=.8))
 ax.set_title(title,fontsize=9,pad=5);ax.set_xticks([]);ax.set_yticks([])
 for s in ax.spines.values():s.set_visible(False)
 return target.tolist()
def main():
 FIG.mkdir(parents=True,exist_ok=True);apply_style(8)
 cm=json.loads((PRIVATE/'test_cohort.json').read_text())
 with np.load(PRIVATE/'test_cohort.npz',allow_pickle=False) as z:c={k:z[k] for k in z.files}
 oldmodels=cm['models'];fig=plt.figure(figsize=(6.5,4.1));records=[];source=[];positions=[];cached=[]
 for fi,(name,letter,event) in enumerate([('Pleural Effusion','B','lost'),('Pleural Thickening','A','recovered')]):
  case=next(r for r in cm['cases'] if r['finding_index']==fi and r['event']==event);crow=case['row'];ci=int(c['class_indices'][fi]);bottom=.55 if fi==0 else .12
  for j,model in enumerate(('bce','apl')):
   ep=PRIVATE/'embeddings'/f'test_{model}_{fi}.npz';h=sha(ep);source.append(dict(file=str(ep.relative_to(ROOT)),sha256=h))
   with np.load(ep,allow_pickle=False) as z:xy=z['projection'].copy();rows=z['cohort_rows'];y=z['labels'].astype(bool);sil=float(z['silhouette_original'].mean())
   np.testing.assert_array_equal(rows,np.flatnonzero(c['masks'][fi]));np.testing.assert_array_equal(y,c['labels'][rows,ci].astype(bool))
   expected=[[.2731999464895666,.20574281818226609],[.09558100140252436,.048755184022102334]][fi][j];assert abs(sil-expected)<1e-12
   mi=oldmodels.index(model);p=c['scores'][mi,rows,ci];t=float(c['thresholds'][mi,ci]);pred=p>=t;k=int(np.flatnonzero(rows==crow)[0]);point=xy[k]
   ax=fig.add_axes([.055+j*.315,bottom,.27,.33]);target=scatter(ax,xy,y,pred,point,letter,f'{model.upper()} | S = {sil:.3f}')
   if j==0:ax.set_ylabel(name+'\n'+('Head | 200+ / 200−' if fi==0 else 'Tail | 140+ / 140−'),fontsize=8)
   positions.append(dict(model=model,finding=name,alias='TEST-'+letter,original_x=float(point[0]),original_y=float(point[1]),annotation_axes_fraction=target))
   for n,row in enumerate(rows):
    outcome=('TP' if pred[n] else 'FN') if y[n] else ('FP' if pred[n] else 'TN')
    records.append(dict(split='test',model=model,finding=name,anonymous_point_key=f'test-point-{int(row)+1:04d}',x=float(xy[n,0]),y=float(xy[n,1]),target=int(y[n]),score=float(p[n]),threshold=t,outcome=outcome,A_B_alias=('TEST-'+letter) if row==crow else ''))
   cached.append((fi,j,xy,y,pred,point,letter,model))
   assert sha(ep)==h
  image_y=.665 if fi==0 else .235
  ia=fig.add_axes([.71,image_y,.265,.24]);ia.set_axis_off()
  with Image.open(IMAGE_ROOT/f'TEST-{letter}.png') as im:ia.imshow(np.asarray(im),vmin=0,vmax=255,cmap='gray',aspect='equal',interpolation='none')
  ia.set_title(f'TEST-{letter} | '+('AP' if fi==0 else 'LATERAL'),fontsize=9,pad=3)
 handles=[Line2D([],[],marker='o',ls='none',color=BLUE,ms=4,label='Dataset positive'),Line2D([],[],marker='o',ls='none',color=ORANGE,mfc='none',ms=4,label='Dataset negative'),Line2D([],[],marker='x',ls='none',color=INK,ms=4,label='FN'),Line2D([],[],marker='+',ls='none',color=ORANGE,ms=4,label='FP')]
 fig.legend(handles=handles,ncol=4,loc='lower center',bbox_to_anchor=(.5,.0),fontsize=8,frameon=False,columnspacing=1)
 fig.savefig(FIG/'figure2_base.pdf',bbox_inches=None);plt.close(fig)
 pd.DataFrame(records).to_csv(FIG/'existing_coordinates.csv',index=False)
 # Native LaTeX tables occupy reserved white space below each X-ray.
 cases=pd.read_csv(ROOT/'reports/web_gpt_handoff/ml4h_ab_publication_20260906_181511/tables/original_44_rows_unchanged.csv')
 tables=[]
 for letter,y in [('B',2.20),('A',.44)]:
  lines=[r'\fontfamily{lmss}\fontsize{8}{9}\selectfont',r'\setlength{\tabcolsep}{2.2pt}',r'\renewcommand{\arraystretch}{1.05}',r'\begin{tabular}{lrrl}',r'Loss & Score & Thr. & Result\\']
  for model in ('bce','apl'):
   r=cases[(cases.case_alias=='TEST-'+letter)&(cases.loss==model)].iloc[0]
   lines.append(f'{model.upper()} & {r.full_split_score:.6f} & {r.internal_validation_per_label_threshold:.2f} & {r.outcome}'+r'\\')
  lines.append(r'\end{tabular}')
  tables.append(r'\put(4.55,'+str(y)+r'){\makebox(1.90,0)[b]{'+'\n'.join(lines)+'}}')
 picture=r'''\setlength{\unitlength}{1in}%
\begin{picture}(6.5,4.1)
\put(0,0){\includegraphics[width=6.5in]{figure2_base.pdf}}
'''+ '\n'.join(tables)+ '\n'+r'\end{picture}'+'\n'
 (FIG/'figure2_body.tex').write_text(picture)
 (FIG/'figure2.tex').write_text(r'''\documentclass{article}
\setlength{\paperwidth}{6.5in}
\setlength{\paperheight}{4.1in}
\special{papersize=6.5in,4.1in}
\setlength{\textwidth}{6.5in}
\setlength{\textheight}{5in}
\setlength{\oddsidemargin}{-1in}
\setlength{\evensidemargin}{-1in}
\setlength{\topmargin}{-1in}
\setlength{\headheight}{0pt}
\setlength{\headsep}{0pt}
\setlength{\topskip}{0pt}
\usepackage{graphicx}
\DeclareMathSizes{8}{9}{6}{5}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\begin{document}
\noindent\input{figure2_body.tex}%
\end{document}
''')
 # Separate appendix candidate: magnify existing 2D neighborhoods, never an image ROI.
 f,axes=plt.subplots(2,2,figsize=(6.5,4.1));f.subplots_adjust(left=.055,right=.985,top=.90,bottom=.10,hspace=.30,wspace=.13)
 zoom=[]
 for fi,j,xy,y,pred,point,letter,model in cached:
  ax=axes[fi,j];span=xy.max(0)-xy.min(0);radius=.15*span
  scatter(ax,xy,y,pred,point,letter,model.upper()+' | TEST-'+letter)
  ax.set_xlim(point[0]-radius[0],point[0]+radius[0]);ax.set_ylim(point[1]-radius[1],point[1]+radius[1])
  zoom.append(dict(model=model,finding=['Pleural Effusion','Pleural Thickening'][fi],alias='TEST-'+letter,xmin=float(point[0]-radius[0]),xmax=float(point[0]+radius[0]),ymin=float(point[1]-radius[1]),ymax=float(point[1]+radius[1])))
 f.suptitle('Existing 2D neighborhoods around retained anchors | No refitting',fontsize=9)
 f.legend(handles=handles,ncol=4,loc='lower center',fontsize=8,frameon=False)
 for ext in ('pdf','png'):f.savefig(FIG/f'appendix_2d_neighborhoods.{ext}',dpi=300,bbox_inches=None)
 plt.close(f)
 (FIG/'provenance.json').write_text(json.dumps(dict(embedding_sources=source,annotation_positions=positions,inset_limits=zoom,rows=len(records),new_embeddings=False,coordinates_changed=False,image_sources=[dict(alias='TEST-'+x,source_png_sha256=sha(IMAGE_ROOT/f'TEST-{x}.png')) for x in ('A','B')],native_latex_tables=True),indent=2)+'\n')
 print('Figure 2 base, native LaTeX tables, unchanged coordinate CSV and appendix neighborhoods ready.',flush=True)
if __name__=='__main__':main()
