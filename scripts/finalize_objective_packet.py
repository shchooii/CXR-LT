"""Render/report already computed post-hoc results; no fitting or inference."""
import os
os.environ.setdefault("MPLCONFIGDIR","/tmp/ml4h-threshold-mpl")
from pathlib import Path
import sys,json,hashlib,shutil,zipfile,ast
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd,fitz
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scripts.analyze_objective_effects import OUT,LOSSES
from scripts.paper_plot_style import apply_style,BLUE,INK,GRAY
OLD=ROOT/'reports/web_gpt_handoff/ml4h_ab_publication_20260906_181511'
ICD=Path('/mnt/zvrs202/mixlab/mixlab/tabular/icd-coding')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def put(p,s):
 p=OUT/p;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s)
def table(d):
 def fmt(x):return f'{x:.6f}' if isinstance(x,(float,np.floating)) else str(x)
 return '| '+' | '.join(d.columns)+' |\n| '+' | '.join(['---']*len(d.columns))+' |\n'+'\n'.join('| '+' | '.join(map(fmt,r))+' |' for r in d.itertuples(index=False,name=None))+'\n'
def main():
 import scipy,sklearn,platform
 put('audit/runtime_versions.json',json.dumps(dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,cpu_threads=2,figure_compiler='Tectonic cached/offline',plotting_font='DejaVu Sans; native LaTeX table Latin Modern Sans',no_cuda_analysis=True),indent=2)+'\n')
 apply_style(8)
 # Add explicit before/after and BCE-relative F1 columns; no numerical fitting.
 for file,keys,col in [('f1_class_metrics.csv',['split','class_index'],'f1'),('development_f1_group_metrics.csv',['split','group'],'macro_f1'),('test_f1_group_metrics.csv',['split','group'],'macro_f1')]:
  p=OUT/'calibration'/file;d=pd.read_csv(p);base=d[d.loss=='bce'].set_index(keys+['policy']);raw=d.set_index(['loss']+keys+['policy'])
  own=[];bc=[];rawpol=[]
  for _,r in d.iterrows():
   pol='raw_fixed_0p5' if '0p5' in r.policy else 'raw_per_label';rawpol.append(pol)
   own.append(r[col]-raw.loc[tuple([r.loss]+[r[k] for k in keys]+[pol]),col]);bc.append(r[col]-base.loc[tuple([r[k] for k in keys]+[r.policy]),col])
  d['reference_raw_policy']=rawpol;d['delta_'+col+'_vs_own_raw_policy']=own;d['delta_'+col+'_vs_bce_same_policy']=bc;d.to_csv(p,index=False)
 # Natural-prevalence calibration reliability examples from bin summaries only.
 bins=pd.read_csv(OUT/'calibration/reliability_bins.csv')
 for split in ('development','test'):
  f,axs=plt.subplots(2,2,figsize=(6.5,4.1),sharex=True,sharey=True);f.subplots_adjust(left=.095,right=.985,top=.90,bottom=.18,hspace=.44,wspace=.18)
  for i,finding in enumerate(('Pleural Effusion','Pleural Thickening')):
   for j,loss in enumerate(('bce','apl')):
    ax=axs[i,j];ax.plot([0,1],[0,1],color=GRAY,lw=.8,ls=':')
    for stage,color,style,marker in [('raw',INK,'--','o'),('calibrated',BLUE,'-','s')]:
     d=bins[(bins.split==split)&(bins.finding==finding)&(bins.loss==loss)&(bins.stage==stage)&(bins.image_count>0)]
     ax.plot(d.mean_score,d.observed_positive_fraction,ls=style,marker=marker,ms=2.5,lw=.9,color=color)
    ax.set_title(f'{loss.upper()} | '+finding,fontsize=8);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.set_xticks([0,.5,1]);ax.set_yticks([0,.5,1]);ax.tick_params(labelsize=8)
    if j==0:ax.set_ylabel('Observed fraction',fontsize=8)
    if i==1:ax.set_xlabel('Mean predicted probability',fontsize=8)
  f.suptitle(split.capitalize()+' | Existing findings, natural prevalence',fontsize=9)
  f.legend(handles=[Line2D([],[],color=INK,ls='--',marker='o',ms=3,label='Raw'),Line2D([],[],color=BLUE,ls='-',marker='s',ms=3,label='Calibrated'),Line2D([],[],color=GRAY,ls=':',label='Identity')],ncol=3,loc='lower center',fontsize=8)
  for ext in ('pdf','png'):f.savefig(OUT/f'calibration/{split}_reliability_examples.{ext}',dpi=300,bbox_inches=None)
  plt.close(f)
 # Compiled vector-table panel and pixel/font checks.
 fp=OUT/'figure2/figure2.pdf';doc=fitz.open(fp);assert len(doc)==1;page=doc[0]
 assert abs(page.rect.width-468)<.01 and abs(page.rect.height-295.2)<.01
 spans=[s for b in page.get_text('dict')['blocks'] if 'lines' in b for l in b['lines'] for s in l['spans'] if s['text'].strip()]
 assert all(7.96<=s['size']<=9.01 for s in spans)
 page.get_pixmap(dpi=300).save(OUT/'figure2/figure2.png')
 text=page.get_text();assert all(x in text for x in ['0.682098','0.679415','0.050732','0.616969'])
 source_pixels=[]
 from PIL import Image
 for x in ('A','B'):
  with Image.open(OLD/f'images/TEST-{x}.png') as im:source_pixels.append(np.asarray(im.convert('RGB')))
 matched=0
 for im in page.get_images(full=True):
  px=fitz.Pixmap(doc,im[0]);arr=np.frombuffer(px.samples,dtype=np.uint8).reshape(px.height,px.width,px.n)
  transform=page.get_image_rects(im[0],transform=True)[0][1]
  if transform.d<0:arr=arr[::-1]  # PDF row-order/placement normalization only, not an image edit.
  if any(np.array_equal(arr[:,:,:3],a) for a in source_pixels):matched+=1
 assert matched==2
 typo=dict(width_in=page.rect.width/72,height_in=page.rect.height/72,pages=1,minimum_text_pdf_pt=min(s['size'] for s in spans),maximum_text_pdf_pt=max(s['size'] for s in spans),latex_table_tex_pt=8,tex_point_note='8 TeX pt = 7.9701 PDF big points; no paper-width reduction',native_text_extractable=True,unchanged_1024_image_rasters_embedded=matched,image_storage_orientation='PDF rows are bottom-up; negative vertical placement restores original display; pixel equality checked after representation normalization',png_dpi=300,visual_review='rendered panel reviewed: titles, leaders, legend and tables do not overlap images',no_overfull='Overfull' not in (OUT/'figure2/figure2.log').read_text())
 assert typo['no_overfull'];put('figure2/typography.json',json.dumps(typo,indent=2)+'\n')
 # Preserve 20 existing layer silhouettes, not duplicated feature observations.
 p=ROOT/'reports/ml4h_findings/visualizations/05_layer_representatives/features/silhouette.csv';d=pd.read_csv(p);assert len(d)==20 and set(d.loss)=={'bce','focal','cb','apl','mfm'}
 shutil.copyfile(p,OUT/'figure2/existing_20_layer_silhouettes.csv')
 # Bounded read-only ICD source excerpts + current hashes.
 excerpts={
 'src/metrics.py':[(75,135),(160,185),(532,590),(661,701)],
 'src/factories.py':[(243,277)],'src/lookups.py':[(37,73)],
 'src/trainer/trainer.py':[(189,222)],'src/utils/decision_boundary.py':[(1,220)],
 'main.py':[(100,114)],'main2.py':[(92,144),(169,238)],
 'configs/metrics/defaults.yaml':[(1,180)],'configs/metrics/reproducibility.yaml':[(1,200)]}
 provenance=[];parts=[]
 for rel,ranges in excerpts.items():
  p=ICD/rel;lines=p.read_text().splitlines();provenance.append(dict(repository='ICD_primary',file=rel,sha256=sha(p),excerpt_ranges=ranges))
  for start,end in ranges:
   parts.append(f'## {rel}:{start}\n\n```text\n'+'\n'.join(f'{i+1}: {lines[i]}' for i in range(start-1,min(end,len(lines))))+'\n```\n')
 put('icd/SOURCE_EXCERPTS.md','# Read-only code evidence (not an execution)\n\n'+'\n'.join(parts))
 p=ICD/'files/data/mimiciv_icd10/icd10_longtail_split.json';groups=json.loads(p.read_text());total=sum(sum(v.values()) for v in groups.values());summary=[]
 for k,v in groups.items():summary.append(dict(group=k,labels=len(v),min_stored_count=min(v.values()),max_stored_count=max(v.values()),stored_frequency_sum=sum(v.values()),fraction_of_stored_frequency=sum(v.values())/total))
 pd.DataFrame(summary).to_csv(OUT/'icd/group_json_summary.csv',index=False);provenance.append(dict(repository='ICD_primary',file=str(p.relative_to(ICD)),sha256=sha(p)))
 import yaml
 cfgp=ICD/'experiments/fo01bxi9/config.yaml';cfg=yaml.safe_load(cfgp.read_text());safe=dict(source='experiments/fo01bxi9/config.yaml; referenced by main2.py, not proven publication-table run',seed=cfg.get('seed'),data=cfg['data'].get('data_filename'),threshold_tuning=cfg['trainer'].get('threshold_tuning'),metrics=[x for x in cfg['metrics'] if x['name'] in ('F1Score','MeanAveragePrecision')],model_selection_callbacks=[x for x in cfg['callbacks'] if x['name'] in ('SaveBestModelCallback','EarlyStoppingCallback')],sha256=sha(cfgp))
 put('icd/referenced_experiment_config_excerpt.json',json.dumps(safe,indent=2)+'\n')
 second=Path('/mnt/zvrs202/mixlab/tabular/icd-coding')
 for rel in ['src/metrics.py','src/utils/decision_boundary.py','src/trainer/trainer.py','src/lookups.py']:provenance.append(dict(repository='ICD_secondary',file=rel,sha256=sha(second/rel),identical_to_primary=(second/rel).read_bytes()==(ICD/rel).read_bytes()))
 put('icd/provenance.json',json.dumps(provenance,indent=2)+'\n')
 put('icd/ICD_CODE_AUDIT.md',ICD_REPORT)
 # Read calculated results; report dev/test independently.
 params=pd.read_csv(OUT/'calibration/calibrator_parameters.csv');inv=pd.read_csv(OUT/'calibration/invariance_checks.csv');pg=pd.read_csv(OUT/'paired/group_transitions.csv')
 body=REPORT_START+'\n'
 body+=f'## 수렴·수치 경계\n\n286/286 optimizer success. a 범위 {params.a.min():.9f}–{params.a.max():.9f}; projected-gradient infinity norm 최대 {params.projected_gradient_inf.max():.3g}. 모든 fit에서 내부-validation NLL이 identity보다 증가하지 않았다. 완전/준완전분리, slope 하한 도달, support 부재, optimizer 실패는 0개다. optimizer success를 무제약 전역 최적성이나 통계적 안정성 보장으로 해석하지 않는다.\n\n'
 body+=f'Float64 logit 전 상한 clipping: 내부 validation {params.validation_clipped_high.sum()}개 label-score, dev/test 합 {inv.clipped_high.sum()}개 label-score. 하한 clipping은 0개다. 내부 validation 상한 clipping은 MFM Pleural Effusion 195, Support Devices 178개다. label별·split별 내역은 parameters/invariance CSV에 모두 있다. 572개 label/split 비교에서 AP·AUROC 변화, 순위 역전, 새 tie, 기존 tie 분리, mapped-threshold 판정 변화는 모두 0이다. 보정 후 정확한 0/1 확률도 0개다.\n\n'
 for split in ('development','test'):
  gm=pd.read_csv(OUT/f'calibration/{split}_group_metrics.csv');gf=pd.read_csv(OUT/f'calibration/{split}_f1_group_metrics.csv')
  body+=f'## {split}: 전체 11-loss 정량 요약\n\n아래 mAP·Macro-F1은 보정 전 원래 per-label 운영점이다. `d_`는 같은 split의 BCE 대비 차이이며, 확률 보정으로 AP가 변하지 않는다. 모든 값은 0–1 단위다.\n\n'
  rows=[]
  for loss in LOSSES:
   row={'loss':loss.upper()}
   for group in ('head','medium','tail'):
    m=gm[(gm.loss==loss)&(gm.group==group)&(gm.stage=='raw')].iloc[0];f=gf[(gf.loss==loss)&(gf.group==group)&(gf.policy=='raw_per_label')].iloc[0]
    row[group+'_mAP']=m.ap;row[group+'_F1']=f.macro_f1;row['d_'+group+'_mAP']=m.delta_ap_vs_bce_same_stage;row['d_'+group+'_F1']=f.delta_macro_f1_vs_bce_same_policy
   rows.append(row)
  ds=pd.DataFrame(rows);ds.to_csv(OUT/f'calibration/{split}_raw_group_overview.csv',index=False);body+=table(ds)
  body+='\nBCE/APL Tail의 확률 보정 전후(모든 소견/모델/그룹은 CSV에 포함):\n\n'
  body+=table(gm[(gm.loss.isin(['bce','apl']))&(gm.group=='tail')][['loss','stage','ap','ece','brier','brier_positive','brier_negative','brier_balanced','binary_nll']])
  body+='\n동일 Tail의 F1 정책 비교:\n\n'+table(gf[(gf.loss.isin(['bce','apl']))&(gf.group=='tail')][['loss','policy','macro_f1','delta_macro_f1_vs_own_raw_policy']])
  c=gm[(gm.stage=='calibrated')&(gm.group=='tail')];body+=f'\nTail에서 보정 후 ordinary Brier 감소 {int((c.delta_brier_vs_own_raw<0).sum())}/11, ECE 감소 {int((c.delta_ece_vs_own_raw<0).sum())}/11, NLL 감소 {int((c.delta_binary_nll_vs_own_raw<0).sum())}/11이다. 개선 여부는 지표마다 별도로 판단한다.\n\n'
  pa=pg[(pg.split==split)&(pg.policy=='per_class')&(pg.group=='tail')];body+='Tail AP의 소견별 이득/손실 상쇄(각 기여는 합/8; threshold와 무관):\n\n'+table(pa[['loss','ap_gain_contribution_to_group_mean','ap_loss_contribution_to_group_mean','ap_net_mean','ap_improved_labels','ap_worsened_labels']])
 body+=REPORT_END
 put('RESULTS.md',body)
 put('figure2/CAPTION_AND_INSERT.md',CAPTION)
 put('figure2/figure2_insert.tex',r'''% In the existing paper: graphicx is required. Keep the supplied folder structure.
\begin{figure}[t]
\centering
\includegraphics[width=6.5in]{figure2/figure2.pdf}
\caption{Retained test anchors in existing class-conditioned projections and matched radiographs. Rows show Head Pleural Effusion (B) and Tail Pleural Thickening (A); columns show BCE, APL, and the same radiograph. S is the existing silhouette in the 768-dimensional normalized feature space, not in two dimensions. Blue filled and vermilion open markers denote dataset-positive and dataset-negative labels; FN and FP refer to frozen internal-validation per-label thresholds. Native vector tables show uncalibrated full-split scores and thresholds. These post-hoc examples do not establish a causal mechanism; the images differ in view and finding, with no independent radiologist adjudication or lesion localization.}
\label{fig:retained-test-anchors}
\end{figure}
''')
 # Source scripts only, with small dependencies; never private score bundles/features.
 for rel in ['scripts/analyze_objective_effects.py','scripts/render_objective_figure2.py','scripts/finalize_objective_packet.py','scripts/audit_objective_final.py','scripts/audit_icd_stored_group_counts.py','scripts/paper_plot_style.py','scripts/threshold_analysis.py']:
  dest=OUT/'code'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/rel,dest)
 put('code/REPRODUCING.md','This is a source snapshot for the server repository. It is not a standalone raw-data distribution. analysis uses frozen private NPZ paths and existing summaries; rendering uses existing private cohort/embedding files. No model inference occurs. audit_icd_stored_group_counts.py additionally uses the already installed llmseg Python/pyarrow to read only ICD identifier/label/split columns, exporting aggregate comparisons only. finalization consumes existing CSVs only. CPU command prefix: OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=/tmp/ml4h-draft-python .conda/bin/python. Figure driver was compiled offline with Tectonic; figure2_body.tex has native tabular text. The precompiled figure2.pdf is portable to pdfLaTeX/Overleaf. Do not rerun fitting just to use the ZIP.\n')
 put('calibration/metric_definitions.md',METRIC_DEFS)
 put('calibration/guo2017_reference.bib','@InProceedings{guo17a,\n title={On Calibration of Modern Neural Networks},\n author={Guo, Chuan and Pleiss, Geoff and Sun, Yu and Weinberger, Kilian Q.},\n booktitle={Proceedings of the 34th International Conference on Machine Learning},\n pages={1321--1330}, year={2017}, volume={70}, series={Proceedings of Machine Learning Research},\n url={https://proceedings.mlr.press/v70/guo17a.html}\n}\n')
 # Build compact delivery. Include only new artifacts and small provenance; omit TeX intermediate files.
 stamp=datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S');dest=ROOT/'reports/web_gpt_handoff'/('ml4h_objective_final_'+stamp);dest.mkdir(parents=True)
 for p in OUT.rglob('*'):
  if p.is_file() and p.name!='DELIVERY.json' and p.suffix not in ('.aux','.log','.xdv'):
   target=dest/p.relative_to(OUT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
 manifest={str(p.relative_to(dest)):sha(p) for p in sorted(dest.rglob('*')) if p.is_file()}
 (dest/'FILE_SHA256.json').write_text(json.dumps(manifest,indent=2)+'\n')
 zp=dest.with_suffix('.zip')
 with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for p in sorted(dest.rglob('*')):
   if p.is_file():z.write(p,p.relative_to(dest))
 with zipfile.ZipFile(zp) as z:
  assert z.testzip() is None
  for name,h in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==h
 result=dict(directory=str(dest),zip=str(zp),bytes=zp.stat().st_size,sha256=sha(zp),manifest_files=len(manifest),crc_and_sha256_verified=True)
 (OUT/'DELIVERY.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
ICD_REPORT='''# 이전 ICD 평가 코드: 서버 최종 읽기 전용 확인

확인한 주 저장소: `/mnt/zvrs202/mixlab/mixlab/tabular/icd-coding`. 보조 저장소: `/mnt/zvrs202/mixlab/tabular/icd-coding`. 원 코드/실험 파일을 수정하거나 실행하지 않았다. 파일별 SHA256와 line-number excerpt는 동봉했다. 주 저장소 HEAD는 `6a1294a` (2026-02-21, feat: comic feature mean)이며 확인한 5개 tracked 평가 파일은 working tree 변경이 없었다. `main2.py`는 해당 tracked 목록에 없으므로 동일 commit의 실행 경로라고 취급하지 않는다.

## 1. MAP 축

`src/metrics.py:661`, `MeanAveragePrecision.update`: `torch.sort(logits, dim=1)`로 각 문서 안 code를 정렬한다. 정답 code의 precision-at-rank를 문서별로 평균하고 문서 수로 나눈다. **문서/sample AP의 평균**이다. 보조 저장소 `src/metrics.py:592`도 이 축은 동일하다. 현재 CXR `model/cxr_base.py`는 소견별 전체 영상 점수에 binary AP를 계산한 뒤 26개 또는 8/10/8 label AP를 평균한다. 두 지표를 MAP 약어만으로 동일시할 수 없다.

`MetricCollection.filter_batch`가 적용되는 경우 해당 code group에 양성이 하나도 없는 문서를 먼저 제거한다. 따라서 group MAP는 그 그룹에 정답 code가 있는 문서에 대한 문서내 ranking이다. MeanAveragePrecision 자체에는 양성 code 0개 문서의 분모 보호가 없으며, 필터와 실제 설정에 의존한다.

## 2. Macro-F1과 zero-support

`F1Score`는 strict `score > threshold`이며 클래스별 `TP/(TP+0.5(FP+FN)+1e-10)`의 평균이다. **평균 대상에 포함된 zero-support label은 F1=0**이다.

다만 기본 `filter_codes=True`에서는 `lookups.get_split2code_indices`가 해당 split에 나타나는 code를 가져오고 `factories.get_metric_collection`이 group과 교집합을 취한다. 따라서 split에 양성이 전혀 없는 code는 이 경로에서 애초에 제외된다. `MetricCollection.filter_batch`는 group 양성이 없는 문서도 제외하므로 group의 FP 범위도 달라질 수 있다. 기본 filtered 결과를 full-label/full-document legacy macro와 혼동하면 안 된다.

`configs/metrics/reproducibility.yaml`에는 `filter_codes=False`의 `_mullenbach` 지표가 함께 있다. 추가 스크립트 `main2.py:169`는 같은 full-document confusion counts로 legacy(full-label 평균)와 skip0(test-positive label만 평균)를 모두 출력한다. 이전 붙여넣은 저널 Table16은 legacy를 언급한다. 서버에 경로가 여러 개 존재하므로 **어느 published table이 어느 경로/설정을 사용했는지 자동으로 단정하지 않는다.**

## 3. 빈도 그룹

`src/lookups.py:45` 및 `main.py:100`은 저장된 `icd10_longtail_split.json`의 head/medium/tail code 목록을 사용한다. JSON은 총 7,942개 code: Head857 / Medium2,487 / Tail4,598. 저장 count 범위는 Head325–44,042 / Medium45–325 / Tail10–45이고 경계 count는 tie 때문에 겹친다. 각 그룹의 저장 빈도 합 비율은 79.9881% / 15.0102% / 5.0017%로 저널의 누적 occurrence 80/15/5 설명과 일치한다. 이는 label 개수 80/15/5가 아니다. 요약 CSV를 동봉했다.

**추가 서버 데이터 감사에서 중요한 불일치를 직접 확인했다.** 현재 `mimiciv_icd10.feather`의 `_id`/`target` 열과 split feather의 `_id`/`split`만 읽고, 문서당 code occurrence를 한 번씩 집계했다. 원 clinical text나 prediction/model은 읽거나 실행하지 않았다. 전체122,278문서(train89,098 / val13,378 / test19,802)의 빈도와 JSON의7,942개 count가 **모두 정확히 일치**했다. train 단독 빈도와는 단1개 code만 일치하며,7,941개는 다르다. 중복 target code와 split 미연결 문서는0개다. `stored_frequency_count_audit.json`에 그룹별 일치 수/차이와 원파일 hash를 동봉했다.

따라서 **현재 서버 JSON의 저장 빈도는 full-corpus(train+val+test) count이며 train-only count가 아니다.** 저널의 training-set frequency 설명과 현재 artifact 사이의 불일치다. 이것이 출판 당시 사용한 정확한 JSON인지, 당시 생성기/분류 경계가 무엇인지는 published-run 연결 근거가 없어 아직 확정하지 않는다. 이 확인만으로 과거 모든 결과가 무효라거나 현재 CXR의 dev/test가 섞였다고 결론내리지 않는다. 사용자에게 불일치를 보고했으며 JSON을 고치거나 그룹을 재선정하지 않았다. CXR의 CheXFusion8/10/8은 별도 정의로 변경하지 않았다.

## 4. Threshold 실행 경로와 역사적 연결 범위

`src/utils/decision_boundary.py`는 global/group macro 또는 micro, per-class 등의 분기를 구현한다. 기본 global은 [0,1] 100개 grid, strict `>`, 첫 argmax이며 기본 objective는 micro-F1이다. per-class 분기는 sklearn PR curve의 관측 score threshold를 사용한다. per_class2 fallback 등 다른 분기도 소스에 있지만 본 작업에서는 실행하지 않았다.

`src/trainer/trainer.py:211`의 실제 호출은 validation에서 `f1_score_db_tuning(logits, targets, groups)`이다. `average`/`type`을 넘기지 않아 이 호출의 기본값은 global micro다. evaluating_best_model이면 얻은 threshold를 test metric collections에 적용한다.

**별도 `main2.py`도 발견했다.** 이 스크립트는 저장 validation prediction에서 global micro-F1을 [0,validation score max] 2001-point grid로 찾고 test에 고정한다. score/target을 float16으로 저장하는 내부 tensor 변환과 strict `>`를 쓴다. 이는 위 trainer의 100-grid와 다른 경로다. 이 파일을 실행하지 않았다.

main2가 지정한 `experiments/fo01bxi9`에는 validation/test prediction, config, best/final checkpoint가 존재한다. config의 seed=1337, threshold_tuning=true, F1 micro/macro, MAP 등록, validation all/map checkpoint 선택을 확인했고 필요한 필드만 JSON으로 동봉했다. 이 run을 published table로 연결하는 manifest는 확인하지 못했다. 주 저장소의 experiments(410 entries), wandb(26 entries), outputs(70 entries) 존재를 확인하고 해당 run 이름의 W&B/output artifact를 찾았으나 해당 경로명 일치는 없었다. 두 저장소는 파일 bytes가 다르고 보조 threshold 함수도 다르다. 로그 부재를 미실행의 증명으로 쓰지 않는다.

## 논문 비교에 사용할 수 있는 결론

현재 확인한 ICD 구현과 CXR의 AP aggregation axis, label 공간, group 정의, 일부 F1/threshold 처리 조건이 다르다. 이전 ICD의 개선과 현재 CXR의 작은/혼합된 개선은 동일 metric/protocol에서의 직접 재현 실패라고 단정할 수 없다. 그러나 이 차이만으로 결과 차이의 원인 전체가 입증된 것도 아니다. 현재 CXR split audit는 internal validation/dev/test를 구분하고 patient overlap 0을 기록한다. 과거 ICD의 모든 표를 재현하거나 새 CXR 실험을 돌린 것은 아니다.
'''
REPORT_START='''# Objective 변경의 long-tail 효과 분해 — 서버 최종 전달

## 완료 범위

요청한 확률 보정 286개, dev/test 전체11 loss×26 label 정량 대조, paired transition 1,040행, 기존 Figure2 재배치, 이전 ICD 코드 읽기 전용 점검을 완료했다. 이것은 **test 결과를 이미 본 뒤 설계한 사후 보충 분석**이다. 기존 주 결과표·학습·HPO·checkpoint·threshold·대표·A/B·t-SNE는 변경하지 않았다. seed43/44를 합치거나 큐를 변경하지 않았다.

기준은 seed42, batch20, 11 loss, 26 label, CheXFusion Head/Medium/Tail 8/10/8이다. 내부 validation 26,843 images, development 36,769, test 75,492. 주 checkpoint/HPO/threshold 선택과 이번 calibrator fit은 내부 validation만 사용한다. Dev는 frozen-model 진단, test는 주 선택에 사용하지 않은 평가다. 기존 dev-fit threshold→fixed-test 자료는 별도 분석이며 여기 포함/덮어쓰기하지 않았다. Challenge의 직접 dev-label access 제약과 leaderboard feedback 사용 여부는 다른 주장이다. 이 audit로 당시 모든 leaderboard 이용 기록까지 입증하지 않는다.

## 서버 최종 검증

**추가 발견:** 현재 ICD 그룹 JSON의 빈도는 train-only가 아닌 전체 코퍼스 빈도와7,942/7,942개 일치했다. 저널 설명과의 불일치를 `icd/ICD_CODE_AUDIT.md`에 기록했다. 현재 CXR 그룹/결과는 변경하지 않았다.

`audit/server_final_checks.json`과 `source_integrity.json` 참조. 기존 검증을 통과한 33개 bundle은 SHA256가 동일해 CSV membership/patient audit와 66개 내부-validation threshold 검증을 재사용했다. 이를 새로 threshold fit했다고 쓰지 않는다. 당시 기록은 internal_train/internal_validation, train/dev, train/test, dev/test patient overlap 모두 0이다. 모델별 split 배열 대응과 checkpoint hash는 동일한 기존 감사 근거에 연결된다.

현재 그룹 코드 두 곳, config, 원 주 결과 metrics, thresholds, 대표 선정 JSON의 hash가 이전 publication audit와 같음을 확인했다. 현재33개 bundle JSON의 seed42/batch20/split/loss/config/checkpoint/hash도 확인했다. 기존 paired 분석의22개 source hash가 이 bundle들과 일치하고,1,040행 paired 합계가 현재 full-split raw F1의 BCE/대안 TP·FP·FN과 모두 일치한다. 원 DICOM-derived metadata hash도 이전 view/identity 감사와 같다. 22개 저장 full-split metrics의 checkpoint hash와 현재 소스 hash를 기록했다. 이전 publication 패키지 manifest 전체와 split CSV가 변하지 않았고 네 PNG는 기존 서버 표시 JPEG의 decoded pixels와 동일하다. 기존 metadata/view 및 44개 full-split 연결 검증을 재사용했으며, 새 Figure2의 4개 anchor/model score·threshold·판정은 원 사례 CSV와 저장 정밀도로 동일하다.

과거 tensor/cache hash 부재와 전문의 재판독 부재는 여전히 기록/근거의 한계다. 이를 만들어 채우지 않았으며, 현 정량 결과가 잘못됐다는 증거로 해석하지 않는다. 최종 audit는 현재 검증과 재사용한 이전 검증을 구분한다.

## 정확한 보정 방법

저장 bundle에는 logits가 없어 float64 `z=logit(clip(p,1e-12,1−1e-12))`를 사용했다. 각 loss/label에 독립적으로 `p'=sigmoid(a*z+b)`, `a>=1e-8`를 fit했다. 양의 slope이며 softmax가 아니다. 내부-validation 비가중 평균 binary NLL, 정규화/양성 가중치 없음. L-BFGS-B analytic gradient, 시작(a,b)=(1,0), maxiter=2000, maxls=50, ftol=1e-12, gtol=1e-8을 모든 fit에 동일하게 적용했다. dev/test로 방법·optimizer·threshold를 선택하지 않았다. support 부재시 identity를 유지하고 표시하는 규칙을 정했으나 실제 발생하지 않았다. 실제 파라미터·NLL·gradient·iteration·message·경계 상태는 CSV에 있다.

[Guo et al., ICML2017](https://proceedings.mlr.press/v70/guo17a.html)은 post-hoc calibration의 참고 출처다. 이번 구현은 독립 binary sigmoid의 양의 slope와 intercept를 사용하는 명시적 multi-label 대조이며, 원 논문의 multiclass temperature scaling을 그대로 재현했다고 쓰지 않는다.

ECE/Brier/AP 원수치는 기존 평가에서 읽었고 미측정으로 취급하지 않았다. 새 reliability-bin 요약은 기존 ECE와 1e-12 이내 일치했다. ECE는 15 equal-width bin의 binary label별 ECE를 label-macro 평균한다. 빈 bin의 평균은 결측으로 표시했다. group별 AP/Brier/ECE/NLL도 label-macro이고, occurrence 합/TP·FP·FN micro count는 별도 이름으로 구분했다.

F1은 raw fixed0.5, raw 기존 per-label, calibrated fixed0.5, calibrated mapped-per-label 네 행으로 제공한다. 마지막은 threshold에도 같은 단조 함수를 적용해 기존 판정을 보존하는 대조다. 재최적화가 아니다. 모든 결정은 score>=threshold이며 CSV는 원 정밀도를 보존한다.
'''
REPORT_END='''
## Paired 회복/누락: 같은 영상의 변화

`paired/class_transitions.csv`는 dev/test×10 대안×26 label×2 정책의 1,040행이다. fixed0.5와 기존 per_class만 포함한다. 기존 paired 오류 집계를 재사용하고 나머지 유지 셀을 기존 confusion counts에서 구성했다. 각 행에서 양성/음성 transition 합이 BCE와 대안 TP/FP/FN/TN 양쪽을 모두 재현함을 확인했다. 새 사례를 고르거나 raw inference를 재실행하지 않았다.

Pleural Thickening test BCE→APL, 기존 per-label:

| 조건 | 회복/새 오경보 | 새 누락/오경보 해소 | 둘 다 검출/오경보 | 둘 다 누락/정상 |
| --- | --- | --- | --- | --- |
| y=1, 1,047개 | FN→TP 72 | TP→FN 53 | TP→TP 178 | FN→FN 744 |
| y=0, 74,445개 | TN→FP 981 | FP→TN 666 | FP→FP 993 | TN→TN 71,805 |

BCE→APL TP231→250(+19), FN816→797(−19), FP1659→1974(+315). **19개가 모두 새로 회복된 것이 아니라 72 회복−53 새 누락**이다. net FP는 981 새 오경보−666 해소이다. 이 소견에서 AP와 F1은 오히려 감소하므로 recall 증가를 전체 검출 개선으로 단정할 수 없다. 정확한 delta는 paired CSV에 포함했다. AP 이득/손실 기여는 양의 delta 합/그룹 label 수와 음의 delta 합/그룹 label 수로 분해했고 합이 group ΔAP와 일치한다. policy별 중복된 AP를 독립 관측으로 세지 않는다.

## 해석: loss가 무효인지, 확률 분포만 바꾸었는지

**loss가 의미 없다는 결론은 이 결과로 지지되지 않는다.** Ranking(AP), 기존 threshold의 F1, 양성/음성별 probability error는 서로 다른 질문이다. Test Tail에서 APL은 BCE보다 per-label F1이 높지만 AP는 낮고, raw ordinary Brier/ECE는 크게 악화하는 반면 positive/balanced Brier는 낮다. 어떤 소견은 개선되고 다른 소견의 손실이 평균을 상쇄한다.

APL의 test Tail ECE는 0.256671→0.001811, ordinary Brier는 0.081679→0.006315로 감소했다. AP=0.179800과 기존(mapped) per-label F1=0.263999는 그대로다. 동시에 positive Brier는 0.295536→0.805739, balanced Brier는 0.187997→0.403164로 증가하고 fixed0.5 F1도 0.219709→0.133076으로 감소한다. 자연 prevalence에서 NLL을 fit하는 보정이 positive-stratum이나 F1 목표를 자동으로 개선하지 않는다는 결과다. Balanced Brier는 양/음성 가중치를 바꾼 지표이며 일반적 calibration 개선의 증거로 쓰지 않는다.

따라서 일부 **확률 오류는 label 내 ranking을 바꾸지 않는 보정으로 크게 줄일 수 있음**을 보여준다. 그러나 서로 다른 loss 사이의 ranking이 동일하다는 뜻이 아니다. 원래 BCE/APL의 AP가 다른 사실은 보정 후에도 남는다. “학습이 잘되지 않았고 분포만 바꾸었다”, “long-tail의 원인은 view/label noise이다” 또는 loss 기전 전체의 인과 증명으로 확대하지 않는다. 단조 보정으로 AP가 보존되는 것은 대조의 예상 성질이며, 새로운 representation 향상의 증거도 아니다.

## Figure2와 원고 삽입

`figure2/figure2.pdf` 및 300dpi PNG: 6.5×4.1in, 두 행 HeadB/TailA, 세 열 BCE/APL/같은 X-ray. 원 t-SNE 좌표를 재사용하고 점은 이동하지 않았다. A/B annotation만 빈 공간으로 옮겨 leader line으로 연결했다. palette는 blue #0072B2, vermilion #D55E00, charcoal #202020, gray #666666이며 범례는 하나다. PDF에 native LaTeX 표와 vector text가 있고 기존 1024×1024 영상 raster 2개가 decoded pixels 그대로 들어 있는지 확인했다. 원고 폭으로 추가 축소하지 않는 크기이다. TeX 8pt는 PDF 단위로 약7.9701pt이며, 도표 글자는8–9pt이다. typography.json에 실측값/컴파일 검증을 기록했다.

BCE/APL Head S=0.2732/0.2057, Tail=0.0956/0.0488. **768차원 L2-normalized 원 feature silhouette**이며 2D silhouette가 아니다. cohort는 Head200+/200−, Tail140+/140−. 단일 label 조건으로 binary membership를 표시하므로 multi-label 자료에서도 가능하지만, 다른 label 공존을 배제한 단일질환 군집이나 질환 특이 표현의 증명은 아니다.

기존 좌표CSV는1,360행(2 findings×2models의 행 합)이며 같은 익명 point key는 같은 cohort row를 뜻한다. 중복 행을 새로운 환자/독립 관측으로 세지 않는다. 동일 patient ID/DICOM ID는 포함하지 않는다. 기존5개 layer 대표와 전체20개 silhouette는 작은 CSV로 유지한다. L0BCE/L1Focal/L2CB/L3APL/L4MFM 선정은 frozen internal-validation category macro-mAP 기준이며, 이번 BCE/APL 비교가 대표목록을 대체하거나 best/worst를 뜻하지 않는다. L2의 CB/DB와 DR, L4의 MFM/PGL 유지.

TEST-A는 LATERAL·Pleural Thickening, TEST-B는 AP·Pleural Effusion이며 dataset study/report-derived label=1이다. A는 BCE FN/APL TP, B는 BCE TP/APL FN. 기존 uncalibrated score와 threshold를 표시했으며 calibration 그림과 혼동하지 않는다. 소견/view/동반 label이 다르므로 A/B 차이를 빈도 효과만으로 설명하지 않는다. 전문의 재판독·병변 위치 주석은 없다. 영상은 전체 영상 표시이고 병변 crop이 아니다. Test PNG의1:1비율은 이전에 square resize된1024 raster의 비율이다. 원 촬영 영상 비율이 보존된 preprocessing이라는 뜻이 아니다.

Appendix candidate `appendix_2d_neighborhoods.pdf/png`는 **기존 2D 좌표에서 A/B 주변을 확대 표시**한 것이다. 새 embedding fit도 영상 병변 ROI도 아니다. 최종 그림 배치는 사용자 검토 대상이다. 웹 Figure1은 변경하지 않았다.

## ICD 비교와 미확인 범위

`icd/ICD_CODE_AUDIT.md`에4개 요청 항목과 파일/함수/행 근거를 정리했다. 현재 두 ICD 저장소에서 확인한 MAP는 문서 안 code ranking이며 CXR label별 image ranking과 축이 다르다. Macro-F1 filtering/zero-support, 누적 frequency 그룹, threshold 실행 경로도 확인했다. JSON은857/2487/4598 code, 누적 빈도 약80/15/5와 일치한다. 추가로 서버 label-column 감사에서 **JSON의7,942개 빈도가 모두 train+val+test 전체122,278문서 빈도와 정확히 같고, train-only와는7,941개가 다름**을 확인했다. 저널의 training-set frequency 설명과 현재 저장 artifact의 불일치이므로 비교 원고에서 숨기지 않는다. 이 artifact가 출판 당시 실제 파일이었다는 연결은 별도 미확인이다. 서로 다른 지표·label 공간·protocol을 그대로 같은 실험처럼 비교할 수 없다.

미확인: published ICD 각 표↔run↔code 버전의 완전한 연결, frequency JSON의 출판 당시 버전/생성기(현재 저장 count의 full-corpus 대응은 확인 완료), 과거 tensor bytes, 독립 radiologist adjudication. 기존 서버 code와 저장 config/manifest에서 확인되는 범위를 명시했으며, 현재 코드가 모든 이전 published table의 정확한 실행 버전이라고 단정하지 않았다. 본 작업에서 이전 ICD 실험을 재실행하지 않았다.

## 전달 목록과 사용

- RESULTS.md: 전체 결과와 해석 경계.
- calibration/: 286 parameters, 11×26 전체 전후 지표,4 F1정책, dev/test 그룹별 전후 및 BCE delta, bin summaries, mapped threshold, clipping/tie/판정 불변 검증, 두 split reliability 예시.
- paired/: 1,040 class transitions와 별도 macro/count group summary.
- figure2/: 완성 PDF/PNG, native body/standalone driver/삽입 LaTeX, 원 좌표,20개 기존 silhouette,2D 확대후보, provenance/typography.
- icd/: source excerpts/hashes, 저장 group 요약, 실제 label-column count 감사, 제한된 run config 근거, 코드 audit.
- audit/: 서버 최종 source/hash/익명영상 검증. code/: 이 작업 실행 코드와 작은 의존 소스.

이 ZIP의 calibration/paired 결과는 기존 주 결과표에 조용히 덮어쓸 항목이 아니다. 사후 보충 분석으로 표시한다. 원 feature/checkpoint/full prediction bundle/환자 식별자는 넣지 않았다. 새 seed 작업, 촘촘한 threshold 탐색, bootstrap/CI/유의성/동등성/Head 비열등성은 수행하지 않았다.
'''
CAPTION='''# Figure2 caption / insertion

Use `figure2_insert.tex` in the existing manuscript. It embeds the compiled PDF with native vector LaTeX tables. Alternatively, put `figure2_body.tex` and `figure2_base.pdf` beside the manuscript and input the body at natural 6.5in width. `graphicx` is required. No raster table is used. `figure2.tex` is a standalone XeLaTeX/Tectonic driver with physical 6.5×4.1in page settings; the precompiled PDF works in pdfLaTeX too.

Retained test anchors in existing class-conditioned projections and matched radiographs. Rows show Head Pleural Effusion (B) and Tail Pleural Thickening (A); columns show BCE, APL, and the same radiograph. S is the existing silhouette in the 768-dimensional L2-normalized feature space, not in two dimensions. Cohorts contain 200/200 positive/negative images for Head and 140/140 for Tail. Blue filled and vermilion open markers denote dataset-positive/negative membership; crosses and plus signs denote FN/FP at frozen internal-validation per-label thresholds. Tables use original uncalibrated full-split scores. TEST-A is FN for BCE and TP for APL; TEST-B is TP for BCE and FN for APL. Images differ in projection (LATERAL/AP), finding and potentially co-labels. The examples are post-hoc and do not establish a causal explanation of long-tail performance. Labels are study/report-derived; no independent radiologist adjudication or lesion localization is available. Entire existing square-resized test radiographs are shown, not lesion crops.

Layer representatives remain BCE/Focal/CB/APL/MFM, with all20 existing silhouettes in the appendix CSV. Repeated BCE/APL feature rows are not independent observations. The optional 2D-neighborhood figure zooms only the existing projection around unchanged A/B anchors.
'''
METRIC_DEFS='''# Metric definitions and CSV units

All rates, AP/AUC, Brier, NLL and ECE are in unscaled units (not percent). Macro means equal label weight, including all26 or fixed8/10/8. Alllabels have positive/negative support here. AP and AUROC rank images within each label. group `ap` is macro-mAP.

Brier=mean((p-y)^2); positive Brier=mean((p-1)^2|y=1); negative Brier=mean(p^2|y=0); balanced Brier=.5*(positive+negative). Ordinary Brier weights strata by observed prevalence, balanced Brier does not. NLL=mean(logaddexp(0,l)-y*l), where raw l=logit(clipped stored probability), calibrated l=a*z+b.

ECE_c=sum_b(n_b/N)*abs(mean_probability_b-positive_fraction_b), 15 equal-width bins; [0,1/15] then (lower,upper]. group ECE=mean_c ECE_c, not pooled/top1/multiclass ECE. Empty-bin image/positive counts are0; mean/fraction are NaN. Reliability plots omit empty bins and connect occupied bin means descriptively. Counts are available in the CSV; sparse-bin points are not equally reliable and no confidence interval has been estimated.

F1=2TP/(2TP+FP+FN), zero denominator→0. precision=TP/(TP+FP), zero→0; recall=TP/(TP+FN). Calibrated fixed0.5 is a different decision rule from raw fixed0.5; mapped per-label deliberately preserves raw per-label decisions. For F1 `reference_raw_policy` identifies the corresponding raw operating point. `delta_*_vs_bce_same_policy`/`same_stage` compare against BCE in the same split and condition, while `vs_own_raw` isolates each model's change after calibration.

Paired transition sums count image-label occurrences, not unique images or patients. Positive-support denominators are split-specific. Fields ending `_sum` are sums; `_label_macro` are per-label averages. AP contributions: sum(max(deltaAP,0))/K and sum(min(deltaAP,0))/K. They add to net macro deltaAP and appear identically for both threshold policies because AP is threshold-free.
'''
if __name__=='__main__':main()
