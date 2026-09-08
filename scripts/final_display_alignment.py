"""Presentation exports and existing-ledger checks only. Never fit or infer."""
import csv
import hashlib
import json
import re
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import fitz
from PIL import Image
import paired_label_recall_ap as b
from paper_plot_style import LOSS_ORDER, LOSS_LABELS, order_presentation_rows

OUT=b.ROOT/'reports/ml4h_findings/analyses/display_alignment_20260907'
GRAD=b.ROOT/'reports/ml4h_findings/analyses/all_loss_diagnostic_20260907'
FIG=GRAD/'single_column_315_family_order'
CASES=b.PRIOR/'tail_cases'
FPR=b.ROOT/'reports/ml4h_findings/analyses/tail_consistency_fpr_20260907'
SOURCES={}


def read(p):
    p=Path(p);SOURCES[p]=b.sha(p)
    return pd.read_csv(p,float_precision='round_trip')


def save(name,d):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    d.to_csv(p,index=False,float_format='%.17g',na_rep='NA')


def exports():
    inputs={
        'primary_group_metrics.csv':b.PRIOR/'thresholds/metrics.csv',
        'all26_primary_class_metrics.csv':b.PRIOR/'thresholds/class_metrics_six_policies.csv',
        'all26_ap_evidence.csv':b.PRIOR/'figures/class_ap_evidence_all26.csv',
        'thresholds_six_policies.csv':b.PRIOR/'thresholds/thresholds.csv',
        'tail_four_metric_source.csv':FPR/'primary/tail_class_changes.csv',
        'family_metadata.csv':b.ROOT/'reports/ml4h_findings/analyses/validation_fpr_constraint_20260907/approved_family_metadata.csv',
    }
    rows=[]
    for name,p in inputs.items():
        d=read(p);marked=d.assign(_source_row=np.arange(len(d)))
        export=order_presentation_rows(marked)
        pd.testing.assert_frame_equal(export.sort_values('_source_row').drop(columns='_source_row').reset_index(drop=True),d.reset_index(drop=True))
        save('presentation/'+name,export.drop(columns='_source_row'))
        rows.append(dict(export=name,source=p.relative_to(b.ROOT).as_posix(),source_sha256=SOURCES[p],rows=len(d),
                         exact_original_rows_preserved=True,class_axis_permuted=False,join_key='loss',loss_order=';'.join(LOSS_ORDER)))
    for split in ['development','test']:
        p=b.PRIOR/f'tables/{split}_11_loss_main.tex';SOURCES[p]=b.sha(p)
        lines=p.read_text().splitlines();indexes=[];keyed={}
        for i,line in enumerate(lines):
            key=line.split('&')[0].strip().lower()
            if key in LOSS_ORDER:indexes.append(i);keyed[key]=line
        assert len(indexes)==11 and set(keyed)==set(LOSS_ORDER)
        for i,key in zip(indexes,LOSS_ORDER):lines[i]=keyed[key]
        (OUT/'presentation'/p.name).write_text('\n'.join(lines)+'\n')
    save('presentation_export_checks.csv',pd.DataFrame(rows))
    family={x:'Instance-wise' for x in ['focal','hill','asl','apl','ral']}
    family.update({x:'Frequency/confidence' for x in ['cb','db','mfm','pgl']});family.update(bce='Baseline',dr='Within-label ranking')
    save('presentation_loss_order.csv',pd.DataFrame([dict(display_index=i,loss=x,label=LOSS_LABELS[x],family=family[x]) for i,x in enumerate(LOSS_ORDER)]))


def figure2():
    points=read(CASES/'new_lung_lesion_coordinates.csv');ledger=read(CASES/'all11_new_AB_decisions.csv')
    sil=read(CASES/'new_lung_lesion_silhouette.csv');meta=read(CASES/'new_AB_view_input_label.csv')
    retained=read(b.OUT/'C/retained_DEV_AB_contributions.csv')
    points=points[points.split=='development'];rows=[]
    for loss in ['bce','apl']:
        q=points[points.model==loss];assert len(q)==86 and q.target.sum()==43
        stored=sil[(sil.split=='development')&(sil.loss==loss)].iloc[0]
        assert stored.images==86 and stored.positives==43 and stored.negatives==43
        for alias in ['DEV-A','DEV-B']:
            p=q[q.case_alias==alias].iloc[0];l=ledger[(ledger.case_alias==alias)&(ledger.loss==loss)].iloc[0]
            r=retained[retained.case_alias==alias].iloc[0];m=meta[meta.case_alias==alias].iloc[0]
            assert p.anonymous_point_key==r.existing_tsne_point_key
            assert p.score==l.full_split_score==r[loss+'_score']
            assert p.threshold==l.internal_validation_per_label_threshold==r[loss+'_threshold']
            assert p.outcome==l.outcome==r[loss+'_outcome']
            assert p.target==l.dataset_label==1
            image=CASES/'images'/f'{alias}.png';SOURCES[image]=b.sha(image)
            assert SOURCES[image]==m.png_sha256
            decoded=np.asarray(Image.open(image).convert('RGB'))
            assert hashlib.sha256(decoded.tobytes()).hexdigest()==m.decoded_pixel_sha256
            rows.append(dict(split='development',case_alias=alias,loss=loss,anonymous_point_key=p.anonymous_point_key,
                finding='Lung Lesion',dataset_label=1,x=p.x,y=p.y,full_split_score=p.score,threshold=p.threshold,
                outcome=p.outcome,transition=r.transition,official_view=m.official_ViewPosition,
                image_file=f'images/{alias}.png',png_sha256=m.png_sha256,silhouette_original=stored.silhouette_original,
                point_ledger_image_hash_match=True,web_composite_file_available=False))
    result=pd.DataFrame(rows)
    assert set(result[result.case_alias=='DEV-A'].transition)=={'FN_to_TP'}
    assert set(result[result.case_alias=='DEV-B'].transition)=={'TP_to_FN'}
    save('figure2_AB_ledger_alignment.csv',result)
    save('figure2_existing_dev_silhouette.csv',sil[sil.split=='development'])


def figure3():
    recalls=read(b.OUT/'B/bce_apl_tail_all_targets.csv')
    primary=read(b.PRIOR/'thresholds/metrics.csv')
    p=primary[(primary.split=='test')&(primary.group=='tail')&(primary.policy=='per_class')&(primary.metric=='macro_f1')].set_index('loss')
    rows=[dict(split='test',policy='primary_per_label',target_validation_recall=np.nan,
        bce_tail_macro_f1=p.loc['bce','value'],apl_tail_macro_f1=p.loc['apl','value'],
        delta_apl_minus_bce=p.loc['apl','delta_vs_bce'],source='existing primary metrics.csv')]
    for target in [.1,.2,.4,.6,.8]:
        q=recalls[(recalls.split=='test')&(recalls.group=='tail')&(recalls.target_recall==target)].set_index('loss')
        rows.append(dict(split='test',policy='internal_validation_recall_target',target_validation_recall=target,
            bce_tail_macro_f1=q.loc['bce','f1_class_mean'],apl_tail_macro_f1=q.loc['apl','f1_class_mean'],
            delta_apl_minus_bce=q.loc['apl','delta_vs_bce_f1_class_mean'],source='existing bce_apl_tail_all_targets.csv'))
    d=pd.DataFrame(rows)
    assert np.allclose(d.delta_apl_minus_bce,d.apl_tail_macro_f1-d.bce_tail_macro_f1,atol=1e-15,rtol=0)
    save('figure3_six_existing_operating_points.csv',d)


def fpr():
    t=read(FPR/'fpr_cap/thresholds.csv');freeze_path=FPR/'fpr_cap/freeze.json'
    SOURCES[freeze_path]=b.sha(freeze_path);freeze=json.loads(freeze_path.read_text())
    assert SOURCES[FPR/'fpr_cap/thresholds.csv']==freeze['sha256']
    assert len(t)==66 and set(t.class_index)==set(b.GROUPS['tail'])
    alt=t[t.loss!='bce'];ref=t[t.loss=='bce']
    assert (ref.selection=='unchanged_primary_reference').all()
    assert (alt.selection=='lowest_feasible_unique_score_or_above_max_sentinel').all()
    a=json.loads((b.AUDITS/'bce/audit.json').read_text());SOURCES[b.AUDITS/'bce/audit.json']=b.sha(b.AUDITS/'bce/audit.json')
    for row in ref.itertuples():assert row.threshold==float(np.float32(a['thresholds']['per_class'][row.class_index]))
    exact=int((alt.validation_fpr_gap_to_bce==0).sum());below=int((alt.validation_fpr_gap_to_bce<0).sum())
    assert exact==31 and below==29
    g=read(FPR/'fpr_cap/dev_test_group_metrics.csv');q=g[(g.split=='test')&g.loss.isin(['asl','apl'])]
    assert (q.delta_vs_bce_recall_class_mean>0).all() and (q.delta_vs_bce_fpr_class_mean<0).all() and (q.delta_vs_bce_f1_class_mean<0).all()
    save('fpr66_existing_test_counterexamples.csv',q)
    b.put(OUT/'fpr_scope_check.json',dict(status='completed',threshold_items=66,alternative_exact=exact,
        alternative_below=below,BCE_original_primary_preserved=True,new_fitting=0,
        separate_all26_policy='validation_fpr_constrained_all26_symmetric; 286 items including BCE reselection; not merged here',
        frozen_threshold_sha256=freeze['sha256']))


def gradients():
    d=read(FIG/'display_values.csv');original=read(GRAD/'review_plot_data.csv')
    keys=['comparison','objective','group','label_sign','metric']
    j=d.merge(original,on=keys,validate='one_to_one')
    assert len(j)==264 and np.array_equal(j.unrounded_value,j.value)
    save('gradient_original_value_comparison.csv',j)
    typography={}
    for stem in ['common_state','own_state']:
        path=FIG/f'{stem}.pdf';doc=fitz.open(path);p=doc[0]
        spans=[s for block in p.get_text('dict')['blocks'] if block['type']==0 for line in block['lines'] for s in line['spans'] if s['text'].strip()]
        overlaps=[]
        for i,x in enumerate(spans):
            for y in spans[i+1:]:
                if (fitz.Rect(x['bbox'])&fitz.Rect(y['bbox'])).get_area()>.3:overlaps.append([x['text'],y['text']])
        outside=[s['text'] for s in spans if not p.rect.contains(fitz.Rect(s['bbox']))]
        assert len(doc)==1 and abs(p.rect.width/72-3.15)<1e-6 and not overlaps and not outside
        assert set(round(s['size']) for s in spans)=={8,9}
        assert all(word in p.get_text() for word in ['Head','Medium','Tail','dataset label'])
        im=Image.open(FIG/f'{stem}.png')
        typography[stem]=dict(width_inches=p.rect.width/72,height_inches=p.rect.height/72,font_pt=[8,9],
            png_pixels=im.size,png_dpi=im.info.get('dpi'),text_overlaps=overlaps,off_page_text=outside,na_cells=0)
        for extension in ['pdf','png']:shutil.copyfile(FIG/f'{stem}.{extension}',OUT/f'gradient_{stem}.{extension}')
    b.put(OUT/'gradient_typography.json',typography)


def seeds():
    from scripts import run_basic_v7_completion as campaign
    state=json.loads(campaign.CAMPAIGN_STATE.read_text())
    complete={str(p.resolve()) for p in campaign._completed_replica_states(state)};rows=[]
    for seed in [43,44]:
        for loss in LOSS_ORDER:
            win=dict(state['frozen_winners'][loss]);win.setdefault('state',win.get('source_state'))
            path=Path(campaign.seed_job(loss,seed,win)['state'])
            row=dict(seed=seed,loss=loss,training_complete=str(path.resolve()) in complete)
            for split in ['development','test']:
                ep=b.ROOT/f'save/orchestration/evaluations/basic-v7-replicas-nightly/{split}/state.json'
                ev=json.loads(ep.read_text()).get('runs',{}) if ep.exists() else {}
                row[split+'_complete']=any(v.get('status')=='completed' and v.get('source_state') and str(Path(v['source_state']).resolve())==str(path.resolve()) for v in ev.values())
            rows.append(row)
    save('seed43_44_readonly_status.csv',pd.DataFrame(rows))
    return {str(seed):{k:sum(r[k] for r in rows if r['seed']==seed) for k in ['training_complete','development_complete','test_complete']} for seed in [43,44]}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    exports();figure2();figure3();fpr();gradients();status=seeds()
    prev=b.ROOT/'reports/ml4h_findings/analyses/validation_fpr_constraint_20260907'
    for name in ['feature_correspondence.csv','family_feature_validation.json']:
        shutil.copyfile(prev/name,OUT/name)
    feature_sources=json.loads((prev/'feature_source_provenance.json').read_text())
    locations={'layer':'layer-visuals-seed42','linked':'linked-visuals-seed42','current_tail':'overview-tail-lung-lesion-seed42'}
    for entry in feature_sources:
        prefix,rel=entry['file'].split('/',1);p=b.ROOT/'save/analysis_reports'/locations[prefix]/rel
        assert b.sha(p)==entry['sha256']
    for p,digest in SOURCES.items():assert b.sha(p)==digest,p.name
    checks=[dict(source=p.relative_to(b.ROOT).as_posix(),sha256=digest,unchanged=True) for p,digest in SOURCES.items()]
    save('source_hash_checks.csv',pd.DataFrame(checks))
    report='''# DISPLAY_AND_ALIGNMENT_CHECK

| 항목 | 상태 | 확인 범위 |
| --- | --- | --- |
| 공통 표시 순서 | 완료 | BCE, Focal, Hill, ASL, APL, RAL, CB, DB, MFM, PGL, DR. shared style과 별도 presentation export에 반영. |
| 기존 numeric rows / class axis | 완료 | loss key로 정렬. 원래 행·값 그대로이며26-class index, score/threshold 배열,9/11/6 membership을 변경하지 않음. 원본 hash 불변. |
| 서버 주 mAP/F1·전체소견·threshold 표 | 완료 | 기존 source를 presentation/으로 별도 export; 기존 주표 LaTeX도 행 문자열 그대로 순서만 변경. 최신 웹 main.tex와 동일한 내용이라고 가정하지 않음. |
| Methods·수식·최신 웹 표 | 자료없음 | 최신 웹 main.tex 미제공. 새 수식/본문 재작성 없음. presentation_loss_order.csv를 Methods/수식 배치에도 적용할 기준으로 제공. |
| Figure1 (10×6×4metric) | 완료 / 최종 파일 자료없음 | 기존120행=dev/test 각60쌍을 새 순서로 export. AP/F1/recall/FPR 원값 보존. 웹4패널 PDF가 없어6.5inch 폭·배치 자체는 검증하지 못함. split을 임의로 정하거나 새 그림을 만들지 않음. |
| Figure2 (dev43+/43−, A/B) | 완료 / 최종 파일 자료없음 | BCE/APL 각각86점·43+/43− 확인. DEV-A FN→TP, DEV-B TP→FN의 point key/원score/threshold/ledger/익명영상hash 일치. 최종 웹 합성본은 미제공. |
| Figure3 (test APL−BCE) | 완료 / 최종 파일 자료없음 | primary per-label 기준선과 validation recall-target0.1/0.2/0.4/0.6/0.8의 기존6점 반환. 동일test recall/FPR 비교가 아님. |
| 부록 common/own gradient | 완료 | 새순서·각3.15inch·8–9pt. Head/Medium/Tail 풀어 표시, +/− dataset label sign 명시, 공통 파랑/주홍 log-ratio 색·<0.01 유지.264원값 완전일치·글자겹침/잘림/NA0. |
| CB/DR feature | Head 완료 / Tail 불일치 | 기존 확인 결과를 재사용하고 source hash를 재확인. dev/test Head400개씩 ID·순서·26label 및 각자의 frozen checkpoint 대응. 현재 Lung Lesion Tail(dev86/test162) class-conditioned feature는 CB/DR에 없음. 예전 Pleural Thickening으로 대체하지 않음. |
| 기존66-item FPR-cap | 완료 | 대안만 lowest feasible unique-score boundary, BCE original primary 유지. 대안31exact/29below와test ASL/APL의 작은 recall↑/FPR↓·F1↓를 freeze/selection 기록에서 확인.286-item symmetric 정책과 별개. |

## 무엇을 새로 계산했는가

표시 순서 permutation, 기존6개 운영점 연결/차이 검산, 기존ledger·좌표·영상hash 비교,264개 표시값 대조,PDF typography 검사를 수행했다. Gradient PDF/PNG 두 개만 다시 렌더링했다. 소수둘째자리/<0.01은 표시만 변경하며 원정밀도는 CSV에 유지한다. 새 threshold fitting, AP/F1 재평가, model inference, gradient backward, t-SNE fitting, silhouette 계산, sampling, 대표·사례 선정, 학습은 모두0회다. A–C/60개 소견진단/기존6정책을 재실행하지 않았다.

Figure2에서 현재 A/B는 **Lung Lesion, DEV-A/DEV-B 모두 PA**이며 과거 Pleural Thickening/Effusion의 A/B가 아니다. t-SNE 좌표와 silhouette는 기존 값을 그대로 확인했다. 확대는 전체 영상이며 병변 위치/crop/임상 원인을 새로 표시하지 않았다. Figure2 ledger는 기존 저장 full-split score이며 replay score로 바꾸지 않았다.

## 재생성 지침

`paper_plot_style.py`의 LOSS_ORDER/LOSS_LABELS/order_presentation_rows가 공통 표시 기준이다. `final_display_alignment.py`는 저장 결과만 읽어 별도 presentation/으로 내보내며 source file을 덮어쓰지 않는다. `render_all_loss_single_column.py`는 새 single_column_315_family_order/에만 쓴다. 실행은 프로젝트 root에서 기존 Python 환경으로 두 표시 스크립트를 순서대로 호출한다. 기존 혼합 분석/렌더 스크립트(예: render_overview_tail_cases.py는 silhouette 계산 포함)는 이번 표시 업데이트에 사용하지 않았다. 모든 과거 분석 스크립트의 실행 순서를 바꾼 것으로 해석하지 않는다.

두 gradient는 각각 `\\includegraphics[width=\\columnwidth]{gradient_common_state.pdf}` 또는 own_state를 사용한다. 원PDF폭3.15inch를 유지해야8–9pt가 유지된다. Group크기는 Head9/Medium11/Tail6, 위 패널은 class-equal mean absolute logit gradient의 same-state BCE 대비 비, 아래는 total absolute gradient allocation share의 비다. Common과own을 합치거나 반복BCE를 독립 관측으로 세지 않는다.

현재 원고는66-item cap을 명시적으로 채택했으므로 이를286-item 정책으로 바꾸지 않았다. 이전 전달된286-item 정책 자체는 완료된 별도 자료이며 이번 ZIP에서 수치를 섞지 않는다. 새 핵심 그림이나 main.tex를 서버에서 임의로 교체하지 않는다.

## 추가 seed

추가seed 작업과 스케줄은 변경하지 않았다. 아래는 이번 read-only 조회 시점의 기존 campaign/평가 state 기준이다. 완성되지 않은 matrix를3-seed 결과로 합치지 않는다. 완료 후 별도 전달 범위는 기존primary protocol 및 전체11loss matrix이며 이번 표시 ZIP과 분리한다. 이 작업이 새 상시감시/자동전송을 설치한 것은 아니다.

'''
    report+='조회시각(UTC): '+datetime.now(timezone.utc).isoformat()+'\n\n'+json.dumps(status,ensure_ascii=False,indent=2)+'\n'
    (OUT/'DISPLAY_AND_ALIGNMENT_CHECK.md').write_text(report)
    b.put(OUT/'validation.json',dict(status='passed',source_files_unchanged=len(SOURCES),loss_order=LOSS_ORDER,
        gradient_original_values_equal=264,AB_ledger_rows_equal=4,new_gradient_renders=2,new_fits=0,
        new_inference=0,new_gradient_backward=0,new_training=0,seed_jobs_modified=False,web_figures_available=False))
    dest=b.ROOT/'reports/web_gpt_handoff'/('ml4h_display_alignment_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    shutil.copytree(OUT,dest);code=dest/'code';code.mkdir()
    for name in ['paper_plot_style.py','render_all_loss_single_column.py','final_display_alignment.py']:
        shutil.copyfile(b.ROOT/'scripts'/name,code/name)
    files=sorted(p for p in dest.rglob('*') if p.is_file())
    with (dest/'manifest.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['path','bytes','sha256'])
        w.writerows((p.relative_to(dest).as_posix(),p.stat().st_size,b.sha(p)) for p in files)
    archive=dest.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(dest.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(dest).as_posix())
    with zipfile.ZipFile(archive) as z:
        for p in files:assert hashlib.sha256(z.read(p.relative_to(dest).as_posix())).hexdigest()==b.sha(p)
        print(json.dumps(dict(zip=str(archive.relative_to(b.ROOT)),files=len(z.namelist()),bytes=archive.stat().st_size,seeds=status),indent=2))


if __name__=='__main__':main()
