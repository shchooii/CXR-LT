"""Repackage completed evidence with revised single-column figures; no analysis."""
import csv
import hashlib
import json
import shutil
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HANDOFF = ROOT / 'reports/web_gpt_handoff'
SOURCE = HANDOFF / 'ml4h_all_loss_diagnostic_20260907_114307'
FIGURES = ROOT / 'reports/ml4h_findings/analyses/all_loss_diagnostic_20260907/single_column'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert json.loads((FIGURES / 'typography_validation.json').read_text())['status'] == 'passed'
    dest = HANDOFF / ('ml4h_all_loss_single_column_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    shutil.copytree(SOURCE, dest)
    shutil.copytree(FIGURES, dest / 'single_column')
    for name in ['render_all_loss_single_column.py', 'package_all_loss_single_column.py']:
        shutil.copyfile(ROOT / 'scripts' / name, dest / 'code' / name)
    history = dest / 'history_wide_review'
    history.mkdir()
    for name in ['ALL_LOSS_REVIEW.pdf', 'ALL_LOSS_REVIEW.png', 'typography.json', 'figure_validation.json']:
        shutil.move(str(dest / name), str(history / name))
    for name in ['START_HERE.md', 'WEB_GPT_PASTE.md']:
        shutil.copyfile(dest / name, history / name)
    (dest / 'START_HERE.md').write_text('''# 최신 전달본: single-column 배치 수정

이번 수정은 그림 표시와 배치만 변경했다. 기존 전체11loss 진단과 이전 보충 분석은 그대로다. 새 inference/gradient/threshold fitting/seed 작업은 없다.

논문 삽입 검토에는 `single_column/common_state.pdf`와 `single_column/own_state.pdf`를 사용한다. 각각 폭3.25inch, 글씨8–9pt이며 PDF vector text와 300dpi PNG를 제공한다. 상태별로 상단 native gradient / 하단 allocation share를 묶었다. `single_column/CAPTIONS_AND_PLACEMENT.md`에 캡션과 삽입 지침이 있다. 기존6.5inch 검토본은 history_wide_review/에 보존했으며 한 column으로 축소해 사용하지 않는다.

표시는 소수 둘째 자리, 작은 양수는 <0.01로 통일했다. 표시만 반올림했고 원정밀도 결과는 바꾸지 않았다. 264개 원값 일치, 글자 겹침/페이지 이탈/NA=0은 single_column/typography_validation.json에서 확인했다.

ALL_LOSS_DIAGNOSTIC_FINDINGS.md, MANUSCRIPT_TEXT.md, TAIL_COMPARISON.md와 root CSV가 진단의 근거다. completed_operating_point_work/에는 앞서 완료한 Tail consistency/FPR-cap 및 이전 A–C를 유지한다. 공통/own 상태와 dev/test를 합치지 않는다. Primary seed42와 추가 seed를 합치지 않는다.

최신 웹 원고 자체는 이 서버에서 편집·컴파일하지 않았다. 이번 두 그림은 삽입 후보이며 본문/appendix 배치를 임의로 확정하지 않는다. 원시 식별자·영상·logit/gradient cache·checkpoint는 포함하지 않았다.
''')
    old_text = (history / 'WEB_GPT_PASTE.md').read_text()
    (dest / 'WEB_GPT_PASTE.md').write_text('''# 최신 웹 GPT 지침: 한 column용 그림으로 교체

이번 추가 변경은 표시와 배치뿐이야. START_HERE.md와 single_column/CAPTIONS_AND_PLACEMENT.md를 먼저 읽어 줘. 기존 넓은 ALL_LOSS_REVIEW는 history_wide_review/에 있고, 이를 축소해서 논문에 넣지 마.

새 후보는 single_column/common_state.pdf와 own_state.pdf야. 각3.25inch, 글씨8–9pt, 과학적 표기 없이 소수 둘째 자리와 <0.01을 사용했어. 긴 설명은 캡션으로 옮겼어. 원값264개는 불변이므로 반올림된 그림 값으로 통계를 다시 계산하지 마. 각각 별도 figure로 columnwidth에 삽입하고, 최종 본문/appendix 위치는 먼저 보고해 줘. 기존 t-SNE 등은 이번 수정 대상이 아니야.

해석 시 F1이 오른8개 loss는 own-state normalized allocation에서는 Tail 양성↑/음성↓를 공유하지만 F1이 감소한 PGL도 그 패턴을 보여. 따라서 이를 F1 개선의 충분조건/인과 설명으로 쓰지 마. Native gradient와 common-state allocation에서는 동일한 패턴을 공유하지 않는다는 구분도 유지해.

아래는 이전 진단의 연구 지침이며 그림 파일 위치와 배치에서는 위 최신 지침을 우선해.

'''+old_text)
    (dest / 'layout_update_provenance.json').write_text(json.dumps({
        'previous_packet': SOURCE.name, 'layout_only': True,
        'new_analysis': False, 'new_primary_results': False,
        'original_evidence_preserved': True,
        'wide_review_moved_to': 'history_wide_review',
        'figure_validation': 'single_column/typography_validation.json',
    }, indent=2)+'\n')
    # Ensure all prior evidence remains byte-identical, excluding revised navigation files.
    moved = {'ALL_LOSS_REVIEW.pdf','ALL_LOSS_REVIEW.png','typography.json','figure_validation.json'}
    for p in SOURCE.rglob('*'):
        if not p.is_file(): continue
        rel=p.relative_to(SOURCE)
        if str(rel) in {'manifest.csv','manifest.sha256','START_HERE.md','WEB_GPT_PASTE.md'}: continue
        target=(history/p.name) if str(rel) in moved else dest/rel
        assert sha(p)==sha(target), str(rel)
    files=sorted(p for p in dest.rglob('*') if p.is_file() and p.relative_to(dest).as_posix() not in {'manifest.csv','manifest.sha256'})
    with (dest/'manifest.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['path','bytes','sha256'])
        writer.writerows((p.relative_to(dest).as_posix(),p.stat().st_size,sha(p)) for p in files)
    (dest/'manifest.sha256').write_text(''.join(f'{sha(p)}  {p.relative_to(dest).as_posix()}\n' for p in files))
    archive=dest.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(dest.rglob('*')):
            if p.is_file(): z.write(p,p.relative_to(dest).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist())<180
        for p in files:
            assert hashlib.sha256(z.read(p.relative_to(dest).as_posix())).hexdigest()==sha(p)
        count=len(z.namelist())
    print(json.dumps({'zip':str(archive.relative_to(ROOT)),'files':count,'sha256':sha(archive),'bytes':archive.stat().st_size,'status':'passed'},indent=2))


if __name__ == '__main__':
    main()
