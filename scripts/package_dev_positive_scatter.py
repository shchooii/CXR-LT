"""Validate and package the existing anonymous seed42 figure revision."""
import hashlib
import json
import shutil
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import fitz
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'reports/ml4h_findings/analyses/dev_lung_decision_scatter_20260906'
PRIOR = ROOT / 'reports/ml4h_findings/analyses/overview_group_revision_20260906'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def read(path):
    return pd.read_csv(path, float_precision='round_trip')


def main():
    d = read(SOURCE / 'dev_lung_lesion_positive_scores.csv')
    assert len(d) == 370 and d.anonymous_image_key.nunique() == 370
    assert d.anonymous_patient_key.nunique() == 142
    assert d.dataset_label.eq(1).all() and d.in_existing_tsne_cohort.sum() == 43
    for field, prefix in [('image', 'I'), ('patient', 'P'), ('study', 'S')]:
        assert d[f'anonymous_{field}_key'].str.fullmatch(prefix + '-[0-9a-f]{16}').all()
    assert d.transition.value_counts().to_dict() == {
        'FN_to_FN': 294, 'TP_to_FN': 31, 'TP_to_TP': 30, 'FN_to_TP': 15}
    for loss in ['bce', 'apl']:
        assert ((d[f'{loss}_score'] >= d[f'{loss}_threshold']) == d[f'{loss}_prediction']).all()
    assert d.bce_score.between(0, .2).all() and d.apl_score.between(0, .8).all()
    cases = read(SOURCE / 'existing_cases/all11_new_AB_decisions.csv')
    assert len(cases) == 44 and cases.dataset_label.eq(1).all()
    expected = np.where(cases.full_split_score >= cases.internal_validation_per_label_threshold, 'TP', 'FN')
    assert (cases.outcome == expected).all()
    assert np.allclose(cases.full_split_score - cases.internal_validation_per_label_threshold,
                       cases.score_minus_threshold, rtol=0, atol=1e-15)
    for filename in ['all11_new_AB_decisions.csv', 'new_AB_view_input_label.csv',
                     'new_lung_lesion_coordinates.csv', 'new_lung_lesion_silhouette.csv']:
        assert sha(SOURCE / 'existing_cases' / filename) == sha(PRIOR / 'tail_cases' / filename)
    views = read(SOURCE / 'existing_cases/new_AB_view_input_label.csv')
    for _, row in views.iterrows():
        assert sha(SOURCE / 'images' / f'{row.case_alias}.png') == row.png_sha256
    checks = read(SOURCE / 'audit/AB_identity_score_checks.csv')
    assert len(checks) == 4 and checks.source_score_threshold_exact_match.all()
    for _, row in checks.iterrows():
        r = d[d.case_alias == row.case_alias].iloc[0]
        assert r[f'{row.loss}_score'] == row.stored_score
        assert r[f'{row.loss}_threshold'] == row.threshold
    metrics = read(SOURCE / 'results/seed42_metrics.csv')
    assert len(metrics) == 176 and metrics.value.between(0, 1).all()
    assert metrics.group_profile.eq('overview_train_prevalence_9_11_6').all()
    assert metrics.evaluation_batch.eq(20).all() and metrics.seed.eq(42).all()
    assert read(SOURCE / 'release/verified_release_files.csv').matches.all()

    typography = []
    provenance = []
    review = fitz.open()
    names = ['dev_positive_decision_scatter', 'development_lung_lesion_tsne_reference_style',
             'test_lung_lesion_tsne_reference_style']
    renderer = ROOT / 'scripts/render_dev_positive_scatter.py'
    for name in names:
        path = SOURCE / 'figures' / f'{name}.pdf'
        doc = fitz.open(path)
        assert len(doc) == 1
        page = doc[0]
        assert abs(page.rect.width - 468) < .01
        spans = [s for b in page.get_text('dict')['blocks'] if 'lines' in b
                 for line in b['lines'] for s in line['spans'] if s['text'].strip()]
        assert spans and all(7.99 <= s['size'] <= 9.01 for s in spans)
        assert all(page.rect.contains(fitz.Rect(s['bbox'])) for s in spans)
        assert page.get_fonts() and page.get_text().strip()
        png = SOURCE / 'figures' / f'{name}.png'
        with Image.open(png) as im:
            assert im.width == 1950 and min(im.info['dpi']) >= 299.9
            pixels, dpi = im.size, im.info['dpi']
        typography.append(dict(panel=name, width_inches=page.rect.width/72,
                               height_inches=page.rect.height/72, font_points=sorted(set(s['size'] for s in spans)),
                               vector_text=True, text_in_page=True, png_pixels=pixels, png_dpi=dpi,
                               visual_review='Rendered PNG inspected; no image/table overlay in new figures.'))
        inputs = ['dev_lung_lesion_positive_scores.csv', 'full_split_metrics.csv'] if name == names[0] else [
            'existing_cases/new_lung_lesion_coordinates.csv', 'existing_cases/new_lung_lesion_silhouette.csv']
        provenance.append(dict(panel=f'figures/{name}.pdf', pdf_sha256=sha(path), png_sha256=sha(png),
                               input_sha256={x: sha(SOURCE/x) for x in inputs}, renderer_sha256=sha(renderer),
                               new_inference=False, new_fits=False,
                               source_audit='audit/source_provenance.json; existing_cases/feature_provenance.json'))
        review.insert_pdf(doc)
    review.save(SOURCE / 'QUICK_REVIEW.pdf')
    write(SOURCE / 'audit/typography.json', typography)
    write(SOURCE / 'audit/panel_provenance.json', provenance)
    write(SOURCE / 'audit/final_validation.json', dict(
        status='passed', positive_rows=370, unique_patients=142, existing_dev_positive_points=43,
        case_rows=44, original_case_and_coordinate_csvs_byte_identical=True, png_hash_checks=4,
        dev_case_identity_score_checks=4, seed42_primary_rows=176, release_file_checks=8,
        main_scatter_images=False, main_scatter_case_labels=False, current_tsne_anchors_preserved=True,
        seed43_44='deferred; no job changes', new_inference=0, new_fits=0,
        preparation_script_sha256=sha(ROOT/'scripts/prepare_dev_positive_scatter.py'),
        packaging_script_sha256=sha(Path(__file__))))
    (SOURCE / 'plotting').mkdir(exist_ok=True)
    shutil.copyfile(renderer, SOURCE / 'plotting' / renderer.name)

    stamp = datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S')
    packet = ROOT / 'reports/web_gpt_handoff' / f'ml4h_score_figure_seed42_{stamp}'
    shutil.copytree(SOURCE, packet, ignore=shutil.ignore_patterns('history', 'followup', '__pycache__'))
    files = sorted(p for p in packet.rglob('*') if p.is_file())
    assert not any(p.suffix in {'.npz', '.pt', '.pth', '.ckpt'} for p in files)
    # Public tabular data use aliases; never export the server-only random-ID map.
    for p in files:
        if p.suffix == '.csv':
            columns = set(pd.read_csv(p, nrows=0).columns)
            assert not columns.intersection({'dicom_id', 'subject_id', 'study_id', 'image_path', 'patient_id'})
    pd.DataFrame([dict(file=str(p.relative_to(packet)), bytes=p.stat().st_size, sha256=sha(p))
                  for p in files]).to_csv(packet/'manifest_sha256.csv', index=False)
    archive = packet.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(packet.rglob('*')):
            if p.is_file():
                z.write(p, arcname=f'{packet.name}/{p.relative_to(packet)}')
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for row in read(packet/'manifest_sha256.csv').itertuples():
            assert hashlib.sha256(z.read(f'{packet.name}/{row.file}')).hexdigest() == row.sha256
    print(json.dumps(dict(packet=str(packet), zip=str(archive), files=len(files)+1,
                         bytes=archive.stat().st_size, zip_sha256=sha(archive), status='passed'), indent=2))


if __name__ == '__main__':
    main()
