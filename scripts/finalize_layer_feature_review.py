"""Finish the fixed-cohort layer feature review and verify publication assets."""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/ml4h-threshold-mpl')
from pathlib import Path
import sys, json, hashlib
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import fitz
import numpy as np
import pandas as pd
from scripts.layer_feature_analysis import MODELS, PRIVATE, PUBLIC, OLD_PRIVATE
from scripts.run_layer_feature_exports import complete
from scripts.paper_plot_style import STYLE_VERSION
import scripts.render_layer_feature_review as layer


def main():
    assert all(complete(loss) for loss in MODELS)
    # Re-render only paper layout; projections and source measurements stay fixed.
    layer.review.MODELS = MODELS
    p = layer.paper
    p.MODELS = MODELS; p.PRIVATE = PRIVATE; p.PUBLIC = PUBLIC
    p.OUT = PUBLIC / 'paper'; p.COMPARISONS = layer.COMPARISONS
    p.DISPLAY = {loss: f'L{i} {loss.upper()}' for i, loss in enumerate(MODELS)}
    p.main()
    measurements = pd.read_csv(PUBLIC / 'silhouette.csv')
    assert len(measurements) == 20
    assert not measurements.duplicated(['split', 'loss', 'finding']).any()
    assert set(measurements.loss) == set(MODELS)
    assert np.isfinite(measurements.silhouette_original).all()
    cohort_checks = []
    for split in ('development', 'test'):
        with np.load(PRIVATE / f'{split}_cohort.npz', allow_pickle=False) as new, np.load(OLD_PRIVATE / f'{split}_cohort.npz', allow_pickle=False) as old:
            for key in ('indices', 'masks', 'labels', 'class_indices', 'class_names', 'dicom_id', 'subject_id', 'image_path'):
                np.testing.assert_array_equal(new[key], old[key])
            assert len(np.unique(new['subject_id'])) == len(new['subject_id'])
            cohort_checks.append({'split': split, 'images': len(new['subject_id']), 'unchanged_patient_image_order_labels_masks': True})
    audit = json.loads((PUBLIC / 'feature_replay_audit.json').read_text())
    assert len(audit) == 10 and all(x['status'] == 'completed' and x['batch_size'] == 20 for x in audit)
    records = []
    proof = fitz.open()
    captions = ['% Review candidates only: final main-paper / appendix placement is not selected.\n']
    for split in ('development', 'test'):
        for models, group in layer.COMPARISONS:
            name = f'{split}_tsne_{group}'
            with fitz.open(p.OUT / f'{name}.pdf') as doc:
                assert len(doc) == 1 and abs(doc[0].rect.width - 468) < .1
                spans = [s for b in doc[0].get_text('dict')['blocks'] if 'lines' in b for l in b['lines'] for s in l['spans']]
                assert min(s['size'] for s in spans) >= 7.99
                assert split.title() in doc[0].get_text()
                assert all(p.DISPLAY[m] in doc[0].get_text() for m in models)
                assert all(font[1] != 'n/a' for font in doc[0].get_fonts())
                proof.insert_pdf(doc)
                records.append({'file': f'paper/{name}.pdf', 'width_inches': 6.5, 'min_font_pt': min(s['size'] for s in spans), 'embedded_fonts': True})
            head, tail = (200, 72) if split == 'development' else (200, 140)
            captions.append(r'\begin{figure*}[t]' + '\n' + r'\centering' + '\n'
                + r'\includegraphics[width=\textwidth]{visualizations/05_layer_representatives/features/paper/' + name + '.pdf}\n'
                + r'\caption{' + f'{split.title()} class-conditioned feature projections for ' + ', '.join(p.DISPLAY[m] for m in models)
                + f'. Pleural Effusion (Head; {head} positive and {head} negative images) and Pleural Thickening (Tail; {tail} positive and {tail} negative images) use the same fixed patient cohorts across models, with one image per patient. '
                + 'Layer representatives maximize internal-validation macro-mAP within the adapted objective categories; L2 includes frequency-based CB/DB and ranking-based DR. '
                + 'The 768-dimensional class-specific decoder query is L2-normalized. Each t-SNE is fitted independently (perplexity 30; PCA initialization; automatic learning rate; 1,000 iterations; seed 42); axes and directions are not comparable across panels. '
                + r'$S$ is the positive/negative-label silhouette in the normalized original feature space, not in the two-dimensional projection. '
                + 'Blue filled and vermilion open circles denote dataset-positive and dataset-negative images; black crosses and vermilion plus signs denote FN and FP using saved full-split scores and per-class thresholds selected on internal validation. '
                + 'A (Tail) and B (Head) identify unchanged candidate image anchors originally selected using BCE/Hill/APL; those original recovery/loss categories need not hold for the new representatives. '
                + 'The balanced, two-finding exploratory sample does not estimate population prevalence or establish equivalent performance. BCE is repeated as a common reference using the same embedding.}\n'
                + r'\label{fig:' + name.replace('_', '-') + '}\n' + r'\end{figure*}' + '\n')
    proof.save(PUBLIC / 'LAYER_TSNE_REVIEW.pdf'); proof.close()
    (p.OUT / 'figure_inserts.tex').write_text('\n'.join(captions))
    table = '| Layer / loss | Dev Head | Dev Tail | Test Head | Test Tail |\n|---|---:|---:|---:|---:|\n'
    for i, loss in enumerate(MODELS):
        vals = [float(measurements[(measurements.loss == loss) & (measurements.split == split) & (measurements.finding == finding)].silhouette_original.iloc[0])
                for split in ('development', 'test') for finding in ('Pleural Effusion', 'Pleural Thickening')]
        table += f'| L{i} {loss.upper()} | ' + ' | '.join(f'{v:.4f}' for v in vals) + ' |\n'
    explanation = ('\nHead = Pleural Effusion, Tail = Pleural Thickening. 원 feature 공간의 label-conditioned silhouette이며 t-SNE 좌표에서 구한 값이 아니다. '
                   '두 소견과 두 split에서 BCE가 가장 높지만, 이 설명용 관찰은 loss 무효과·성능 동등성 또는 전체 Tail 표현에 대한 결론이 아니다. '
                   'MFM Head는 양성/음성 silhouette가 비대칭이므로 전체 평균만 해석하지 말고 silhouette.csv의 부호별 값도 함께 확인한다.\n')
    (PUBLIC / 'SILHOUETTE_SUMMARY.md').write_text('# Layer 대표 원 feature silhouette\n\n' + table + explanation)
    validation = dict(status='passed', style_version=STYLE_VERSION, models=list(MODELS), feature_exports=10,
        unique_embeddings=20, silhouette_rows=20, cohort_checks=cohort_checks, publication_tsne_figures=records,
        review_pdf_pages=4, scores_and_thresholds_modified=False, final_placement_selected=False,
        max_feature_replay_score_difference=max(x['new_vs_saved_score_max_abs'] for x in audit),
        feature_replay_decisions_changed=sum(x['new_vs_saved_decisions_changed'] for x in audit),
        paper_figure_sha256={str(f.relative_to(PUBLIC)): hashlib.sha256(f.read_bytes()).hexdigest() for f in p.OUT.glob('*tsne*.pdf')})
    (PUBLIC / 'validation.json').write_text(json.dumps(validation, indent=2) + '\n')
    print(json.dumps(validation, indent=2))


if __name__ == '__main__':
    main()
