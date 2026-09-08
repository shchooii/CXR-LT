"""Draw a reviewable layout only; no simulated embeddings, images or metrics."""
import os
from pathlib import Path
import sys

os.environ.setdefault('MPLCONFIGDIR','/tmp/ml4h-threshold-mpl')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scripts.paper_plot_style import apply_style, GROUP_STYLES, GRAY, GRID

OUT=ROOT/'reports/ml4h_findings/visualizations/00_layout_review'


def box(ax,x,y,w,h,text,size=9,edge=GRID):
    ax.add_patch(Rectangle((x,y),w,h,facecolor='white',edgecolor=edge,linewidth=1))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=size,linespacing=1.55)


def render(models,stem):
    fig,ax=plt.subplots(figsize=(11,8.8))
    fig.subplots_adjust(left=.02,right=.98,bottom=.02,top=.98)
    ax.set(xlim=(0,100),ylim=(0,100));ax.axis('off')
    ax.text(1,98,'Linked representation and error cases',fontsize=15,weight='bold',va='top')
    ax.text(1,94,'LAYOUT PROPOSAL ONLY | No computed t-SNE, silhouette or selected X-ray cases',fontsize=9,color=GRAY)
    ax.text(1,89,'A  Same images across models; one finding at a time',weight='bold',fontsize=11)
    for i,model in enumerate(models):
        x=9+i*30
        ax.text(x+14,85.5,model,ha='center',weight='bold',fontsize=11)
        box(ax,x,62,28,21,'Head finding: to be agreed\n\nActual t-SNE goes here\nFeature-space silhouette: pending')
        box(ax,x,38,28,21,'Tail finding: to be agreed\n\nActual t-SNE goes here\nFeature-space silhouette: pending')
    ax.text(1,72,'HEAD',rotation=90,va='center',color=GROUP_STYLES['head'][0],fontsize=10)
    ax.text(1,48,'TAIL',rotation=90,va='center',color=GROUP_STYLES['tail'][0],fontsize=10)
    ax.text(9,35,'Filled navy: label positive    Open gray: label negative    X: error    A / B: linked cases',fontsize=8.5)
    ax.text(1,31,'B  Exact radiographs corresponding to points A and B above',weight='bold',fontsize=11)
    for x,case,description in [(1,'A','Tail: missed by BCE, recovered by comparator'),
                                (51,'B','Head: detected by BCE, missed by comparator')]:
        ax.text(x,27,description,fontsize=8.5)
        box(ax,x,6,19,19,f'Case {case}\n\nActual X-ray\n(not selected)',size=9,edge=GRAY)
        box(ax,x+20,6,27,19,'Same image; all compared models\n\nModel | score | threshold | decision\n\nLabel and co-occurring findings',size=8)
    ax.text(1,2,'Review candidates, not final case selection. If a case stratum is empty, report zero; do not manufacture it.',fontsize=8,color=GRAY)
    for extension in ('png','pdf','svg'):
        fig.savefig(OUT/f'{stem}.{extension}',dpi=180,bbox_inches='tight')
    plt.close(fig)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    apply_style()
    render(('BCE','Focal','APL'),'linked_layout_bce_focal_apl')
    render(('BCE','PGL','DR'),'linked_layout_bce_pgl_dr')
    (OUT/'README.md').write_text('''# 실제 그림 생성 전 구성 확인안

이 파일은 배치만 보여준다. t-SNE 점, silhouette 값, 실제 X-ray는 아직 넣지 않았다.

## 제안

- 위쪽: 같은 영상 집합의 t-SNE를 모델별로 나란히 놓는다. 행은 Head/Tail의 검토 후 선정할 소견, 열은 모델이다. 각 패널에 투영 전 feature의 silhouette를 붙인다. 모델마다 별도 투영한 좌표를 서로 정렬된 좌표로 해석하지 않는다.
- 아래쪽: 위 산점도의 A/B 표시와 동일한 실제 X-ray를 연결한다. Tail의 FN 회복과 Head의 TP 손실을 함께 보여준다. 각 영상에 비교 모델 전체의 score, 내부 validation threshold, 판정, 동반 소견을 붙인다.
- 현재 주 비교 BCE/Focal/APL과 추가 비교 BCE/PGL/DR는 같은 배치를 공유한다. 선정 근거와 11개 전체 수치는 model_selection.md 및 model_selection_all11.csv에 있다. 이전 BCE/CB/DB 배치안은 대체됐다. 이 열 배치가 다른 모델을 정량 분석에서 제외한다는 뜻은 아니다. 보편적 best/worst 순위를 주장하지 않는다.
- 대표 소견·영상은 미확정이다. 실제 표본 중 요구한 변화가 없는 경우 사례를 강제로 만들지 않는다. 반대 방향 사례와 지속 FN도 전체 오류 집계에서 함께 검토한다.
- Threshold 6정책 비교와 내부 validation/dev fitting-source 민감도는 별도 표로 연결한다. 같은 모델의 threshold만 바꾸어 t-SNE를 여섯 번 다시 그리지 않는다.
- 본문/appendix 배치와 최종 크기는 미확정이다. 추가 비교가 자동으로 appendix에 배정된 것은 아니다.
- X-ray 확대는 실제 후보 영상에서 필요한 범위를 확인한 뒤 inset 구성을 제안한다. t-SNE 좌표는 병변 위치가 아니며, 이 배치안에서 병변 crop 위치를 임의로 정하지 않았다.

공통 색상과 마커는 scripts/paper_plot_style.py 및 VISUAL_STYLE.md를 따른다. 사용자가 구성을 확인하기 전 실제 결과 그림을 추가 생성하지 않는다.
''')
    print(OUT)


if __name__=='__main__':main()
