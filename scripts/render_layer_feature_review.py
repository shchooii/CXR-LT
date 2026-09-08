"""Layer t-SNE and original-space silhouettes on fixed, matched patient cohorts."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/ml4h-threshold-mpl')
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.layer_feature_analysis import MODELS,PRIVATE,PUBLIC
from scripts.run_layer_feature_exports import complete
import scripts.render_linked_visual_review as review
import scripts.render_linked_paper_figures as paper

COMPARISONS=((('bce','focal','cb'),'l0_l1_l2'),(('bce','apl','mfm'),'l0_l3_l4'))

def main():
    assert all(complete(loss) for loss in MODELS),'Missing features; do not render incomplete set'
    review.MODELS=MODELS;review.PRIVATE=PRIVATE;review.PUBLIC=PUBLIC;review.COMPARISONS=COMPARISONS
    review.main()
    paper.MODELS=MODELS;paper.PRIVATE=PRIVATE;paper.PUBLIC=PUBLIC;paper.OUT=PUBLIC/'paper';paper.COMPARISONS=COMPARISONS
    paper.DISPLAY={loss:f'L{i} {loss.upper()}' for i,loss in enumerate(MODELS)}
    paper.main()
    selection=PUBLIC.parent/'selection.json';s=json.loads(selection.read_text());s['new_representative_tsne_completed']=True
    s['feature_analysis_path']='features/';selection.write_text(json.dumps(s,ensure_ascii=False,indent=2)+'\n')
    print('Completed all five layer representatives on development and test.',flush=True)

if __name__=='__main__':main()
