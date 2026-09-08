"""Validation-only fitting of global, group and class F1 decision thresholds."""
import numpy as np

GROUPS = {'head':(0,2,4,12,14,16,20,24),
          'medium':(1,3,5,6,8,9,10,13,15,22),
          'tail':(7,11,17,18,19,21,23,25)}


def validate(labels, scores):
    y=np.asarray(labels);p=np.asarray(scores,dtype=np.float32)
    if y.ndim!=2 or y.shape!=p.shape or not len(y) or not y.shape[1]:
        raise ValueError('Expected matching non-empty [images,classes] arrays')
    if not np.isin(y,(0,1)).all() or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError('Expected binary labels and finite probabilities')
    return y.astype(bool),p


def divide(a,b):
    a,b=np.broadcast_arrays(a,b)
    return np.divide(a,b,out=np.zeros(a.shape,dtype=np.float64),where=b!=0)


def confusion(labels, predicted):
    return (np.sum(labels&predicted,axis=0),np.sum(~labels&predicted,axis=0),
            np.sum(labels&~predicted,axis=0))


def f1_metrics(labels,scores,thresholds,groups=GROUPS):
    y,p=validate(labels,scores)
    thresholds=np.asarray(thresholds,dtype=np.float32)
    if thresholds.shape!=(y.shape[1],):raise ValueError('One threshold per class required')
    tp,fp,fn=confusion(y,p>=thresholds)
    result={}
    for group,indices in {'all':tuple(range(y.shape[1])),**groups}.items():
        idx=np.asarray(indices,dtype=int)
        result[group]={'macro_f1':float(divide(2*tp[idx],2*tp[idx]+fp[idx]+fn[idx]).mean()),
                       'micro_f1':float(divide(2*tp[idx].sum(),(2*tp[idx]+fp[idx]+fn[idx]).sum())),
                       'tp':int(tp[idx].sum()),'fp':int(fp[idx].sum()),'fn':int(fn[idx].sum())}
    return result


def best_threshold(objective,grid):
    values=np.asarray(objective)
    best=np.flatnonzero(values==values.max())
    distances=np.abs(grid[best]-np.float32(.5))
    return grid[best[distances.argmin()]]


def fit_policies(validation_labels,validation_scores,grid,groups=GROUPS):
    y,p=validate(validation_labels,validation_scores)
    grid=np.asarray(grid,dtype=np.float32)
    if grid.ndim!=1 or not len(grid) or not np.isfinite(grid).all() or not np.all(np.diff(grid)>0):
        raise ValueError('Grid must be finite, unique, ascending')
    if np.any((grid<=0)|(grid>=1)):raise ValueError('Threshold grid must lie in (0,1)')
    indices=[i for ids in groups.values() for i in ids]
    if len(indices)!=y.shape[1] or set(indices)!=set(range(y.shape[1])):
        raise ValueError('Groups must partition the class indices exactly once')
    counts=np.asarray([confusion(y,p>=threshold) for threshold in grid])
    tp,fp,fn=counts[:,0],counts[:,1],counts[:,2]
    class_f1=divide(2*tp,2*tp+fp+fn)
    policies={'fixed_0p5':np.full(y.shape[1],.5,dtype=np.float32)}
    curves={}
    for group,ids in {'all':tuple(range(y.shape[1])),**groups}.items():
        ids=np.asarray(ids)
        group_tp,group_fp,group_fn=tp[:,ids].sum(1),fp[:,ids].sum(1),fn[:,ids].sum(1)
        curves[group]={'macro_f1':class_f1[:,ids].mean(1),
                       'micro_f1':divide(2*group_tp,2*group_tp+group_fp+group_fn)}
    for average in ('micro','macro'):
        threshold=best_threshold(curves['all'][average+'_f1'],grid)
        policies['global_'+average]=np.full(y.shape[1],threshold,dtype=np.float32)
        group_thresholds=np.full(y.shape[1],.5,dtype=np.float32)
        for group,ids in groups.items():
            group_thresholds[list(ids)]=best_threshold(curves[group][average+'_f1'],grid)
        policies['group_'+average]=group_thresholds
    per_class=np.full(y.shape[1],.5,dtype=np.float32)
    for c in range(y.shape[1]):
        if 0<y[:,c].sum()<len(y):
            # Match the training implementation's float32 objective and tie rule.
            objective=divide(2*tp[:,c],2*tp[:,c]+fp[:,c]+fn[:,c]).astype(np.float32)
            per_class[c]=best_threshold(objective,grid)
    policies['per_class']=per_class
    return policies,curves
