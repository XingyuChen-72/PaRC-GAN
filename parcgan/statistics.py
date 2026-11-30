"""Paired crossed-cluster bootstrap and multiplicity correction."""
import numpy as np
from sklearn.metrics import f1_score
from scipy.stats import spearmanr


def holm_adjust(pvalues):
    values=np.asarray(pvalues,dtype=float)
    if values.ndim!=1 or not values.size or not np.isfinite(values).all() or (values<0).any() or (values>1).any():
        raise ValueError("nonempty finite p-value vector in [0,1] required")
    order=np.argsort(values)
    adjusted=np.minimum(1,np.maximum.accumulate((len(values)-np.arange(len(values)))*values[order]))
    result=np.empty_like(values)
    result[order]=adjusted
    return result


def crossed_paired_bootstrap(labels,predictions_a,predictions_b,test_groups,replicates=2000,seed=0,num_classes=5):
    """Predictions have shape [episodes, paired seeds, fixed test images].

    Each replicate draws test leaf groups ONCE and shares this draw across
    all selected episodes, seeds and methods; seeds are never independent units.
    """
    a,b=np.asarray(predictions_a),np.asarray(predictions_b)
    labels,groups=np.asarray(labels),np.asarray(test_groups)
    if labels.ndim!=1 or groups.ndim!=1 or not labels.size or not isinstance(replicates,(int,np.integer)) or replicates<1 or not isinstance(num_classes,(int,np.integer)) or num_classes<2:
        raise ValueError("nonempty one-dimensional labels/groups, positive replicates and at least two classes required")
    if a.shape!=b.shape or a.ndim!=3 or a.shape[-1]!=len(labels) or len(groups)!=len(labels):
        raise ValueError("paired prediction arrays must align with shared test labels/groups")
    if min(a.shape)<1 or not all(np.isin(v,np.arange(num_classes)).all() for v in (labels,a,b)):
        raise ValueError("nonempty prediction dimensions and valid declared class indices required")
    if groups.dtype.kind not in "iuUS" or np.any(groups==""):
        raise ValueError("test groups must use integer or nonempty string identifiers")
    rng=np.random.default_rng(seed)
    unique=np.unique(groups)
    indices={g:np.flatnonzero(groups==g) for g in unique}
    draws=[]
    for _ in range(replicates):
        episodes=rng.integers(a.shape[0],size=a.shape[0])
        sampled_groups=rng.choice(unique,len(unique),replace=True)
        test_index=np.concatenate([indices[g] for g in sampled_groups])
        differences=[]
        for episode in episodes:
            for paired_seed in range(a.shape[1]):
                kwargs=dict(labels=np.arange(num_classes),average="macro",zero_division=0)
                fa=f1_score(labels[test_index],a[episode,paired_seed,test_index],**kwargs)
                fb=f1_score(labels[test_index],b[episode,paired_seed,test_index],**kwargs)
                differences.append(fa-fb)
        draws.append(np.mean(differences))
    draws=np.asarray(draws)
    return {"ci95":np.quantile(draws,[.025,.975],method="linear").tolist(),"draws":draws,
            "p_two_sided":min(1.,2*min((np.sum(draws<=0)+1)/(replicates+1),(np.sum(draws>=0)+1)/(replicates+1)))}


def paired_quality_correlations(records,replicates=2000,seed=0):
    """Carry all budget observations together within generator-checkpoint blocks."""
    ids=[r["generation_set_id"] for r in records]
    if len(set(ids))!=len(ids):
        raise ValueError("generation-set outcomes must not be duplicated over classifier seeds")
    episodes=sorted({r["episode_id"] for r in records})
    rng=np.random.default_rng(seed)
    draws=[]
    for _ in range(replicates):
        selected=[]
        for episode in rng.choice(episodes,len(episodes),replace=True):
            rows=[r for r in records if r["episode_id"]==episode]
            for method in sorted({r["method"] for r in rows}):
                subset=[r for r in rows if r["method"]==method]
                blocks=sorted({r["checkpoint_id"] for r in subset})
                for block in rng.choice(blocks,len(blocks),replace=True):
                    selected.extend(r for r in subset if r["checkpoint_id"]==block)
        utility=[r["delta_macro_f1"] for r in selected]
        correlations=[float(spearmanr([sign*r[key] for r in selected],utility).statistic)
                      for key,sign in (("ltcs",1),("fid",-1),("kid",-1))]
        draws.append(correlations)
    draws=np.asarray(draws)
    if not np.isfinite(draws).all():
        raise ValueError("constant/degenerate quality bootstrap replicates; inspect configuration coverage")
    return {"correlation_draws":draws,"ltcs_minus_fid":draws[:,0]-draws[:,1],"ltcs_minus_kid":draws[:,0]-draws[:,2]}
