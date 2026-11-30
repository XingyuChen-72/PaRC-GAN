"""Independent LTCS numerical kernels (never imported by screening/training)."""
import numpy as np
from scipy.spatial.distance import cdist
from parcgan.symptom_reference import MetricSymptomDistribution


def support_validity(leaf_probability,lesion_probability,delta):
    leaf,lesion=np.asarray(leaf_probability),np.asarray(lesion_probability)
    if leaf.ndim < 2 or not np.isfinite(leaf).all() or not np.isfinite(lesion).all() or not np.isfinite(delta) or delta <= 0:
        raise ValueError("finite spatial probability maps and positive evidence threshold required")
    if leaf.shape!=lesion.shape or (leaf<0).any() or (leaf>1).any() or (lesion<0).any() or (lesion>1).any():
        raise ValueError("independent overlapping leaf/lesion probabilities must be in [0,1]")
    evidence=lesion.sum(axis=(-2,-1))
    valid=(leaf*lesion).sum(axis=(-2,-1))/(evidence+1e-6)
    return np.where(evidence>=delta,valid,0.)


def candidate_alignment(support,lesion_probability):
    lesion=np.asarray(lesion_probability)
    support=np.asarray(support)
    if lesion.ndim < 2 or support.shape != lesion.shape or not np.isfinite(lesion).all() or not np.isfinite(support).all() or (lesion<0).any() or (lesion>1).any() or (support<0).any() or (support>1).any():
        raise ValueError("aligned finite support and lesion maps in [0,1] required")
    csa=(lesion*np.asarray(support)).sum(axis=(-2,-1))/(lesion.sum(axis=(-2,-1))+1e-6)
    return csa,1-csa


def mmd_biased(x,y,bandwidth):
    x,y=np.asarray(x,dtype=float),np.asarray(y,dtype=float)
    if x.ndim!=2 or y.ndim!=2 or x.shape[1]!=y.shape[1] or x.shape[1]==0 or not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(bandwidth):
        raise ValueError("aligned finite two-dimensional features and finite bandwidth required")
    if bandwidth<=0 or not len(x) or len(x)!=len(y):
        raise ValueError("MMD requires positive frozen bandwidth and equal nonempty sample sizes")
    def kernel(a,b):
        return np.exp(-cdist(a,b,"sqeuclidean")/(2*bandwidth**2))
    return float(max(0,kernel(x,x).mean()+kernel(y,y).mean()-2*kernel(x,y).mean()))


def detail_consistency(generated,reference,m,lgr,lrr,seed,bandwidth):
    generated,reference=np.asarray(generated),np.asarray(reference)
    if any(not isinstance(v,(int,np.integer)) or isinstance(v,bool) or v<1 for v in (m,lgr,lrr)):
        raise ValueError("positive integer sample and repetition counts required")
    if len(generated)<m or len(reference)<2*m:
        raise ValueError("insufficient common-count MMD samples; no replacement or threshold relaxation")
    # Independent streams make GR and RR schedules invariant to the number of
    # generated samples and to how many repetitions the other branch requests.
    gr_rng=np.random.default_rng(seed)
    rr_rng=np.random.default_rng(seed+1)
    gr=[]
    for _ in range(lgr):
        gi=gr_rng.choice(len(generated),m,replace=False)
        ri=gr_rng.choice(len(reference),m,replace=False)
        gr.append(mmd_biased(generated[gi],reference[ri],bandwidth))
    rr=[]
    for _ in range(lrr):
        indices=rr_rng.choice(len(reference),2*m,replace=False)
        rr.append(mmd_biased(reference[indices[:m]],reference[indices[m:]],bandwidth))
    gr_median,rr_median=float(np.median(gr)),float(np.median(rr))
    return {"score":min(1.,(rr_median+1e-6)/(gr_median+1e-6)),"gr_median":gr_median,
            "rr_median":rr_median,"gr_draws":gr,"rr_draws":rr,"seed":seed}


def novelty_component(generated_to_train,reference_to_train):
    gd,rd=np.asarray(generated_to_train),np.asarray(reference_to_train)
    if gd.ndim!=1 or rd.ndim!=1 or not gd.size or not rd.size or not np.isfinite(gd).all() or not np.isfinite(rd).all() or (gd<0).any() or (rd<0).any():
        raise ValueError("finite nonnegative nonempty nearest-neighbor distance vectors required")
    ratio=np.median(gd)/(np.median(rd)+1e-6)
    duplicate=float(np.mean(gd<np.quantile(rd,.05,method="linear")))
    return {"score":float(np.exp(-abs(np.log(max(ratio,1e-6))))*(1-duplicate)),
            "duplicate_ratio":duplicate,"median_ratio":float(ratio)}


def harmonic_ltcs(components):
    values=np.asarray(components,dtype=float)
    if values.ndim==0 or values.shape[-1]!=4 or not np.isfinite(values).all() or (values<0).any() or (values>1).any():
        raise ValueError("LTCS requires four finite [0,1] independent components")
    return 4/np.sum(1/np.maximum(values,1e-6),axis=-1)


class IndependentSymptomReference:
    def fit(self,attributes,labels,source_ids,kappa=10.,role="metric-ref"):
        if role!="metric-ref":
            raise ValueError("independent LTCS symptom references must come from Dmetric-ref")
        attributes,labels=np.asarray(attributes),np.asarray(labels)
        if labels.ndim!=1 or len(labels)!=len(attributes) or len(source_ids)!=len(labels) or len(set(source_ids))!=len(source_ids):
            raise ValueError("aligned attributes, labels and unique reference IDs required")
        if not len(labels) or min(np.sum(labels==c) for c in np.unique(labels))<3 or not np.isfinite(kappa) or kappa<0:
            raise ValueError("at least three references per class and nonnegative finite kappa required for LOO")
        self.source_ids=set(source_ids)
        self.labels=np.asarray(labels)
        self.prior=MetricSymptomDistribution(kappa).fit(attributes,labels)
        self.loo=self.prior.loo_distances()
        return self

    def scores(self,attributes,labels):
        attributes,labels=np.asarray(attributes),np.asarray(labels)
        if attributes.ndim!=2 or attributes.shape[1]!=9 or labels.ndim!=1 or len(labels)!=len(attributes) or not np.isfinite(attributes).all() or not np.isin(labels,np.unique(self.labels)).all():
            raise ValueError("finite aligned nine-dimensional descriptors with known classes required")
        distances=self.prior.distance(attributes,labels)
        # Independent evaluation uses the specified empirical RR CDF rather
        # than the screening branch's interpolated episode-local CDF.
        return np.array([1-np.mean(self.loo[self.labels==c]<=d) for d,c in zip(distances,labels)])
