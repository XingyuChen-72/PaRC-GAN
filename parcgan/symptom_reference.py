"""Reference-only robust standardization, shrinkage distances and LOO calibration.
No generation or morphology-sampling functionality is included.
"""
from dataclasses import dataclass
import numpy as np
EPS = 1e-6

@dataclass
class MetricSymptomDistribution:
    kappa: float = 10.0
    epsilon: float = EPS

    def fit(self, attributes, labels):
        attributes = np.asarray(attributes, dtype=float)
        labels = np.asarray(labels)
        if attributes.ndim != 2 or attributes.shape[1] != 9 or (not np.isfinite(attributes).all()):
            raise ValueError('expected finite N x 9 attributes')
        self.median = np.median(attributes, axis=0)
        self.scale = 1.4826 * np.median(np.abs(attributes - self.median), axis=0) + self.epsilon
        self.z = (attributes - self.median) / self.scale
        self.labels = labels.copy()
        self.classes = np.unique(labels)
        self.means, self.variances = self.distributions(self.z, labels)
        self.fallback_events = []
        return self

    def distributions(self, standardized, labels):
        groups = {c: standardized[labels == c] for c in np.unique(labels)}
        if any((len(values) < 2 for values in groups.values())):
            raise ValueError('at least two real samples per class needed for covariance')
        variances = {c: values.var(axis=0, ddof=1) for c, values in groups.items()}
        pooled = sum(((len(groups[c]) - 1) * variances[c] for c in groups)) / sum((len(v) - 1 for v in groups.values()))
        means, regularized = ({}, {})
        for c, values in groups.items():
            alpha = len(values) / (len(values) + self.kappa)
            means[c] = values.mean(0)
            regularized[c] = alpha * variances[c] + (1 - alpha) * pooled + self.epsilon
        return (means, regularized)

    def distance(self, attributes, labels):
        z = (np.asarray(attributes) - self.median) / self.scale
        return np.array([np.sqrt(np.sum((v - self.means[c]) ** 2 / self.variances[c])) for v, c in zip(z, labels)])

    def loo_distances(self):
        result = []
        for i, c in enumerate(self.labels):
            keep = np.arange(len(self.z)) != i
            means, variances = self.distributions(self.z[keep], self.labels[keep])
            result.append(np.sqrt(np.sum((self.z[i] - means[c]) ** 2 / variances[c])))
        return np.asarray(result)
