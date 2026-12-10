"""Algorithmes de Data Mining du cours, implémentés / encapsulés pour le projet."""
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score


def haversine_km(lat1, lon1, lat2, lon2):
    """Distance à vol d'oiseau en km (formule de haversine)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


class FuzzyCMeans:
    """Fuzzy C-Means (Bezdek). Chaque point a un degré d'appartenance à chaque cluster."""

    def __init__(self, c=3, m=2.0, max_iter=300, tol=1e-6, seed=42):
        self.c, self.m, self.max_iter, self.tol, self.seed = c, m, max_iter, tol, seed

    def fit(self, X):
        X = np.asarray(X, float)
        n = len(X)
        rng = np.random.default_rng(self.seed)
        U = rng.random((self.c, n))
        U /= U.sum(axis=0)
        for it in range(self.max_iter):
            Um = U ** self.m
            centers = Um @ X / Um.sum(axis=1, keepdims=True)
            U_new = self._memberships(centers, X)
            done = np.abs(U_new - U).max() < self.tol
            U = U_new
            if done:
                break
        self.centers_, self.U_, self.n_iter_ = centers, U, it + 1
        self.fpc_ = float((U ** 2).sum() / n)  # Fuzzy Partition Coefficient (1/c .. 1)
        return self

    def _memberships(self, centers, X):
        D = cdist(centers, X) + 1e-12
        inv = D ** (-2.0 / (self.m - 1))
        return inv / inv.sum(axis=0)

    def membership(self, X):
        """Degrés d'appartenance (c x n) pour de nouveaux points."""
        return self._memberships(self.centers_, np.atleast_2d(np.asarray(X, float)))

    def labels(self):
        return self.U_.argmax(axis=0)


def kmedoids(X, k=3, max_iter=100, seed=42):
    """K-Medoids (PAM simplifié, itérations de Voronoi). Retourne (indices_medoides, labels)."""
    X = np.asarray(X, float)
    D = cdist(X, X)
    rng = np.random.default_rng(seed)
    med = [int(rng.integers(len(X)))]
    while len(med) < k:  # initialisation type k-medoids++
        d = D[:, med].min(axis=1)
        med.append(int(rng.choice(len(X), p=d / d.sum())) if d.sum() > 0 else int(rng.integers(len(X))))
    med = np.array(med)
    for _ in range(max_iter):
        labels = D[:, med].argmin(axis=1)
        new = med.copy()
        for j in range(k):
            idx = np.where(labels == j)[0]
            if len(idx):
                new[j] = idx[D[np.ix_(idx, idx)].sum(axis=1).argmin()]
        if np.array_equal(new, med):
            break
        med = new
    return med, D[:, med].argmin(axis=1)


def kmeans_scan(X, ks=range(2, 9), seed=42):
    """Inertie (coude) et silhouette de K-Means pour plusieurs k."""
    out = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        out.append({"k": k, "inertie": km.inertia_, "silhouette": silhouette_score(X, km.labels_)})
    return out


def dbscan_geo(lat, lon, eps_km=5.0, min_samples=2):
    """DBSCAN sur coordonnées GPS (métrique haversine). Label -1 = bruit / lieu isolé."""
    coords = np.radians(np.column_stack([lat, lon]))
    return DBSCAN(eps=eps_km / 6371.0, min_samples=min_samples, metric="haversine").fit(coords).labels_
