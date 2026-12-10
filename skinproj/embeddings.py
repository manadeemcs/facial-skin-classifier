"""ImageNet-embedding proximity links: a proxy for same-subject / same-session / re-photographed images when no subject
identifiers exist. Only used to widen leakage groups (not to delete training images)."""
import numpy as np

from .utils import log


def embed(images, positions, size, batch=128, pretrained=True):
    import tensorflow as tf
    import keras
    base = keras.applications.MobileNetV2(include_top=False, weights="imagenet" if pretrained else None,
                                          input_shape=(size, size, 3), pooling="avg")
    out = []
    for a in range(0, len(positions), batch):
        x = np.asarray(images[np.asarray(positions[a:a + batch])]).astype("float32") / 127.5 - 1.0
        out.append(base.predict_on_batch(x))
    e = np.concatenate(out).astype("float32")
    return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-8)


def proximity_pairs(emb, thr_start, ids, group_of, max_group_fraction, k=10, step=0.01, thr_max=0.995):
    """k-NN pairs with cosine >= thr. thr is raised until the largest connected component is smaller than
    max_group_fraction of all images (guards against ImageNet features making all skin look alike).
    `ids`: master positions aligned with emb rows; `group_of`: dup_group per row (merged components include them)."""
    from .dedup import UnionFind
    n = len(emb)
    nbr_idx = np.zeros((n, k), dtype=np.int32)
    nbr_sim = np.zeros((n, k), dtype=np.float32)
    for a in range(0, n, 1024):
        s = emb[a:a + 1024] @ emb.T
        for r in range(s.shape[0]):
            s[r, a + r] = -1
        top = np.argpartition(-s, kth=min(k, n - 1) - 1, axis=1)[:, :k]
        nbr_idx[a:a + 1024] = top
        nbr_sim[a:a + 1024] = np.take_along_axis(s, top, axis=1)
    thr = thr_start
    while True:
        uf = UnionFind(n)
        # start from existing duplicate groups
        first = {}
        for i, g in enumerate(group_of):
            if g in first:
                uf.union(first[g], i)
            else:
                first[g] = i
        pairs = []
        for i in range(n):
            for j, sv in zip(nbr_idx[i], nbr_sim[i]):
                if sv >= thr:
                    uf.union(i, int(j))
                    pairs.append((int(ids[i]), int(ids[int(j)])))
        lab = uf.labels()
        largest = np.bincount(np.unique(lab, return_inverse=True)[1]).max() / n
        if largest <= max_group_fraction or thr >= thr_max:
            log(f"embedding proximity: threshold={thr:.3f}, pairs={len(pairs)}, largest component={largest:.3%}")
            return pairs, float(thr), float(largest)
        thr = min(thr + step, thr_max)
