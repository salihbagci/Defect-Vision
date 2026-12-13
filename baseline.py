import numpy as np
from skimage.feature import hog


def descriptor(image):
    return hog(image, orientations=9, pixels_per_cell=(12, 12), cells_per_block=(2, 2))


def predict(x, state):
    kernel = np.exp(-state["gamma"] * ((state["sv"] - x) ** 2).sum(1))
    start = np.r_[0, state["counts"].cumsum()]
    votes = np.zeros(6)
    k = 0
    for i in range(6):
        for j in range(i + 1, 6):
            a = slice(start[i], start[i + 1])
            b = slice(start[j], start[j + 1])
            score = (
                kernel[a] @ state["dual"][j - 1, a]
                + kernel[b] @ state["dual"][i, b]
                + state["bias"][k]
            )
            votes[i if score > 0 else j] += 1
            k += 1
    return int(votes.argmax())


if __name__ == "__main__":
    from dataset import load
    from sklearn.svm import SVC

    X, y, s = load("data/neu.zip")
    H = np.stack(list(map(descriptor, X)))
    a, b, c = [s == i for i in ("train", "val", "test")]
    m = max(
        [SVC(C=k).fit(H[a], y[a]) for k in (1, 10)], key=lambda z: z.score(H[b], y[b])
    )
    state = dict(
        sv=m.support_vectors_.astype("float32"),
        gamma=m._gamma,
        dual=m.dual_coef_,
        bias=m.intercept_,
        counts=m.n_support_,
    )
    preds = list(map(lambda x: predict(x, state), H[c]))
    assert np.array_equal(preds, m.predict(H[c]))
    print(sum(preds == y[c]))
    np.savez_compressed("svm.npz", **state)
