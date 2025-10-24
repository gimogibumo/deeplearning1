import numpy as np

class SoftmaxClassifier:
    def __init__(self, in_dim: int, n_classes: int, lr: float = 0.1, wd: float = 1e-4, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W = 0.01 * rng.standard_normal((in_dim, n_classes))
        self.b = np.zeros(n_classes, dtype=np.float32)
        self.lr, self.wd = lr, wd

    def _softmax(self, z):
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def step(self, X, y):
        scores = X @ self.W + self.b
        P = self._softmax(scores)
        N = X.shape[0]
        loss = -np.log(P[np.arange(N), y] + 1e-12).mean() + 0.5*self.wd*(self.W**2).sum()
        G = P
        G[np.arange(N), y] -= 1
        G /= N
        dW = X.T @ G + self.wd * self.W
        db = G.sum(0)
        self.W -= self.lr * dW
        self.b -= self.lr * db
        return float(loss)

    def predict(self, X):
        return (X @ self.W + self.b).argmax(1)

    def save(self, path):
        np.savez(path, W=self.W, b=self.b)

    @classmethod
    def load(cls, path):
        npz = np.load(path)
        obj = cls(in_dim=npz['W'].shape[0], n_classes=npz['W'].shape[1])
        obj.W = npz['W']; obj.b = npz['b']
        return obj
