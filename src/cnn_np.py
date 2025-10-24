# Pure NumPy CNN (no DL libs)
import numpy as np

def kaiming_uniform(shape, rng):
    fan_in = np.prod(shape[1:])
    bound = np.sqrt(6.0 / fan_in)
    return rng.uniform(-bound, bound, size=shape).astype(np.float32)

def im2col(x, kH, kW, stride=1, pad=0):
    # x: (N,C,H,W) -> cols: (N, out_h*out_w, C*kH*kW)
    N,C,H,W = x.shape
    H_p, W_p = H+2*pad, W+2*pad
    xp = np.pad(x, ((0,0),(0,0),(pad,pad),(pad,pad)), mode='constant')
    out_h = (H_p - kH)//stride + 1
    out_w = (W_p - kW)//stride + 1
    cols = np.zeros((N, out_h*out_w, C*kH*kW), dtype=x.dtype)
    idx = 0
    for i in range(0, H_p - kH + 1, stride):
        for j in range(0, W_p - kW + 1, stride):
            patch = xp[:, :, i:i+kH, j:j+kW]  # (N,C,kH,kW)
            cols[:, idx, :] = patch.reshape(N, -1)
            idx += 1
    return cols, out_h, out_w

def col2im(cols, x_shape, kH, kW, stride=1, pad=0):
    N,C,H,W = x_shape
    H_p, W_p = H+2*pad, W+2*pad
    xp = np.zeros((N,C,H_p,W_p), dtype=cols.dtype)
    idx = 0
    out_h = (H_p - kH)//stride + 1
    out_w = (W_p - kW)//stride + 1
    for i in range(0, H_p - kH + 1, stride):
        for j in range(0, W_p - kW + 1, stride):
            patch = cols[:, idx, :].reshape(N, C, kH, kW)
            xp[:, :, i:i+kH, j:j+kW] += patch
            idx += 1
    if pad>0:
        return xp[:, :, pad:-pad, pad:-pad]
    return xp

class Conv2D:
    def __init__(self, in_ch, out_ch, k=3, stride=1, pad=1, rng=None):
        self.in_ch, self.out_ch, self.k, self.stride, self.pad = in_ch, out_ch, k, stride, pad
        rng = rng or np.random.default_rng(42)
        self.W = kaiming_uniform((out_ch, in_ch, k, k), rng)
        self.b = np.zeros((out_ch,), dtype=np.float32)
        # cache for backward
        self._x_shape = None
        self._cols = None

    def forward(self, x):
        # x: (N,C,H,W)
        self._x_shape = x.shape
        cols, oh, ow = im2col(x, self.k, self.k, self.stride, self.pad)  # (N, oh*ow, C*k*k)
        Wm = self.W.reshape(self.out_ch, -1).T                               # (C*k*k, out_ch)
        out = cols @ Wm + self.b                                             # (N, oh*ow, out_ch)
        self._cols = cols
        return out.transpose(0,2,1).reshape(x.shape[0], self.out_ch, oh, ow) # (N,out_ch,oh,ow)

    def backward(self, dout):
        # dout: (N,out_ch,oh,ow)
        N, OC, oh, ow = dout.shape
        cols = self._cols                                                     # (N, oh*ow, C*k*k)
        dout2 = dout.reshape(N, OC, oh*ow).transpose(0,2,1)                   # (N, oh*ow, OC)
        Wm = self.W.reshape(OC, -1).T                                         # (C*k*k, OC)

        dWm = np.zeros_like(Wm)
        db = dout2.sum(axis=(0,1))                                            # (OC,)
        # batch GEMM accumulate
        for n in range(N):
            dWm += cols[n].T @ dout2[n]                                       # (C*k*k, OC)
        dW = dWm.T.reshape(self.W.shape)                                      # (OC,IC,k,k)

        dcols = np.zeros_like(cols)
        for n in range(N):
            dcols[n] = dout2[n] @ Wm.T

        dx = col2im(dcols, self._x_shape, self.k, self.k, self.stride, self.pad)

        self.dW, self.db = dW, db
        return dx

    def step(self, lr, wd=0.0):
        self.W -= lr*(self.dW + wd*self.W)
        self.b -= lr*self.db

class ReLU:
    def forward(self, x):
        self.mask = x>0
        return x*self.mask
    def backward(self, dout):
        return dout*self.mask

class MaxPool2x2:
    def forward(self, x):
        # x: (N,C,H,W)
        N, C, H, W = x.shape
        # 홀수 크기라도 안전하게 처리: 끝 한 줄/칸 잘라서 짝수로
        H2 = H - (H % 2)
        W2 = W - (W % 2)
        x = x[:, :, :H2, :W2]
        self.input_shape = x.shape  # (N,C,H2,W2)

        # (N,C,H/2,2,W/2,2)로 접어서 (2,2) 축에서 최대값
        x_reshaped = x.reshape(N, C, H2//2, 2, W2//2, 2)
        out = x_reshaped.max(axis=(3, 5))  # (N,C,H/2,W/2)

        # 축 맞춰서 마스크 생성 (N,C,H/2,2,W/2,2)
        out_exp = out[:, :, :, None, :, None]
        self.mask = (x_reshaped == out_exp)
        return out

    def backward(self, dout):
        # dout: (N,C,H/2,W/2)
        N, C, Ho, Wo = dout.shape
        dx_reshaped = np.zeros((N, C, Ho, 2, Wo, 2), dtype=dout.dtype)

        # grad을 (N,C,H/2,1,W/2,1)로 늘린 뒤,
        # boolean 인덱싱이 아니라 브로드캐스팅 곱으로 전달
        grad = dout[:, :, :, None, :, None]              # (N,C,Ho,1,Wo,1)
        dx_reshaped += self.mask.astype(dout.dtype) * grad  # (N,C,Ho,2,Wo,2)

        return dx_reshaped.reshape(self.input_shape)


class Linear:
    def __init__(self, in_dim, out_dim, rng=None):
        rng = rng or np.random.default_rng(42)
        self.W = rng.standard_normal((in_dim, out_dim)).astype(np.float32) * (1.0/np.sqrt(in_dim))
        self.b = np.zeros((out_dim,), dtype=np.float32)
    def forward(self, x):
        self.x = x
        return x @ self.W + self.b
    def backward(self, dout):
        self.dW = self.x.T @ dout
        self.db = dout.sum(0)
        return dout @ self.W.T
    def step(self, lr, wd=0.0):
        self.W -= lr*(self.dW + wd*self.W)
        self.b -= lr*self.db

def softmax_cross_entropy(logits, y):
    # logits: (N,C), y: (N,) int
    z = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(z)
    p = exp / exp.sum(axis=1, keepdims=True)
    N = logits.shape[0]
    loss = -np.log(p[np.arange(N), y] + 1e-12).mean()
    grad = p
    grad[np.arange(N), y] -= 1
    grad /= N
    return loss, grad

class SimpleCNN:
    def __init__(self, in_ch, num_classes, rng=None):
        rng = rng or np.random.default_rng(42)
        self.c1 = Conv2D(in_ch, 8, k=3, stride=1, pad=1, rng=rng)
        self.r1 = ReLU()
        self.p1 = MaxPool2x2()
        self.c2 = Conv2D(8, 16, k=3, stride=1, pad=1, rng=rng)
        self.r2 = ReLU()
        self.p2 = MaxPool2x2()
        self.fc = Linear(16*8*8, num_classes, rng=rng)

    def forward(self, x): # x: (N,1,32,32)
        h = self.c1.forward(x)
        h = self.r1.forward(h)
        h = self.p1.forward(h)
        h = self.c2.forward(h)
        h = self.r2.forward(h)
        h = self.p2.forward(h)
        self.h_flat = h.reshape(h.shape[0], -1)
        logits = self.fc.forward(self.h_flat)
        return logits

    def backward(self, dlogits):
        dh = self.fc.backward(dlogits).reshape(-1,16,8,8)
        dh = self.p2.backward(dh)
        dh = self.r2.backward(dh)
        dh = self.c2.backward(dh)
        dh = self.p1.backward(dh)
        dh = self.r1.backward(dh)
        dh = self.c1.backward(dh)
        return dh

    def step(self, lr, wd=0.0):
        self.c1.step(lr, wd); self.c2.step(lr, wd); self.fc.step(lr, wd)
