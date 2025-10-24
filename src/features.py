import numpy as np

def tiny_hog(img32x32: np.ndarray, cell: int = 8, nbins: int = 9) -> np.ndarray:
    gx = np.zeros_like(img32x32); gy = np.zeros_like(img32x32)
    gx[:,1:-1] = img32x32[:,2:] - img32x32[:,:-2]
    gy[1:-1,:] = img32x32[2:,:] - img32x32[:-2,:]
    mag = (gx**2 + gy**2) ** 0.5 + 1e-6
    ang = (np.arctan2(gy, gx) % np.pi)  # [0,pi)
    h,w = img32x32.shape
    cx, cy = w//cell, h//cell
    feat=[]
    for i in range(cy):
        for j in range(cx):
            m = mag[i*cell:(i+1)*cell, j*cell:(j+1)*cell]
            a = ang[i*cell:(i+1)*cell, j*cell:(j+1)*cell]
            hist = np.zeros(nbins, dtype=np.float32)
            bins = (a/np.pi*nbins).astype(int).clip(0,nbins-1)
            for b in range(nbins):
                hist[b] = m[bins==b].sum()
            feat.append(hist)
    f = np.concatenate(feat, axis=0)
    return f / (np.linalg.norm(f)+1e-6)
