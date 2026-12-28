"""Checked fallback for the existing ROAD boundary-value problem."""
import numpy as np

from design import TOL_RESIDUAL, require


def system(known, images):
    """Assemble the unknown-pixel system. Scale the original equations by 12."""
    keep = np.asarray(known, dtype=bool)
    h, w = keep.shape
    require(keep.any() and not keep.all(), "A partial deletion mask is required")
    pixels = np.asarray(images, dtype=np.float64)
    require(pixels.ndim == 3 and pixels.shape[1:] == (h,w) and np.isfinite(pixels).all(),
            "Invalid input planes")
    y, x = np.nonzero(~keep)
    n = len(x)
    index = np.full((h,w), -1, dtype=np.int32)
    index[y,x] = np.arange(n)
    diag = np.zeros(n)
    rhs = np.zeros((n,len(pixels)))
    rows, cols, weights = [], [], []
    for dy in (-1,0,1):
        for dx in (-1,0,1):
            if dy == dx == 0:
                continue
            weight = 2 if dy*dx == 0 else 1
            iy, ix = y+dy, x+dx
            valid = np.flatnonzero((iy>=0) & (iy<h) & (ix>=0) & (ix<w))
            diag[valid] += weight
            j = index[iy[valid],ix[valid]]
            fixed = valid[j<0]
            rhs[fixed] += weight*pixels[:,iy[fixed],ix[fixed]].T
            rows.append(valid[j>=0])
            cols.append(j[j>=0])
            weights.append(np.full(len(rows[-1]),-weight))
    all_rows = np.arange(n)
    return (np.concatenate([*rows,all_rows]), np.concatenate([*cols,all_rows]),
            np.concatenate([*weights,diag]), rhs)


def solve(known, images, *, dense=False):
    """Use one factorization for all frame/channel right-hand sides for a given fraction."""
    i,j,a,rhs = system(known,images)
    n = len(rhs)
    if dense:
        require(n<=256, "Dense mode is only for small reference tests")
        matrix = np.zeros((n,n))
        matrix[i,j] = a
        solution = np.linalg.solve(matrix,rhs)
    else:
        from scipy.sparse import csc_matrix
        from scipy.sparse.linalg import splu
        matrix = csc_matrix((a,(i,j)), shape=(n,n))
        factor = splu(matrix,permc_spec="COLAMD")
        solution = np.column_stack([factor.solve(column) for column in rhs.T])
    # Verify the equations in float64 before casting or adding the original noise.
    norm = np.linalg.norm(rhs,axis=0)
    err = np.linalg.norm(rhs-matrix@solution,axis=0)/np.maximum(norm,12e-12)
    peak = float(err.max())
    require(np.isfinite(solution).all() and 0 <= peak <= TOL_RESIDUAL,
            f"Direct ROAD residual {peak} exceeds tolerance")
    restored = np.array(images,dtype=np.float32,copy=True)
    restored[:,~np.asarray(known,bool)] = solution.T
    require(np.isfinite(restored).all(), "Nonfinite direct ROAD image")
    return restored,peak


def retry(torch, frames, kept, seed):
    """Keep the complete original RNG layout, including the unused draws at known pixels."""
    t,c,h,w = frames.shape
    planes = frames.detach().float().cpu().numpy().reshape(t*c,h,w)
    masks = kept.detach().cpu().numpy().reshape(-1,h,w)
    clean = np.empty((len(masks),t*c,h,w),np.float32)
    errors = []
    for i,mask in enumerate(masks):
        clean[i],peak = solve(mask,planes)
        errors.append(peak)
    value = torch.as_tensor(clean, device=frames.device)
    rng = torch.Generator(device=frames.device).manual_seed(seed)
    noise = torch.randn((len(masks)*t*c,1,h,w), device=frames.device,
                        dtype=torch.float32,generator=rng).reshape_as(value)
    mask = kept.reshape(-1,1,h,w)
    out = torch.where(mask,value,value+.01*noise)
    return out.reshape(-1,c,h,w), errors


def smoke_test(torch, audit):
    """Exercise the sparse solver, mask expansion and GPU noise replay before a long run."""
    frames = torch.linspace(0,1,2*3*8*8,device="cuda").view(2,3,8,8)
    kept = torch.arange(64,device="cuda")[None,:] >= torch.tensor([[7],[48]],device="cuda")
    masks = kept.view(2,1,1,8,8).expand(-1,2,-1,-1,-1).reshape(-1,1,8,8).float()
    gen = torch.Generator(device="cuda").manual_seed(1729)
    ref,err = audit.road_impute(frames.repeat(2,1,1,1),masks,noise=.01,gen=gen)
    other,errors = retry(torch,frames,kept,1729)
    delta = float((ref-other).abs().max())
    require(0 <= err <= TOL_RESIDUAL and delta <= 1e-5,
            f"ROAD self-test mismatch, residual={err}, max pixel difference={delta}")
    return dict(original_residual=float(err),direct_residual=max(errors),max_pixel_error=delta)
