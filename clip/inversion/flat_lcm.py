# -*-coding:utf8-*-
"""REMIX's Laplace covariance model over a whole flattened activation map (D = C H W coordinates, C-major as
x.flatten(1)), with an exact Gaussian likelihood that never forms a D x D matrix (--cov_type flat_lcm,
continual_runner/flat_prior.py).

In standardised units Sigma = diag(u) + diag(w) K(a) diag(w), K_ij = exp(-|a_i - a_j|), u = softplus(u_raw) + 1e-5,
as efficient_inversion/resnet34/lcm.py; the prior uses its correlation (unit diagonal). Along the sorted coordinates
the latent is a unit Ornstein-Uhlenbeck process, so the Kalman filter gives the likelihood exactly:
  - the filter's variances follow a Mobius recursion, computed as prefix products of 2 x 2 matrices (log D depth);
  - its mean is a first-order linear recursion in the data, computed exactly with one batched matmul inside chunks
    of `chunk` coordinates and one across chunks (filter_mats / apply_filter), O(B D chunk + B (D / chunk)^2).
Sampling uses the same recursion. Everything is differentiable (fitting) and the matrices can be precomputed for
fixed parameters (the inversion hook)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

LOG2PI = math.log(2.0 * math.pi)
CUT = -1e4   # log of the product across a padded position: no influence


class _Permute(torch.autograd.Function):
    """x[..., perm] with the gradient gathered by the inverse permutation (no scatter, deterministic)."""

    @staticmethod
    def forward(ctx, x, perm, inv):
        ctx.save_for_backward(inv)
        return x[..., perm]

    @staticmethod
    def backward(ctx, grad):
        inv, = ctx.saved_tensors
        return grad[..., inv], None, None


def permute(x, perm, inv):
    return _Permute.apply(x, perm, inv)


def default_chunk(dim):
    """Chunk size near (2 D)^(1/3), which balances the two matmuls; a power of two in [8, 64]."""
    return int(min(64, max(8, 2 ** round(math.log2((2 * dim) ** (1.0 / 3.0))))))


def _prefix_mobius(m):
    """Inclusive prefix products m_k @ ... @ m_0 of positive 2 x 2 matrices (n, 2, 2), each rescaled to max entry 1
    (the Mobius map is invariant to scale)."""
    out, step = m, 1
    while step < m.shape[0]:
        prod = out[step:] @ out[:-step]
        prod = prod / prod.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-300)
        out = torch.cat([out[:step], prod], 0)
        step *= 2
    return out


def kalman_terms(u, w, a):
    """Sorted order (perm, its inverse) and the Kalman filter of N(0, diag(u) + diag(w) K(a) diag(w)) along it:
    sorted loadings w_s, innovation variances s (D,), and the mean recursion m_{k+1} = exp(log_a_k) m_k + b_k r_k
    (D - 1 each). Inputs (D,), any float dtype; outputs in that dtype."""
    perm = torch.argsort(a.detach())
    inv = torch.argsort(perm)
    a_s, u_s, w_s = (permute(t, perm, inv) for t in (a, u, w))
    dt = a_s[1:] - a_s[:-1]
    if len(dt):
        phi2, q = torch.exp(-2.0 * dt), -torch.expm1(-2.0 * dt)
        u0, w2 = u_s[:-1], w_s[:-1] ** 2
        mob = torch.stack([torch.stack([phi2 * u0 + q * w2, q * u0], -1), torch.stack([w2, u0], -1)], -2)
        pq = _prefix_mobius(mob)
        p = torch.cat([torch.ones_like(u_s[:1]), (pq[:, 0, 0] + pq[:, 0, 1]) / (pq[:, 1, 0] + pq[:, 1, 1])])
    else:
        p = torch.ones_like(u_s)
    s = w_s ** 2 * p + u_s
    log_a = -dt + torch.log(u_s[:-1] / s[:-1])
    b = torch.exp(-dt) * (w_s * p / s)[:-1]
    return perm, inv, w_s, s, log_a, b


def filter_mats(log_a, b, chunk, dtype=None):
    """Matrices of the recursion y_0 = 0, y_{k+1} = exp(log_a_k) y_k + b_k x_k over D = len(log_a) + 1 coordinates
    (log_a <= 0), for apply_filter: inside chunks T (n, s, s), across chunks G (n, n), the carry-in factors (n, s),
    and the last step of every chunk. Computed in float64; cast to dtype."""
    dim, s = len(log_a) + 1, chunk
    n = -(-dim // s)
    la = F.pad(log_a.double(), (0, n * s - dim + 1), value=CUT).view(n, s)
    bb = F.pad(b.double(), (0, n * s - dim + 1)).view(n, s)
    lex = torch.cumsum(la, -1) - la                                  # exclusive prefix inside each chunk
    low = torch.ones(s, s, dtype=torch.bool, device=la.device).tril(-1)
    diff = lex[:, :, None] - (lex + la)[:, None, :]
    t = torch.exp(torch.where(low, diff, torch.full_like(diff, CUT))) * bb[:, None, :]
    tot = lex[:, -1] + la[:, -1]
    lam = torch.cumsum(tot, 0) - tot
    lowc = torch.ones(n, n, dtype=torch.bool, device=la.device).tril(-1)
    dc = lam[:, None] - lam[None, :] - tot[None, :]
    g = torch.exp(torch.where(lowc, dc, torch.full_like(dc, CUT)))
    dtype = dtype or log_a.dtype
    return dim, s, n, t.to(dtype), g.to(dtype), torch.exp(lex).to(dtype), torch.exp(la[:, -1]).to(dtype), bb[:, -1].to(dtype)


def apply_filter(x, mats):
    """y for the rows of x (B, D) under filter_mats."""
    dim, s, n, t, g, carry_in, a_last, b_last = mats
    batch = x.shape[0]
    xp = (F.pad(x, (0, n * s - dim)) if n * s > dim else x).reshape(batch, n, s)
    loc = torch.einsum('nij,bnj->bni', t, xp)
    d = a_last * loc[:, :, -1] + b_last * xp[:, :, -1]
    y = loc + (d @ g.t())[:, :, None] * carry_in
    return y.reshape(batch, n * s)[:, :dim]


def lcm_quad(r, u, w, a, chunk=None):
    """Squared Mahalanobis distances (B,) of the rows of r (B, D) under N(0, diag(u) + diag(w) K(a) diag(w)) and its
    log-determinant (the Kalman filter; the parameters' dtype is used for the filter's coefficients)."""
    perm, inv, w_s, s, log_a, b = kalman_terms(u, w, a)
    r_s = permute(r, perm, inv)
    m = apply_filter(r_s, filter_mats(log_a, b, chunk or default_chunk(r.shape[1]), r.dtype))
    e = r_s - w_s.to(r.dtype) * m
    return (e ** 2 / s.to(r.dtype)).sum(-1), torch.log(s).sum()


class FlatLCM(nn.Module):
    """The model of one activation map of shape (C, H, W)."""

    def __init__(self, shape):
        super().__init__()
        self.shape = tuple(int(x) for x in shape)
        self.dim = int(math.prod(self.shape))
        self.u_raw = nn.Parameter(torch.full((self.dim,), math.log(math.expm1(0.5))))
        self.w = nn.Parameter(torch.full((self.dim,), math.sqrt(0.5)))
        self.a = nn.Parameter(torch.arange(self.dim, dtype=torch.float32) - (self.dim - 1) / 2.0)
        self.started = False

    def noise(self):
        return F.softplus(self.u_raw) + 1e-5

    def unit(self):
        """Noise and loadings of the correlation (unit diagonal): u / v, w / sqrt(v), v = u + w^2."""
        u = self.noise()
        v = u + self.w ** 2
        return u / v, self.w / v.sqrt()

    def nll(self, z, unit=False):
        """Mean negative log-likelihood per dimension (without log 2 pi / 2) of standardised rows z (B, D)."""
        u, w = self.unit() if unit else (self.noise(), self.w)
        quad, logdet = lcm_quad(z, u.double(), w.double(), self.a.double())
        return 0.5 * (logdet + quad.mean()) / self.dim

    @torch.no_grad()
    def start(self, z):
        """Raster order with gaps -log|corr| of neighbouring coordinates, w^2 = u = 1/2 (tools/heldout_likelihood.py's
        scan LCM), and the signs of w following the signs of the neighbours' correlations, from standardised rows
        z (n, D)."""
        corr = (z[:, 1:] * z[:, :-1]).mean(0)
        a = torch.cat([corr.new_zeros(1), torch.cumsum(-torch.log(corr.abs().clamp(1e-3, 0.999)), 0)])
        sign = torch.cat([corr.new_ones(1), torch.cumprod(torch.where(corr < 0, -torch.ones_like(corr),
                                                                       torch.ones_like(corr)), 0)])
        self.a.copy_(a - a.mean())
        self.w.copy_(math.sqrt(0.5) * sign)
        self.u_raw.fill_(math.log(math.expm1(0.5)))
        self.started = True

    @torch.no_grad()
    def sample(self, n, generator=None, chunk=None):
        """n draws (n, D) of N(0, R), R the correlation: noise plus loadings times an Ornstein-Uhlenbeck path."""
        u, w = (t.double() for t in self.unit())
        perm = torch.argsort(self.a.detach())
        a_s = self.a.double()[perm]
        dt = a_s[1:] - a_s[:-1]
        c = torch.cat([torch.ones_like(a_s[:1]), torch.sqrt(-torch.expm1(-2.0 * dt))])
        kw = dict(generator=generator, device=u.device, dtype=torch.float64)
        eta = torch.randn(n, self.dim, **kw)
        mats = filter_mats(-dt, torch.exp(-dt) * c[:-1], chunk or default_chunk(self.dim))
        path = torch.empty_like(eta)
        path[:, perm] = apply_filter(eta, mats) + c * eta
        return (u.sqrt() * torch.randn(n, self.dim, **kw) + w * path).float()

    def fit(self, new, old=None, ratio_old=0.0, steps=500, batch=128, lr=0.02, seed=0):
        """Maximum likelihood of the correlation (unit diagonal) on standardised rows `new` (n, D), or, with
        ratio_old > 0, on the mixture with weight ratio_old on `old` (samples of the previous correlation): REMIX's
        merge of correlations, with the KL divergence in place of the Frobenius distance. Adam from the current
        parameters; rows are moved to the parameters' device per minibatch. Returns the loss at the start and at
        the end (mean of the last 10% of the steps)."""
        device = self.a.device
        gen = torch.Generator().manual_seed(seed)
        opt = torch.optim.Adam([self.u_raw, self.w, self.a], lr=lr)
        sources = [(1.0 - ratio_old, new)] + ([(ratio_old, old)] if old is not None and ratio_old > 0 else [])
        curve = []
        for _ in range(steps):
            loss = 0.0
            for weight, rows in sources:
                idx = torch.randint(0, rows.shape[0], (batch,), generator=gen)
                loss = loss + weight * self.nll(rows[idx].to(device=device, dtype=torch.float64), unit=True)
            opt.zero_grad()
            loss.backward()
            opt.step()
            curve.append(loss.detach())
        if not curve:
            return {'loss_start': None, 'loss_end': None}
        curve = torch.stack(curve).tolist()
        tail = curve[-max(1, steps // 10):]
        return {'loss_start': curve[0], 'loss_end': sum(tail) / len(tail)}


class FlatLaplaceHook(object):
    """REMIX's NLL term at a BatchNorm input with a FlatLCM: each synthetic image's whole input map is one draw of
    N(mu, Sigma), mu the BatchNorm running mean (per channel), Sigma = diag(sigma) R diag(sigma) + 1e-5 I with
    sigma^2 = running_var + 1e-5, as REMIX's per-channel hook (DeepInversionLaplaceHook), R the merged correlation.
    Divided by D as REMIX's is divided by C; with R = I the two terms are equal. The filter's matrices are computed
    once; the term is recomputed in the backward pass instead of storing its activations."""

    def __init__(self, module, model, chunk=None):
        self.module, self.value = module, None
        self.handle = module.register_forward_hook(self.hook_fn)
        with torch.no_grad():
            hw = model.dim // model.shape[0]
            var = (module.running_var.double() + 1e-5).repeat_interleave(hw)
            u, w = (t.double() for t in model.unit())
            perm, inv, w_s, s, log_a, b = kalman_terms(u + 1e-5 / var, w, model.a.double())
            self.mu = module.running_mean.float().repeat_interleave(hw)
            self.sigma = var.sqrt().float()
            self.perm, self.inv, self.w_s, self.inv_s = perm, inv, w_s.float(), (1.0 / s).float()
            self.mats = filter_mats(log_a, b, chunk or default_chunk(model.dim), torch.float32)
            self.logdet = float(torch.log(s).sum() + torch.log(var).sum())
            self.dim = model.dim

    def _quad(self, x):
        r = permute((x.flatten(1) - self.mu) / self.sigma, self.perm, self.inv)
        e = r - self.w_s * apply_filter(r, self.mats)
        return (e ** 2 * self.inv_s).sum(1).mean()

    @property
    def nll(self):
        if self.value is None:
            return None
        x = self.value
        quad = (torch.utils.checkpoint.checkpoint(self._quad, x, use_reentrant=False) if x.requires_grad
                else self._quad(x))
        return 0.5 * (self.dim * LOG2PI + self.logdet + quad) / self.dim

    def hook_fn(self, module, input, output):
        self.value = input[0]

    def close(self):
        self.value = None
        self.handle.remove()
