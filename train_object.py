"""Train and compare the ways of turning a measured gaze point into P(looking at object j), on OSIE.

Real: photos, object masks, human scanpaths. Simulated here: the measurement error, a shift that is
constant within a trial (calibration / slip) plus frame noise; and, for part of the training, the order in
which the objects are looked at (see `Data.diner`). The full chain with the simulated eye camera is in
`evaluate_chain.py`.
"""
import math
import time

import numpy as np
import torch
from torch import nn

from gonet.fusion import Fusion, object_mass
from gonet.sequences import CELL, GH, GW, PX_PER_DEG

DEG = CELL / PX_PER_DEG


class Data:
    def __init__(self, seq='cache/seq.npz', prior='cache/prior.npz', which='mit1003'):
        z = np.load(seq)
        t = lambda k, d: torch.from_numpy(z[k].astype(d))
        self.label, self.n = t('label', 'i8'), t('n_obj', 'i8')
        self.geom, self.edge, self.food = t('geom', 'f4'), torch.from_numpy(z['edge']), torch.from_numpy(z['food'])
        self.xy, self.y, self.order = t('xy', 'f4'), t('y', 'i8'), t('order', 'i8')
        self.logp = torch.from_numpy(np.load(prior)[which]) if which else torch.zeros(self.label.shape)

    def diner(self, i, V, gen, viewers, T=30, dwell=(2, 7), elsewhere=.5):
        """Looks like those of someone choosing a dish: V objects of photo i, visited again and again in random
        order, 0.2-0.6 s each, with some looks at no object: a share between 0 and `elsewhere`, drawn once per
        wearer. Where a look lands is real: a recorded landing point of one of `viewers` on that object.
        V < 0: looks land anywhere on the photo, as in a search.
        -> x [T,2], y [T], look number [T]; None if the photo has no object with enough looks."""
        r = lambda n: int(torch.randint(n, (1,), generator=gen))
        out, last, k, t = [torch.zeros(T, 2)] + [torch.zeros(T, dtype=torch.long) for _ in (0, 1)], None, 0, 0
        while V < 0 and t < T:
            a, b, n, k = r(GH), r(GW), dwell[0] + r(dwell[1] - dwell[0]), k + 1
            out[0][t:t + n] = torch.tensor([(b - (GW - 1) / 2) * DEG, (a - (GH - 1) / 2) * DEG])
            out[1][t:t + n], out[2][t:t + n] = self.label[i, a, b], k
            t += n
        if V < 0:
            return out
        ok = self.order[i, viewers] > 0
        x, y = self.xy[i, viewers][ok], self.y[i, viewers][ok]
        cand = [j for j in range(1, int(self.n[i]) + 1) if (y == j).sum() >= 4]
        if not cand:
            return None
        o = [cand[k] for k in torch.randperm(len(cand), generator=gen)[:V]]
        elsewhere = elsewhere * float(torch.rand(1, generator=gen))
        while t < T:
            pool = [q for q in o if q != last] or o
            j = last = pool[r(len(pool))]
            if torch.rand(1, generator=gen) < elsewhere and (y == 0).any():
                j = 0
            q, n, k = torch.nonzero(y == j)[:, 0], dwell[0] + r(dwell[1] - dwell[0]), k + 1
            out[0][t:t + n], out[1][t:t + n], out[2][t:t + n] = x[q[r(len(q))]], j, k
            t += n
        return out

    def batch(self, img, sub, sb, sj, gen, know=.3, visits=None, viewers=slice(0, 10)):
        """sb, sj [B]: shift and jitter, standard deviation per axis in degrees. The network is told these
        variances with an error of `know` (log-sd), as a real eye head would.
        visits [B]: 0 = the recorded scanpath, else `diner` looks (V > 0 objects, V < 0 anywhere)."""
        B, T = len(img), self.xy.shape[2]
        x, y, order = self.xy[img, sub].clone(), self.y[img, sub].clone(), self.order[img, sub].clone()
        for k in range(B) if visits is not None else ():
            if visits[k] != 0:
                z = self.diner(int(img[k]), int(visits[k]), gen, viewers, T)
                if z is not None:
                    x[k], y[k], order[k] = z
        shift = sb[:, None, None] * torch.randn(B, 1, 2, generator=gen)
        m = x + shift + sj[:, None, None] * torch.randn(B, T, 2, generator=gen)
        off = lambda: torch.exp(2 * know * torch.randn(B, 1, generator=gen)).expand(B, 2)
        N = int(self.n[img].max())
        ok = torch.arange(N + 1)[None] <= self.n[img][:, None]
        return dict(m=m, x=x, bias=sb[:, None] ** 2 * off(), jit=sj[:, None] ** 2 * off(), logp=self.logp[img],
                    label=self.label[img], geom=self.geom[img, :N + 1], img=img, valid=ok, N=N, y=y,
                    use=(y >= 0) & (order > 0), order=order)

    def edge_at(self, b):
        """Distance (degrees) from every measured point to every region. [B,T,1+N]"""
        c = (b['m'] / DEG + torch.tensor([(GW - 1) / 2, (GH - 1) / 2]))
        ix, iy = c[..., 0].round().clamp(0, GW - 1).long(), c[..., 1].round().clamp(0, GH - 1).long()
        out = (c - torch.stack([ix, iy], -1).float()).norm(dim=-1) * DEG           # measured point outside the photo
        e = self.edge[b['img'][:, None], :b['N'] + 1, iy, ix].float()
        return e + out[..., None] * (e == 0)


# ------------------------------------------------------------------ comparators, per frame
class Nearest(nn.Module):
    """Point inside a mask, else the nearest mask... with the background as one more region."""
    def forward(self, b, d):
        e = d.edge_at(b).masked_fill(~b['valid'][:, None], 1e3)
        p = torch.full_like(e, .02 / e.shape[-1]).scatter_add(-1, e.argmin(-1, keepdim=True), torch.full_like(e[..., :1], .98))
        return p.log()


class EdgeSoftmax(nn.Module):
    """exp(-distance to the mask edge / tau): the geometric part of Cao et al., arXiv 2611.25771."""
    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.tensor([0., 0.]))
    def forward(self, b, d):
        s = (b['bias'] + b['jit']).mean(-1).sqrt()[:, None, None]
        tau = self.a[0].exp() + self.a[1].exp() * s
        return (-d.edge_at(b) / tau).masked_fill(~b['valid'][:, None], -1e4).log_softmax(-1)


class Attention(nn.Module):
    """Gaze as query, objects as keys, softmax over objects + background: the scheme of TransGaze-Object
    (Sharma et al., arXiv 2609.10139), re-implemented here on a measured gaze point instead of a face."""
    def __init__(self, d=64, prior=False):
        super().__init__()
        self.prior = prior
        self.obj = nn.Sequential(nn.Linear(10, d), nn.SiLU(), nn.Linear(d, d))
        self.gaze = nn.Sequential(nn.Linear(4, d), nn.SiLU(), nn.Linear(d, d))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0., 'gelu', batch_first=True), 2,
                                         enable_nested_tensor=False)
        self.q, self.k = nn.Linear(d, d), nn.Linear(d, d)
    def forward(self, b, d):
        B, T = b['m'].shape[:2]
        s = (b['bias'] + b['jit']).mean(-1).sqrt()[:, None]
        g = b['geom'][:, None].expand(-1, T, -1, -1)
        e = d.edge_at(b)
        rel = (g[..., :2] - b['m'][:, :, None]) / 10.
        mass = object_mass(b['logp'].exp(), b['label'], b['N']).clamp_min(1e-6).log()[:, None].expand(-1, T, -1)
        none = torch.zeros_like(e)
        none[..., 0] = 1.
        f = torch.stack([g[..., 0] / 10, g[..., 1] / 10, rel[..., 0], rel[..., 1], g[..., 2] / 3, g[..., 3], g[..., 4],
                         e / s[..., None] / 3, none, (mass / 5 if self.prior else 0 * mass)], -1)
        ok = b['valid'][:, None].expand(-1, T, -1).flatten(0, 1)
        z = self.enc(self.obj(f).flatten(0, 1), src_key_padding_mask=~ok)
        q = self.gaze(torch.cat([b['m'] / 10., s.log()[:, None].expand(-1, T, 1), s[:, None].expand(-1, T, 1)], -1)).flatten(0, 1)
        a = (self.k(z) @ self.q(q)[..., None])[..., 0] / math.sqrt(z.shape[-1])
        return a.masked_fill(~ok, -1e4).log_softmax(-1).view(B, T, -1)


# ------------------------------------------------------------------ ours
class ObjectHead(nn.Module):
    """Tried and left out: a small network that corrects the probability of each object from its geometry.
    It starts at zero, i.e. at the plain Bayes answer, and did not improve on it."""

    def __init__(self, hidden=32, extra=0):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(7 + extra, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                               nn.Linear(hidden, 1))
        nn.init.zeros_(self.f[-1].weight)
        nn.init.zeros_(self.f[-1].bias)

    def forward(self, P, feats, valid):
        """P [n,1+N] masses, feats [n,1+N,6] geometry, valid [n,1+N] -> log-probabilities"""
        lp = torch.log(P + 1e-6)
        r = self.f(torch.cat([lp[..., None] / 5., feats], -1))[..., 0]
        return (lp + r).masked_fill(~valid, -1e4).log_softmax(-1)


class Ours(nn.Module):
    def __init__(self, scene=True, masks=True, memory=True, head=False, slid=0.):
        super().__init__()
        self.slid = slid
        self.fuse = Fusion(DEG, (GH, GW), use_scene=scene, use_masks=masks, use_memory=memory)
        self.head = ObjectHead(extra=1) if head else None

    def forward(self, b, d):
        T = b['m'].shape[1]
        mem = self.fuse.start(b['bias'], self.slid)
        P, _ = self.fuse.sequence(b['m'], self.fuse.scene(b['logp'], b['jit'], b['label'], b['N'], mem), mem)
        if self.head is None:
            out = torch.log(P + 1e-6).masked_fill(~b['valid'][:, None], -1e4).log_softmax(-1)
        else:
            s = (b['bias'] + b['jit']).mean(-1).sqrt()[:, None, None].expand(-1, T, b['N'] + 1)
            g = b['geom'][:, None].expand(-1, T, -1, -1)
            e = d.edge_at(b)
            none = torch.zeros_like(e)
            none[..., 0] = 1.
            f = torch.stack([((g[..., :2] - b['m'][:, :, None]).norm(dim=-1) / s).clamp(max=20) / 5, g[..., 2] / 3,
                             g[..., 3], g[..., 4], (e / s).clamp(max=20) / 5, none, s.log()], -1)
            out = self.head(P, f, b['valid'][:, None].expand(-1, T, -1))
        return out


def noise(B, gen, lo=.3, hi=5.):
    u = torch.rand(B, 2, generator=gen)
    return lo * (hi / lo) ** u[:, 0], .2 + .8 * u[:, 1]


def fit(net, d, imgs, steps=400, B=24, lr=3e-3, lr_scalar=3e-2, subs=range(10), seed=0, log=0, diners=.4, search=.2):
    gen = torch.Generator().manual_seed(seed)
    imgs, subs = torch.as_tensor(np.asarray(imgs)), torch.as_tensor(list(subs))
    small = [p for p in net.parameters() if p.numel() <= 2]
    big = [p for p in net.parameters() if p.numel() > 2]
    if not small + big:
        return net
    opt = torch.optim.AdamW([dict(params=small, lr=lr_scalar, weight_decay=0.), dict(params=big, lr=lr, weight_decay=1e-3)])
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1., (k + 1) / 20) * .5 * (1 + math.cos(math.pi * k / steps)))
    t, run = time.time(), None
    for k in range(steps):
        i = imgs[torch.randint(len(imgs), (B,), generator=gen)]
        s = subs[torch.randint(len(subs), (B,), generator=gen)]
        u = torch.rand(B, generator=gen)
        V = (u < diners) * torch.randint(1, 5, (B,), generator=gen) - ((u >= diners) & (u < diners + search)).long()
        b = d.batch(i, s, *noise(B, gen), gen, visits=V)
        u = b['use']
        lp = net(b, d)[u]
        loss = -lp.gather(1, b['y'][u][:, None]).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        sch.step()
        run = loss.item() if run is None else .97 * run + .03 * loss.item()
        if log and (k + 1) % log == 0:
            print(f'  step {k + 1} loss {run:.3f} {time.time() - t:.0f}s', flush=True)
    return net


@torch.no_grad()
def predict(net, d, imgs, subs, sb, sj=.5, seed=7, B=50, know=0., visits=0):
    """Per-frame results at one error level. Same noise and same looks for every method (same seed)."""
    net.eval()
    ii, ss = [a.flatten() for a in torch.meshgrid(torch.as_tensor(np.asarray(imgs)), torch.as_tensor(list(subs)), indexing='ij')]
    gen, out = torch.Generator().manual_seed(seed), []
    for k in range(0, len(ii), B):
        i, s = ii[k:k + B], ss[k:k + B]
        full = lambda v: torch.full((len(i),), v)
        b = d.batch(i, s, full(float(sb)), full(float(sj)), gen, know, full(visits) if visits else None, slice(10, 15))
        p, u = net(b, d).exp(), b['use']
        t = torch.arange(u.shape[1])[None].expand_as(u)
        conf, hat = p.max(-1)
        py = p.gather(-1, b['y'].clamp_min(0)[..., None])[..., 0]
        fd = d.food[i[:, None], b['y'].clamp_min(0)]
        out.append(torch.stack([v[u].double() for v in (i[:, None].expand_as(u), t, (hat == b['y']).double(), conf, py,
                                                        b['y'], hat, fd.double(), (b['m'] - b['x']).norm(dim=-1))], 1))
    return torch.cat(out).numpy()         # image, frame, correct, confidence, p(truth), truth, answer, is food, gaze error


def summary(r, bins=15, sel=None, boot=0, seed=0):
    r = r if sel is None else r[sel]
    def one(a):
        c, h = a[:, 3], a[:, 2]
        k = np.minimum((c * bins).astype(int), bins - 1)
        n = np.bincount(k, minlength=bins)
        ece = np.abs(np.bincount(k, c, bins) - np.bincount(k, h, bins)).sum() / len(a)
        return np.array([h.mean(), -np.log(np.maximum(a[:, 4], 1e-4)).mean(), ece])
    v = one(r)
    if not boot:
        return v
    rng, im = np.random.default_rng(seed), np.unique(r[:, 0])
    g = {i: r[r[:, 0] == i] for i in im}
    s = np.array([one(np.concatenate([g[i] for i in rng.choice(im, len(im))])) for _ in range(boot)])
    return v, np.percentile(s, [2.5, 97.5], 0)


if __name__ == '__main__':
    from gonet import osie, sequences
    data, sp = Data(), sequences.splits(osie.OSIE('cache/osie.npz'))
    torch.manual_seed(0)
    net = fit(Ours(), data, sp['train'], log=50)
    np.savez('weights/object.npz', **{k: v.numpy() for k, v in net.fuse.state_dict().items()})
    print('188 photos with food, none of them used in training, five new viewers')
    for name, n in (('point in mask', Nearest()), ('network', net)):
        for s in (1., 2., 4.):
            r = predict(n, data, sp['food'], range(10, 15), s)
            print(f'{name}: gaze error {np.median(r[:, 8]):.2f} degrees, right object {summary(r)[0]:.1%}')
