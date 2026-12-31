"""Meta-train the eye head on simulated wearers. CPU, a few minutes."""
import argparse
import json
import time

import numpy as np
import torch

from gonet import eyesim as S
from gonet.eyehead import EyeHead, polynomial


def batch(n, K, Q, slip=0., gen=None, mask=False):
    """One random wearer per row: K calibration looks, then (if slip > 0, millimetres and degrees) the glasses
    slide, then Q looks to read."""
    s = S.Session(n, slip, gen)
    if K == 5:
        yc = S.tags(*(8 + 8 * torch.rand(2, generator=gen))).expand(n, 5, 2)
        yc = yc + 1.0 * torch.randn(n, 1, 2, generator=gen)
    else:
        yc = (torch.rand(n, K, 2, generator=gen) * 2 - 1) * torch.tensor([14., 11.])
    yq = (torch.rand(n, Q, 2, generator=gen) * 2 - 1) * torch.tensor([18., 14.])
    depth = s.Zc[:, None] * (1 + .1 * torch.randn(n, 1, generator=gen)).clamp(.7, 1.3).expand(n, Q)
    ec, eq = s.ellipse(yc, False), s.ellipse(yq, slip > 0, depth)
    ok = torch.isfinite(ec).flatten(1).all(1) & torch.isfinite(eq).flatten(1).all(1)      # pupil seen edge-on
    ec, yc, eq, yq = ec[ok], yc[ok], eq[ok], yq[ok]
    return (S.render(ec), yc, S.render(eq), yq) if mask else (ec, yc, eq, yq)


def train(steps=8000, n=160, Q=16, lr=2e-3, seed=0, log=None, mask=False, **kw):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    net = EyeHead(mask_input=mask, **kw)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, steps, pct_start=.1)
    t, run = time.time(), 0.
    for k in range(steps):
        ec, yc, eq, yq = batch(n, 5 if k % 3 else 9, Q, 0., gen, mask)
        loss = net.nll(net(eq, net.calibrate(ec, yc)), yq).clamp(max=20.).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        sch.step()
        run = loss.item() if k == 0 else .99 * run + .01 * loss.item()
        if log and (k + 1) % log == 0:
            print(f'step {k + 1} loss {run:.3f} {time.time() - t:.0f}s', flush=True)
    return net.eval()


@torch.no_grad()
def evaluate(net, slip=0., K=5, n=2000, Q=16, seed=99):
    """Median and 90th percentile gaze error in degrees on new simulated wearers."""
    ec, yc, eq, yq = batch(n, K, Q, slip, torch.Generator().manual_seed(seed))
    q = lambda p: [round(float(torch.quantile((p - yq).norm(dim=-1), v)), 2) for v in (.5, .9)]
    r = {'affine': q(polynomial(ec, yc, eq, 1)), 'quadratic': q(polynomial(ec, yc, eq, 2, 1e-2))}
    if net is not None:
        a, b = (S.render(ec), S.render(eq)) if net.mask is not None else (ec, eq)
        out = net(b, net.calibrate(a, yc))
        v = out['model'] + out['bias'][:, None] + out['jitter'][:, None]
        r['ours'] = q(out['mean'])
        r['inside 68% region'] = round(float((((out['mean'] - yq) ** 2 / v).sum(-1) < 2.28).float().mean()), 3)
    return r


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--steps', type=int, default=8000)
    a.add_argument('--out', default='weights/eyehead.npz')
    a = a.parse_args()
    net = train(a.steps, log=500)
    np.savez(a.out, **{k: v.numpy() for k, v in net.state_dict().items()})
    print(json.dumps({f'K = {K}': evaluate(net, 0., K) for K in (5, 9)}, indent=1))
