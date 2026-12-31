"""Fit the nine scalars of Fusion again on your own looks: how often the wearer looks at the dishes, how much the
scene prior is worth, how large the errors really are. EyeHead and the pretrained networks stay as they are.

    net.log = []                                 # keep what the network measured
    for ...: net.step(scene, eye, masks)         # the wearer looks at the dishes that you call out
    refit(net, [net.log], [target])              # target[k]: dish called out in frame k; 0 = none, -1 = do not count

Leave some recordings out and compare P(target) on them before and after.
"""
import numpy as np
import torch


def nll(net, log, target, grad=False, chunk=8, shuffle=0.):
    """Mean of -log P(target) per counted frame; with grad=True also adds its gradient, a few frames at a time."""
    fuse, mem, loss, total = net.fuse, None, 0., 0.
    count = max(1, sum(int(y) >= 0 for y in target))
    with torch.set_grad_enabled(grad):
        for t, (f, y) in enumerate(zip(log, target)):
            f = {k: v.float().clone() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in f.items()}
            if mem is None:
                mem = fuse.start(f['bias'], net.slid)
            sc = fuse.scene(f['logp'], f['jitter'], f['label'].long().clone(), f['n'], mem)
            P, mem = fuse(f['m'], sc, mem, f['moved'])
            if int(y) >= 0:
                loss = loss - P[0, int(y)].clamp_min(1e-4).log() / count
            if (t + 1) % chunk == 0 or t + 1 == len(log):
                if torch.is_tensor(loss):
                    total += float(loss.detach())
                    if grad:
                        loss.backward()
                mem, loss = {k: v.detach() if torch.is_tensor(v) else v for k, v in mem.items()}, 0.
    return total


def refit(net, logs, targets, steps=30, lr=.1, pull=.02, say=None):
    """Adam on all nine scalars. pull: how strongly they are held near the shipped values (few looks, few surprises)."""
    ps = list(net.fuse.requires_grad_(True).parameters())
    first = [p.detach().clone() for p in ps]
    opt = torch.optim.Adam(ps, lr)
    for k in range(steps):
        opt.zero_grad()
        v = np.mean([nll(net, a, b, True) for a, b in zip(logs, targets)])
        for p, p0 in zip(ps, first):
            p.grad = (torch.zeros_like(p) if p.grad is None else p.grad / len(logs)) + pull * (p.detach() - p0)
        torch.nn.utils.clip_grad_norm_(ps, 1.)
        opt.param_groups[0]['lr'] = lr * .5 * (1 + np.cos(np.pi * k / steps))
        opt.step()
        if say:
            say(k, v)
    net.fuse.requires_grad_(False)
    net.mem = None
    return net
