"""The whole chain on OSIE: simulated eye camera -> EyeHead -> Fusion -> P(object).

Real: photos, object masks, scanpaths of people not used in training. Simulated: the wearer's eye, the eye
camera, the glasses sliding. Each trial draws a new wearer and a new camera, calibrates once on five tags, lets
the glasses slide, then reads four eye frames for every scene frame (10 Hz).
"""
import numpy as np
import torch

from gonet import eyesim as S
from gonet.eyehead import fuse, polynomial


@torch.no_grad()
def measure(eye, data, img, sub, slip, gen, frames=4, tag=(0., 9.), looks=5):
    """-> true gaze x [B,T,2]; {gaze: (measured [B,T,2], bias [B,2])} for the eye head, the affine map, and both
    after two or three seconds at a tag, `looks` fixations (`recentred`); jitter [B,2]; good [B]"""
    B, T = len(img), data.xy.shape[2]
    x, order = data.xy[img, sub], data.order[img, sub].clamp_min(0)
    s = S.Session(B, slip, gen)
    several = lambda v: v.repeat_interleave(frames, 1)
    yc, yt = S.tags().expand(B, 5, 2), torch.tensor(tag).expand(B, looks, 2)
    ec = s.ellipse(several(yc), False, look=several(torch.arange(5).expand(B, 5))).view(B, 5, frames, 5).median(2).values
    e = s.ellipse(several(x), slip > 0, look=several(order)).view(B, T, frames, 5)     # frames of one look share its error
    et = s.ellipse(several(yt), slip > 0, look=several(torch.arange(looks).expand(B, looks)))
    good = torch.stack([torch.isfinite(v).flatten(1).all(1) for v in (ec, e, et)]).all(0)
    ec, e, et = (torch.nan_to_num(v) for v in (ec, e, et))
    st = eye.calibrate(ec, yc)
    o = eye(e.flatten(1, 2), st)
    sp = lambda v: v.view(B, T, frames, -1).flatten(0, 1)
    f = fuse(dict(mean=sp(o['mean']), model=sp(o['model']), bias=o['bias'].repeat_interleave(T, 0),
                  jitter=o['jitter'].repeat_interleave(T, 0)))
    m, a = f['mean'].view(B, T, 2), polynomial(ec, yc, e.median(2).values, 1)
    bias, jit = f['bias'].view(B, T, 2).mean(1), f['jitter'].view(B, T, 2).median(1).values
    t = fuse(eye(et, st))                                                             # the look at the tag
    d, da = t['mean'] - yt[:, 0], polynomial(ec, yc, et, 1).median(1).values - yt[:, 0]
    return x, {'ours': (m, bias), 'ours recentred': (m - d[:, None], bias - t['shared'] + t['jitter'] / looks),
               'affine': (a, bias), 'affine recentred': (a - da[:, None], bias)}, jit, good


@torch.no_grad()
def run(eye, methods, data, imgs, subs, slip, seed=11, B=40):
    """methods: name -> (network of train_object.py, which gaze of `measure`).
    -> name -> per-frame array as in train_object.predict"""
    ii, ss = [a.flatten() for a in torch.meshgrid(torch.as_tensor(np.asarray(imgs)), torch.as_tensor(list(subs)), indexing='ij')]
    gen, out = torch.Generator().manual_seed(seed), {k: [] for k in methods}
    for k in range(0, len(ii), B):
        i, s = ii[k:k + B], ss[k:k + B]
        x, gaze, jit, good = measure(eye, data, i, s, slip, gen)
        N = int(data.n[i].max())
        y, order = data.y[i, s], data.order[i, s]
        base = dict(x=x, logp=data.logp[i], label=data.label[i], geom=data.geom[i, :N + 1], img=i, N=N, y=y, order=order,
                    valid=torch.arange(N + 1)[None] <= data.n[i][:, None], jit=jit)
        u = (y >= 0) & (order > 0) & good[:, None]
        for name, (net, src) in methods.items():
            b = dict(base, m=gaze[src][0], bias=gaze[src][1])
            p = net(b, data).exp()
            conf, hat = p.max(-1)
            py = p.gather(-1, y.clamp_min(0)[..., None])[..., 0]
            t = torch.arange(u.shape[1])[None].expand_as(u)
            fd = data.food[i[:, None], y.clamp_min(0)]
            out[name].append(torch.stack([v[u].double() for v in (i[:, None].expand_as(u), t, (hat == y).double(), conf, py, y,
                                                                 hat, fd.double(), (b['m'] - x).norm(dim=-1))], 1))
    return {k: torch.cat(v).numpy() for k, v in out.items()}


if __name__ == '__main__':
    from gonet import osie, sequences
    from gonet.eyehead import EyeHead
    from gonet.safeload import state_dict
    from train_object import Data, Nearest, Ours, summary
    data, sp = Data(), sequences.splits(osie.OSIE('cache/osie.npz'))
    eye, net = EyeHead().eval(), Ours(slid=.1).eval()
    eye.load_state_dict(state_dict('weights/eyehead.npz'))
    net.fuse.load_state_dict(state_dict('weights/object.npz'))
    for slip in (0., .25, .5, 1.):
        out = run(eye, {'affine map, point in mask': (Nearest(), 'affine'), 'network': (net, 'ours'),
                        'network, after a look at a tag': (net, 'ours recentred')}, data, sp['food'], range(10, 15), slip)
        for name, r in out.items():
            print(f'glasses slid {slip} mm, {name}: gaze error {np.median(r[:, 8]):.2f} degrees, right object {summary(r)[0]:.1%}')
