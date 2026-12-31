"""Baseline: take a published network as it is and add a probability read-out.

EVE's GazeRefineNet (Park et al., ECCV 2020) reads the scene image and a heatmap of the first gaze guess and
returns a refined heatmap; a ConvGRU carries information from frame to frame. We keep its released weights and
turn its heatmap into P(looking at object j) by summing it over the object masks. `beta` sharpens the heatmap.

    zero-shot   released weights, only beta is fitted
    fine-tuned  every weight continues training on the same photos, noise and loss as our own model
"""
import numpy as np
import torch
from torch import nn

from gonet.fusion import object_mass
from gonet.refine import GRID_H, GRID_W, RefineNet, gaussian_heatmap
from gonet.sequences import GH, GW, PX_PER_DEG

W4 = 96                                        # a 4:3 photo inside EVE's 16:9 input: 96 x 72, black borders
PX = PX_PER_DEG * W4 / 800                     # EVE grid cells per degree (2.9; about 2.6 in EVE itself)


def images(ds):
    """All OSIE photos at EVE's input size, uint8 [700,3,72,128]."""
    import cv2
    out = np.zeros((len(ds), 3, GRID_H, GRID_W), 'u1')
    for i in range(len(ds)):
        im = cv2.resize(ds.image(i), (W4, GRID_H), interpolation=cv2.INTER_AREA)
        out[i, :, :, 16:16 + W4] = im.transpose(2, 0, 1)
    return out


class EveObject(nn.Module):
    def __init__(self, weights, scenes, t_max=30):
        super().__init__()
        self.net = RefineNet.pretrained(weights) if weights else RefineNet()
        self.scenes, self.t_max = torch.from_numpy(scenes), t_max
        self.beta = nn.Parameter(torch.tensor(20.))
        ys = ((torch.arange(GH) + .5) * GRID_H / GH).long()
        xs = ((torch.arange(GW) + .5) * W4 / GW).long() + 16
        self.register_buffer('pick', (ys[:, None] * GRID_W + xs[None]).flatten(), persistent=False)

    def heat(self, b):
        """Refined heatmaps [B,T,72,128]."""
        T = min(b['m'].shape[1], self.t_max)
        im = self.scenes[b['img']].float() / 255.
        c = torch.tensor([(GRID_W - 1) / 2, (GRID_H - 1) / 2])
        h, out = None, []
        for t in range(T):
            hm, _, h = self.net(im, gaussian_heatmap(b['m'][:, t] * PX + c, 10.)[:, None], h)
            out.append(hm[:, 0])
        return torch.stack(out, 1)

    def read(self, hm, b):
        """Heatmaps -> log-probability of every object, [B,T,1+N]."""
        B, T = hm.shape[:2]
        z = self.beta * hm.flatten(2)[:, :, self.pick]
        p = z.log_softmax(-1).exp().view(B * T, GH, GW)
        lab = b['label'][:, None].expand(-1, T, -1, -1).flatten(0, 1)
        P = object_mass(p, lab, b['N']).view(B, T, -1)
        return torch.log(P + 1e-6).masked_fill(~b['valid'][:, None], -1e4).log_softmax(-1)

    def forward(self, b, d=None):
        out = self.read(self.heat(b), b)
        full = b['m'].shape[1]
        return out if out.shape[1] == full else torch.cat([out, out.detach()[:, -1:].expand(-1, full - out.shape[1], -1)], 1)
