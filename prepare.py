"""Build cache/ from the two public repositories (once, about a minute).

    git clone https://github.com/NUS-VIP/predicting-human-gaze-beyond-pixels      # OSIE, MIT licence
    python prepare.py predicting-human-gaze-beyond-pixels

osie.npz   photos' names, 5,551 object masks, attributes, fixations
seq.npz    scanpaths at 10 Hz with the object under every sample
prior.npz  log p(x | scene) from the pretrained scene network, one map per photo
"""
import os
import sys

import numpy as np
import torch

from gonet import osie, sequences
from gonet.safeload import state_dict
from gonet.scene import SceneNet, to_input


def main(repo, out='cache', weights='weights/unisal_mit1003.npz'):
    os.makedirs(out, exist_ok=True)
    osie.convert(repo, f'{out}/osie.npz')
    ds = osie.OSIE(f'{out}/osie.npz', f'{repo}/data/stimuli')
    print(len(ds), 'photos', len(ds.obj_img), 'objects', len(ds.fix), 'fixations')
    np.savez_compressed(f'{out}/seq.npz', **sequences.build(ds))
    net = SceneNet()
    net.load_state_dict(state_dict(weights))
    net.eval()
    grid = (sequences.GH, sequences.GW)
    with torch.inference_mode():
        lp = np.stack([net(to_input(ds.image(i)), grid)[0][0].numpy() for i in range(len(ds))])
    np.savez(f'{out}/prior.npz', mit1003=lp)


if __name__ == '__main__':
    main(*sys.argv[1:])
