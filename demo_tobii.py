"""The whole network on a real recording: eye video + scene video from glasses, 28 s, one person.

    git clone https://github.com/dcnieho/GlassesViewer          # MIT licence, holds a Tobii Glasses 2 recording
    python demo_tobii.py GlassesViewer --video demo.mp4

The wearer looks for red pins on two notice boards, so the "objects" are 23 posters and sheets. Their outlines were
drawn by hand once per board and carried through the video by homographies (assets/tobii_boards.npz).
Calibration: five looks from the first ten seconds, with the gaze that the glasses themselves report as the
target. That same gaze says afterwards which poster was really looked at. Nothing is trained on this recording.
"""
import argparse
import gzip
import json
import os

import cv2
import numpy as np
import torch

from gonet import eyesim
from gonet.model import GazeObjectNet
from gonet.sync import pair

HERE = os.path.dirname(os.path.abspath(__file__))
REC = 'demo_data/projects/raoscyb/recordings/gzz7stc/segments/1/'
PX_PER_DEG, SIZE = 19.8, (1080, 1920)                    # from Tobii's own eye directions against its scene gaze
LAG = .040                                               # sync.estimate_lag: eye frames are 40 ms early


class Recording:
    def __init__(self, repo):
        self.dir = os.path.join(repo, REC)
        rows = [json.loads(v) for v in gzip.open(self.dir + 'livedata.json.gz', 'rt') if v.strip()]
        clock = lambda k: np.polyfit(*np.array([[d[k], d['ts']] for d in rows if k in d], float).T, 1)
        self.to_t = {k: clock(k) for k in ('evts', 'vts')}               # video time -> clock of the glasses
        g = np.array([[d['ts'], *d['gp']] for d in rows if 'gp' in d and d['s'] == 0], float)
        self.gaze_t, self.gaze = g[:, 0] / 1e6, g[:, 1:] * [SIZE[1], SIZE[0]]
        self.eye_t = np.polyval(self.to_t['evts'], np.arange(1388) * 20000.) / 1e6           # 50 Hz
        z = np.load(os.path.join(HERE, 'assets', 'tobii_boards.npz'))
        self.H, self.names = z['HH'], [str(v) for v in z['names']]
        self.polys = [(0, z[f'a{j}']) for j in range(10)] + [(1, z[f'b{j}']) for j in range(13)]

    def pupils(self):
        """[1388,5] pupil descriptors of eye view 0 (NaN = none), as EllSeg found them."""
        return np.load(os.path.join(HERE, 'assets', 'tobii_pupils.npy'))

    def eye_frames(self, view=0):
        cap = cv2.VideoCapture(self.dir + 'eyesstream.mp4')
        while True:
            ok, f = cap.read()
            if not ok:
                return
            yield f[240 * view:240 * (view + 1), :, 0]

    def scene_time(self, k):
        """Clock time of scene frame k."""
        fps = cv2.VideoCapture(self.dir + 'fullstream.mp4').get(cv2.CAP_PROP_FPS)
        return np.polyval(self.to_t['vts'], np.asarray(k) / fps * 1e6) / 1e6

    def scene_frames(self, every=1):
        cap, k = cv2.VideoCapture(self.dir + 'fullstream.mp4'), 0
        while cap.grab():
            if k % every == 0:
                yield k, cap.retrieve()[1]
            k += 1

    def true_gaze(self, t):
        j = np.abs(self.gaze_t[:, None] - np.atleast_1d(t)).argmin(0)
        g = self.gaze[j].copy()
        g[np.abs(self.gaze_t[j] - np.atleast_1d(t)) > .011] = np.nan
        return g

    def outlines(self, k):
        """Outline of every object in scene frame k, None where its board is out of view."""
        return [cv2.perspectiveTransform(p[None], self.H[k, b])[0] if np.isfinite(self.H[k, b]).all() else None
                for b, p in self.polys]

    def looked_at(self, k, g):
        """-> object under the gaze point (0 = none), distance in pixels to the nearest outline"""
        best, area, edge = 0, np.inf, np.inf
        for j, p in enumerate(self.outlines(k)):
            if p is None:
                continue
            d = cv2.pointPolygonTest(p, (float(g[0]), float(g[1])), True)
            a = cv2.contourArea(p)
            edge = min(edge, abs(d))
            if d >= 0 and a < area:
                best, area = j + 1, a
        return best, edge


def masks(outlines):
    out = []
    for p in outlines:
        m = np.zeros(SIZE, 'u1')
        if p is not None:
            cv2.fillPoly(m, [np.round(p).astype('i4')], 1)
        out.append(m > 0)
    return out


def fixations(t, y, good, most=.6, least=6):
    """Runs of eye frames during which the gaze stays put. y in degrees."""
    d = np.r_[np.inf, np.linalg.norm(np.diff(y, axis=0), axis=1)]
    out, cur = [], []
    for k in range(len(t)):
        if good[k] and d[k] < most:
            cur.append(k)
        else:
            out, cur = out + [cur] * (len(cur) >= least), []
    return out + [cur] * (len(cur) >= least)


def spread_out(points, k):
    """Indices of k points that lie far apart: the job that the five tags do in the real set-up."""
    i = [int(np.linalg.norm(points - np.median(points, 0), axis=1).argmin())]
    while len(i) < k:
        i.append(int(np.linalg.norm(points[:, None] - points[i][None], axis=2).min(1).argmax()))
    return i


def main():
    a = argparse.ArgumentParser()
    a.add_argument('repo')
    a.add_argument('--weights', default=os.path.join(HERE, 'weights'))
    a.add_argument('--segment', action='store_true', help='run EllSeg on the eye video (about 5 min on a CPU)')
    a.add_argument('--every', type=int, default=2, help='use every n-th scene frame')
    a.add_argument('--video', help='write an annotated .mp4')
    a = a.parse_args()
    rec = Recording(a.repo)
    net = GazeObjectNet.load(a.weights, SIZE, 1 / PX_PER_DEG)
    if a.segment:
        H, W = net.pupil.size
        E = np.full((1388, 5), np.nan, 'f4')
        for k, f in enumerate(rec.eye_frames()):
            v = net.pupils([f])
            E[k] = v[0] if len(v) else np.nan
    else:
        E = rec.pupils()
    good = np.isfinite(E).all(1)
    y = (rec.true_gaze(rec.eye_t + LAG) - [SIZE[1] / 2, SIZE[0] / 2]) / PX_PER_DEG
    early = rec.eye_t < rec.eye_t[0] + 10
    fix = fixations(rec.eye_t, y, good & early & np.isfinite(y).all(1))
    five = [fix[i] for i in spread_out(np.array([np.median(y[f], 0) for f in fix]), 5)]
    net.calibrate([torch.from_numpy(E[f]).float() for f in five],
                  [np.median(y[f], 0) * PX_PER_DEG + [SIZE[1] / 2, SIZE[0] / 2] for f in five])
    used = np.concatenate([rec.eye_t[f] for f in five]) + LAG

    times = rec.scene_time(np.arange(0, len(rec.H), a.every))
    out, rows = None, []
    for (k, bgr), t, i in zip(rec.scene_frames(a.every), times, pair(rec.eye_t, times, LAG)):
        ol = rec.outlines(k)
        r = net.step(bgr[..., ::-1], torch.from_numpy(E[i][good[i]]).float(), masks(ol))
        g = rec.true_gaze(t)[0]
        if r is not None and np.isfinite(g).all() and np.abs(used - t).min() > .05:
            j, edge = rec.looked_at(k, g)
            p = r['prob']
            rows.append((t, j, p.argmax(), p[j], p.max(), edge / PX_PER_DEG, *(r['gaze_px'] - g) / PX_PER_DEG, *r['shift_deg']))
        if a.video:
            bgr = draw(bgr.copy(), r, g, ol, rec.names)
            if out is None:
                out = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*'mp4v'), 25 / a.every, bgr.shape[1::-1])
            out.write(bgr)
    if out is not None:
        out.release()
    R = np.array(rows)
    clear = R[:, 5] > .7
    print(f'{len(R)} scene frames, median gaze error {np.median(np.hypot(R[:, 6], R[:, 7])):.2f} degrees')
    for name, s in (('all frames', slice(None)), ('gaze at least 0.7 degrees from an outline', clear)):
        print(f'{name}: right object {np.mean(R[s, 1] == R[s, 2]):.1%}, mean probability of the right object {R[s, 3].mean():.2f}')


def draw(im, r, g, outlines, names):
    if r is not None:
        p = r['prob']
        for j in np.argsort(p[1:])[-4:]:
            if outlines[j] is not None and p[j + 1] > .03:
                q = np.round(outlines[j]).astype('i4')
                cv2.polylines(im, [q], True, (0, 200, 255), 2 + int(8 * p[j + 1]))
                c = np.clip(q.mean(0), [20, 60], [SIZE[1] - 420, SIZE[0] - 20]).astype(int)
                for col, w in (((0, 0, 0), 9), ((255, 255, 255), 3)):
                    cv2.putText(im, f'{names[j]} {p[j + 1]:.0%}', tuple(int(v) for v in c), 0, 1.3, col, w, cv2.LINE_AA)
        cv2.circle(im, tuple(int(v) for v in r['gaze_px']), 16, (255, 128, 0), -1)
        cv2.putText(im, f'none of them {p[0]:.0%}', (30, 60), 0, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
    if np.isfinite(g).all():
        cv2.circle(im, tuple(int(v) for v in g), 26, (0, 255, 0), 5)
    return cv2.resize(im, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)


if __name__ == '__main__':
    main()
