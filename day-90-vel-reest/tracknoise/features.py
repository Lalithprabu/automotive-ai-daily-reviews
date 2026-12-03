"""Target-centric MTR-style inputs from a (possibly corrupted) history.

As in MTR's WaymoDataset (and the paper's patch), the centre frame is built from the NOISY current observation of the
target, the way it would be on a car, and the acceleration feature is derived from the velocity feature:
    acc_t = (v_t - v_{t-1}) / dt,  acc_0 = acc_1
so a re-estimated velocity also corrupts the acceleration. Agent features per frame (25):
    x, y | length, width | vehicle, pedestrian, is_target, is_sdc | time one-hot (11) | sin h, cos h | vx, vy | ax, ay
Map tokens: the P_SEL lane polylines nearest the target, points [x, y, dir_x, dir_y] in the target frame.

Pathway switches (paper's camera-ready control "item 5"):
    acc_from_clean  the acceleration feature comes from the CLEAN velocity (only the velocity feature is corrupted)
    vel_feat_clean  the velocity feature is CLEAN (only the acceleration feature carries the re-estimated velocity)
    drop_velocity   velocity (and so acceleration) inputs zeroed: the no-velocity model
"""
from __future__ import annotations

import numpy as np
import torch

from .sim import DT, T_HIST

P_SEL = 32
MAP_STRIDE = 2                    # use every 2nd polyline point (2 m spacing, 5 points per token)
D_AGENT = 25


def rotate(xy, c, s):
    return torch.stack([xy[..., 0] * c - xy[..., 1] * s, xy[..., 0] * s + xy[..., 1] * c], -1)


def build_batch(trajs, past_noisy, types, poly, pmask, scene_idx, agent_idx, acc_from_clean=False,
                vel_feat_clean=False, drop_velocity=False):
    """trajs (S, N, T_ALL, 10) clean; past_noisy (S, N, T_HIST, 10) what the tracker gives; scene_idx, agent_idx (B,).
    Returns a dict of tensors (B, ...). GT future is expressed in the noisy target frame."""
    si = torch.as_tensor(scene_idx)
    ai = torch.as_tensor(agent_idx)
    B = len(si)
    past = torch.as_tensor(past_noisy[scene_idx])                     # (B, N, Th, 10)
    clean_past = torch.as_tensor(trajs[scene_idx, :, :T_HIST])
    fut = torch.as_tensor(trajs[scene_idx, agent_idx, T_HIST:])      # (B, Tf, 10) clean truth
    typ = torch.as_tensor(types[scene_idx])                           # (B, N)
    ar = torch.arange(B)
    cen = past[ar, ai, -1]                                            # noisy current state of the target
    cx, cy, ch = cen[:, 0], cen[:, 1], cen[:, 6]
    c, s = torch.cos(-ch), torch.sin(-ch)
    C, S_ = c[:, None, None], s[:, None, None]

    valid = past[..., 9] > 0
    xy = rotate(past[..., 0:2] - torch.stack([cx, cy], -1)[:, None, None], C, S_)
    vel = rotate(past[..., 7:9], C, S_)
    vel_clean = rotate(clean_past[..., 7:9], C, S_)
    v_feat = vel_clean if vel_feat_clean else vel
    v_for_acc = vel_clean if acc_from_clean else vel
    acc = torch.zeros_like(vel)
    acc[:, :, 1:] = (v_for_acc[:, :, 1:] - v_for_acc[:, :, :-1]) / DT
    acc[:, :, 0] = acc[:, :, 1]
    if drop_velocity:
        v_feat, acc = torch.zeros_like(v_feat), torch.zeros_like(acc)
    hd = past[..., 6] - ch[:, None, None]
    N = past.shape[1]
    onehot = torch.zeros(B, N, 4)
    onehot[..., 0] = (typ == 0).float()
    onehot[..., 1] = (typ == 1).float()
    onehot[ar, ai, 2] = 1.0
    onehot[:, 0, 3] = 1.0
    t_oh = torch.eye(T_HIST)[None, None].expand(B, N, T_HIST, T_HIST)
    feat = torch.cat([xy, past[..., 3:5], onehot[:, :, None].expand(B, N, T_HIST, 4), t_oh,
                      torch.sin(hd)[..., None], torch.cos(hd)[..., None], v_feat, acc], -1)
    feat = feat * valid[..., None]
    agent_mask = valid & (typ >= 0)[..., None]
    # positional encoding: each agent's last valid position
    last_valid = torch.where(agent_mask.any(-1, keepdim=True), agent_mask.float().cumsum(-1).argmax(-1, keepdim=True),
                             torch.zeros_like(agent_mask[..., :1], dtype=torch.long))
    agent_pos = torch.gather(xy, 2, last_valid[..., None].expand(B, N, 1, 2)).squeeze(2)

    # map: nearest P_SEL polylines
    pl = torch.as_tensor(poly[scene_idx][:, :, ::MAP_STRIDE])        # (B, P, M, 4)
    pm = torch.as_tensor(pmask[scene_idx][:, :, ::MAP_STRIDE])
    pxy = rotate(pl[..., 0:2] - torch.stack([cx, cy], -1)[:, None, None], C, S_)
    pdir = rotate(pl[..., 2:4], C, S_)
    d = torch.where(pm, pxy.norm(dim=-1), torch.full_like(pm, 1e6, dtype=torch.float32)).min(-1).values
    sel = d.topk(P_SEL, largest=False).indices                        # (B, P_SEL)
    g = lambda t_: torch.gather(t_, 1, sel.view(B, P_SEL, *[1] * (t_.dim() - 2)).expand(B, P_SEL, *t_.shape[2:]))
    pxy, pdir, pm = g(pxy), g(pdir), g(pm)
    map_feat = torch.cat([pxy, pdir], -1) * pm[..., None]
    map_pos = (pxy * pm[..., None]).sum(2) / pm.sum(2, keepdim=True).clamp(min=1)

    gt = rotate(fut[..., 0:2] - torch.stack([cx, cy], -1)[:, None], c[:, None], s[:, None])     # (B, Tf, 2)
    gt_h = fut[..., 6] - ch[:, None]
    gt_speed0 = torch.as_tensor(trajs[scene_idx, agent_idx, T_HIST - 1, 7:9]).norm(dim=-1)
    return dict(agent=feat.float(), agent_mask=agent_mask, agent_pos=agent_pos.float(), target=ai,
                target_type=typ[ar, ai].clamp(min=0), map=map_feat.float(), map_mask=pm, map_pos=map_pos.float(),
                gt=gt.float(), gt_heading=gt_h.float(), gt_speed0=gt_speed0.float(),
                frame=torch.stack([cx, cy, ch], -1).float())


def sample_index(target):
    """All (scene, agent) pairs to predict. target (S, 4) with -1 padding."""
    s, k = np.nonzero(target >= 0)
    return s, target[s, k]
