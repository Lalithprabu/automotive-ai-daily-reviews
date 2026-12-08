import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from unicorn.models import N_SIDE, SemanticGuidedInteraction, UniCORNLite, occ_loss  # noqa: E402
from unicorn.qa import ANSWERS, OCC_PROMPT, TOK, TYPES, VALID, make_questions, zone_mask, zone_of  # noqa: E402
from unicorn.sim import G, make_scene, sample, visibility  # noqa: E402


def test_sample_shapes_and_static_world():
    rng = np.random.default_rng(0)
    sc = make_scene(rng)
    d = sample(sc, 0.0, rng)
    assert d["obs"].shape == (4, 5, G, G)
    assert d["gmo"].shape == (5, G, G) and d["flow"].shape == (4, 2, G, G)
    # static structure is fixed in the (current-ego) frame for every label frame
    assert all((d["gso"][k] == d["gso"][0]).all() for k in range(5))
    assert not (d["gmo"] & d["gso"]).any()


def test_visibility_blocks_rays():
    occ = np.zeros((G, G), bool)
    occ[20, 22:27] = True                       # a wall 4 m in front of the ego (row 20 ~ y = +3.5 m)
    vis = visibility(occ, 0.0, 0.0)
    assert vis[10, 24] == False                 # behind the wall  # noqa: E712
    assert vis[30, 24] == True                  # behind the ego, clear  # noqa: E712
    assert vis[20, 24] == True                  # the wall itself is visible  # noqa: E712


def test_zone_mask_matches_zone_of():
    for (x, y) in [(0.5, 5), (-6, 6), (-8, 0.5), (0.5, -15), (12, -12), (15, 0.5)]:
        sec, ring = zone_of(x, y)
        r, c = int(24 - y), int(x + 24)
        assert zone_mask(sec, ring)[r, c]


def test_questions_have_legal_answers():
    rng = np.random.default_rng(1)
    for _ in range(20):
        d = sample(make_scene(rng), 0.0, rng)
        for typ, tok, ans in make_questions(d["states"], rng):
            assert ans in VALID[typ] and tok[0] == TOK[typ]


def test_model_shapes_and_answer_masking():
    m = UniCORNLite()
    obs = torch.rand(3, 4, 5, G, G)
    q = torch.tensor(np.stack([OCC_PROMPT] * 3))
    q[:, 0] = TOK["SE"]
    out = m(obs, q, torch.tensor([1, 1, 1]))
    assert out["occ"].shape == (3, 5, 2, G, G) and out["flow"].shape == (3, 4, 2, G, G)
    assert out["ans"].shape == (3, len(ANSWERS)) and out["sel"].shape == (3, 36)
    assert set(out["ans"].argmax(1).tolist()) <= set(VALID["SE"])


def test_straight_through_gate_trains_relevance_scores():
    sgi = SemanticGuidedInteraction(d=48, k=8)
    V = torch.randn(2, N_SIDE * N_SIDE, 48)
    Tq = torch.randn(2, 5, 48)
    z, idx, s = sgi(V, Tq, torch.zeros(2, 5, dtype=torch.bool))
    z.sum().backward()
    assert sgi.wq.weight.grad is not None and sgi.wq.weight.grad.abs().sum() > 0
    # top-k really picks the highest scores
    assert torch.equal(idx, s.topk(8, 1).indices)


def test_scatter_back_places_tokens():
    m = UniCORNLite()
    Zo = torch.randn(1, 36, 48)
    idx = torch.arange(36).unsqueeze(0) * 4
    R = m._to_voxels(Zo, torch.zeros(1, 48), idx)
    filled = (R[0] - m.glob.bias[:, None, None]).abs().sum(0).flatten() > 1e-6
    assert filled.nonzero().flatten().tolist() == (torch.arange(36) * 4).tolist()


def test_occ_loss_finite_and_ablations_build():
    for inter in ("sgi", "pool"):
        for llm_occ in (True, False):
            m = UniCORNLite(interaction=inter, llm_occ=llm_occ)
            out = m(torch.rand(2, 4, 5, G, G))
            loss, _, _ = occ_loss(out, torch.rand(2, 5, G, G) > 0.9, torch.rand(2, 5, G, G) > 0.8,
                                  torch.randn(2, 4, 2, G, G))
            assert torch.isfinite(loss)
    assert len(TYPES) == 4
