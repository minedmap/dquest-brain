"""Stimulus groups and species graphs, parsed exactly as the original report scripts parse them (read-only)."""
from __future__ import annotations

import re
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

from .common import ROOT


@lru_cache(None)
def sugar() -> tuple:
    """report_exp0*.py: SUGAR = ids inside `sugar=[...]` of exp01_sugar.py."""
    src = (ROOT / 'exp01_sugar.py').read_text()
    return tuple(int(x) for x in re.findall(r'7205759\d+', src.split('sugar=')[1].split(']')[0]))


@lru_cache(None)
def bitter() -> tuple:
    """report_exp02/03.py: BITTER = ids inside `BITTER = [...]` of analyze_exp02.py."""
    src = (ROOT / 'analyze_exp02.py').read_text()
    return tuple(int(x) for x in re.findall(r'7205759\d+', src.split('BITTER = [')[1].split(']')[0]))


GROUPS = {'sugar': sugar, 'bitter': bitter}


def group_ids(name: str) -> tuple:
    return GROUPS[name]()


@lru_cache(None)
def species_graph(sp: str):
    """species_sim.worm()/larva() -> (names, pre, post, w, sign, inp, has_sign). species_sim is import-safe."""
    sys.path.insert(0, str(ROOT))
    import species_sim as ss
    return {'worm': ss.worm, 'larva': ss.larva}[sp]()


def species_hops(sp: str) -> dict:
    """report_exp05.py: G[sp] = dict(N, inp, hop=bfs(adj, inp))."""
    from .metrics.brain import bfs_exp05
    names, pre, post, w, sign, inp, _ = species_graph(sp)
    adj = pd.Series(post).groupby(pre).apply(list).to_dict()
    return dict(N=len(names), inp=set(inp), hop=bfs_exp05(adj, list(inp)))


def adult_hops() -> dict:
    from .metrics.brain import adjacency, bfs_exp05
    return dict(N=127400, inp=set(sugar()), hop=bfs_exp05(adjacency(), list(sugar())))


def species_edges(sp: str, seed: int, signed: bool):
    """species_sim.run(): po = rng.permutation(post) if seed else post; W = w * (sign if signed else 1)."""
    names, pre, post, w, sign, inp, _ = species_graph(sp)
    po = np.random.default_rng(seed).permutation(post) if seed else post
    W = w * (sign if signed else 1.0)
    return np.arange(len(names)), pre, po, W, list(inp)
