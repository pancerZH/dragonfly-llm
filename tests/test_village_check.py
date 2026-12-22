"""The village demo's reading of stances and its headless check, on a toy model."""

import random

import pytest
import torch

pytest.importorskip("transformers")

from dragonfly.npc import village as V  # noqa: E402
from dragonfly.npc import village_check as C  # noqa: E402
from dragonfly.npc.stance import LINES, STATES, read_stances, state_of  # noqa: E402
from test_npc import tiny_pool  # noqa: E402


def test_fear_tells_a_friend_from_a_stranger():
    greet, avoid, flee = [0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]
    assert state_of(greet, greet) == "trust"
    assert state_of(greet, avoid) == state_of(greet, flee) == "stranger"
    assert state_of(avoid, avoid) == "wary" and state_of(flee, flee) == "fear"


def test_stances_are_read_per_npc_whatever_its_drives_and_nothing_is_written():
    pool = tiny_pool()
    for n in ("a", "b"):
        pool.add(n)
    pool.observe({"a": " Sam hit you.", "b": " Sam gave you bread."})
    W = {n: w.clone() for n, w in pool.W.items()}
    pairs = [("a", "Sam"), ("b", "Sam"), ("a", "Lo")]
    got = read_stances(pool, pairs, chunk=5)  # chunks cut across pairs
    pool.set_drives("a", hunger=1.0, fear=1.0)
    for x, y, pair in zip(got, read_stances(pool, pairs), pairs):
        assert x["calm"] == pytest.approx(y["calm"], abs=1e-5) and x["afraid"] == pytest.approx(y["afraid"], abs=1e-5)
        assert x["calm"] == pytest.approx(read_stances(pool, [pair])[0]["calm"], abs=1e-5)
    assert all(torch.equal(W[n], pool.W[n]) for n in W)
    assert read_stances(pool, []) == []


def test_a_village_records_exactly_the_deeds_its_people_live_through():
    people, ticks, acts = C.make_village(random.Random(0), 12, 3)
    assert len(ticks) == 3 * C.PER_DAY and all(set(t) == set(people) for t in ticks)
    for n in people:
        lived = {}
        for t in ticks:
            assert t[n].text.startswith(" ") and t[n].name != n
            if t[n].kind == "event":
                lived.setdefault(t[n].name, []).append(t[n].tag)
        assert lived == acts[-1][n] and len(lived) <= C.NEIGHBOURS


def test_the_check_runs_end_to_end_and_leaves_no_test_npcs_behind(monkeypatch):
    monkeypatch.setitem(V.CANDS, "meet", ("x", "y", "z"))  # the toy tokenizer has one token per character
    pool, rng = tiny_pool(), random.Random(0)
    people, ticks, acts = C.make_village(rng, 4, 2)
    res = C.life(pool, people, ticks, acts)
    assert sum(sum(r.values()) for r in res["table"].values()) == 2 * 4 * 3 and set(res["recall"]) == set(STATES)
    assert 0 <= C.told(pool, rng, C.seen, 6)["other_stays_stranger"] <= 1
    assert set(pool.W) == set(people)
    assert set(C.speed(pool, people, ticks[0], reps=1)) == {"tick_ms", "table_ms"}


def test_seen_deeds_name_both_people():
    assert all("{n}" in s and "{m}" in s for k in V.KINDS for s in C.SEEN[k]) and len(LINES) > 1
