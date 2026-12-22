"""The village page against the Python side: same rule, wording the model knows, and the backend's calls."""

import json
import random
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

pytest.importorskip("transformers")

from dragonfly.npc import village as V  # noqa: E402
from dragonfly.npc.stance import OF_KIND, STATES  # noqa: E402
from test_npc import tiny_pool  # noqa: E402

ENGINE = Path(__file__).resolve().parents[1] / "web/village/engine"


def node(script, data=None):
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    r = subprocess.run(["node", "--input-type=module", "-e", script], input=json.dumps(data), capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_the_page_judges_acts_by_the_rule_of_the_training(monkeypatch):
    for name, v in (("LABEL_DECAY", 0.5), ("VIOLENT_WEIGHT", 2.0), ("MIXED_MARGIN", 0.5)):
        monkeypatch.setattr(V, name, v)
    rng = random.Random(0)
    acts = [[rng.choice(["", "", "~", "^"]) + rng.choice(V.KINDS) for _ in range(rng.randint(0, 7))] for _ in range(3000)]
    got = node(f"import {{ stanceOf }} from 'file://{ENGINE}/rule.js'; import fs from 'node:fs';"
               "console.log(JSON.stringify(JSON.parse(fs.readFileSync(0)).map(stanceOf)))", acts)
    assert got == [OF_KIND[V.attitude(a)] for a in acts] and set(got) == set(STATES)


def test_the_village_speaks_sentences_the_model_was_trained_or_tested_on():
    t = node(f"import * as T from 'file://{ENGINE}/text.js'; import {{ PEOPLE }} from 'file://{ENGINE}/world.js';"
             "console.log(JSON.stringify({...T, names: PEOPLE.map((p) => p.id)}))")
    flat = lambda table: sum(table.values(), [])  # noqa: E731
    for k in V.KINDS:
        assert {d["en"] for d in t["DEEDS"][k]} <= set(flat(V.ACTIONS[k]))
        assert all(d["see"].count("{m}") == 1 and "{m}" in d["zh"] for d in t["DEEDS"][k])
    assert {p["en"] for p in t["PLACE"].values()} <= set(flat(V.PREFIX))
    assert set(sum(t["MEET"].values(), [])) <= set(flat(V.MEET)) and set(t["TRADE"]) <= set(flat(V.TRADE))
    assert set(t["INN"]) <= set(flat(V.INN)) and set(t["FOODS"]) <= set(flat(V.FOODS))
    assert {s["en"] for s in t["NEUTRAL"]} <= set(flat(V.NEUTRAL)) and {s["en"] for s in t["DISTRACT"]} <= set(flat(V.DISTRACT))
    assert {k: tuple(v) for k, v in t["OPTIONS"].items()} == V.CANDS and set(t["names"]) <= set(V.NAMES)


def test_the_backend_answers_the_calls_of_the_page(monkeypatch):
    from dragonfly.npc.serve import Brain, make_server

    monkeypatch.setitem(V.CANDS, "meet", ("x", "y", "z"))  # the toy tokenizer has one token per character
    pool = tiny_pool()
    server = make_server(Brain(pool, "toy", ["hearsay"]), port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def call(name, **body):
        return json.load(urllib.request.urlopen(urllib.request.Request(f"{base}/api/{name}", json.dumps(body).encode())))

    try:
        assert call("info") == {"name": "toy", "standin": False, "caps": {"hearsay": True, "witness": False}}
        call("reset", npcs=["Gone"])
        call("reset", npcs=["Anna", "Otto"])
        assert set(pool.W) == {"Anna", "Otto"}
        call("observe", items=[{"npc": "Anna", "text": " Otto hit you.", "drives": [0.5, 0, -0.6]}])
        assert pool.W["Anna"].abs().sum() > 0 and pool.W["Otto"].abs().sum() == 0
        assert pool.drives["Anna"].tolist() == pytest.approx([0.5, 0, -0.6])
        p = call("choose", items=[{"npc": "Otto", "text": " Anna?", "options": ["y", "x"], "drives": [0, 0, 0]}])
        assert len(p) == 1 and sum(p[0]) == pytest.approx(1)
        s = call("stances", pairs=[["Anna", "Otto"], ["Otto", "Anna"]])
        assert len(s) == 2 and all(x["state"] in STATES and sum(x["calm"]) == pytest.approx(1) for x in s)
        for bad in (("nope", {}), ("choose", {"items": [{"npc": "Otto", "text": "a", "options": ["xy"], "drives": [0, 0, 0]}]})):
            with pytest.raises(urllib.error.HTTPError) as e:
                call(bad[0], **bad[1])
            assert e.value.code == 400
        assert b"<html" in urllib.request.urlopen(f"{base}/index.html").read().lower()
    finally:
        server.shutdown()
        server.server_close()
