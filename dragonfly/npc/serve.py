"""Backend of the village page: the LLM remembers and decides for the villagers, the world itself runs in the page.

    uv run --group llm python -m dragonfly.npc.serve --ckpt ckpt/npc-....pt      # then open http://localhost:8010/village/

Serves web/ and answers POST /api/<call> with JSON, one call at a time (web/village/engine/brain.js has the same calls):

    info                                         -> {name, standin, caps}
    reset   {npcs}                               empty memories for these villagers
    observe {items: [{npc, text, drives}]}       each lives one sentence; an npc comes at most once per call
    choose  {items: [{npc, text, options, drives}]} -> [[probability per option]]
    stances {pairs: [[npc, person]]}             -> [{state, calm, afraid, kept}]  (stance.py; kept: the six numbers)
    forget  {npc, person?}                       one person, or everyone
    swap    {a, b}                               these two exchange their memories

`--caps` says which second-hand sentences the villagers hear and see (hearsay, witness); the world holds back the rest.
"""

from __future__ import annotations

import argparse
import json
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dragonfly.npc.runtime import DRIVES
from dragonfly.npc.stance import impressions, read_stances

WEB = Path(__file__).resolve().parents[2] / "web"
CAPS = ("hearsay", "witness")


class Brain:
    def __init__(self, pool, name, caps=()):
        self.pool, self.name, self.caps = pool, name, caps
        self.lock = threading.Lock()  # one GPU, one shared model

    def call(self, name, body):
        if name not in ("info", "reset", "observe", "choose", "stances", "forget", "swap"):
            raise ValueError(f"no such call: {name}")
        with self.lock:
            return getattr(self, name)(**body)

    def info(self):
        return {"name": self.name, "standin": False, "caps": {c: c in self.caps for c in CAPS}}

    def reset(self, npcs):
        self.pool.know(npcs)  # nobody else lives here
        for n in list(self.pool.W):
            self.pool.remove(n)
        for n in npcs:
            self.pool.add(n)

    def _set_drives(self, items):
        if len({i["npc"] for i in items}) < len(items):
            raise ValueError("an npc comes at most once per call")
        for i in items:
            self.pool.set_drives(i["npc"], **dict(zip(DRIVES, i["drives"])))

    def observe(self, items):
        self._set_drives(items)
        self.pool.observe({i["npc"]: i["text"] for i in items})

    def choose(self, items):
        self._set_drives(items)
        got = self.pool.choose({i["npc"]: (i["text"], i["options"]) for i in items})
        return [[got[i["npc"]][o] for o in i["options"]] for i in items]

    def stances(self, pairs):
        pairs = [tuple(p) for p in pairs]
        return [s | {"kept": k} for s, k in zip(read_stances(self.pool, pairs), impressions(self.pool, pairs))]

    def forget(self, npc, person=None):
        self.pool.forget(npc, person)

    def swap(self, a, b):
        W = self.pool.W
        W[a], W[b] = W[b], W[a]


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, brain, **kw):
        self.brain = brain
        super().__init__(*args, directory=str(WEB), **kw)

    def do_POST(self):
        try:
            if not self.path.startswith("/api/"):
                raise ValueError("POST goes to /api/")
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            code, out = 200, self.brain.call(self.path.removeprefix("/api/"), body)
        except (ValueError, KeyError, TypeError) as e:
            code, out = 400, {"error": f"{type(e).__name__}: {e}"}
        data = json.dumps(out).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def make_server(brain, port, host="127.0.0.1"):
    return ThreadingHTTPServer((host, port), partial(Handler, brain=brain))


def main():
    from dragonfly.npc.runtime import NPCPool

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--caps", default="hearsay,witness", help="what else than deeds done to them the villagers learn from")
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    caps = [c for c in args.caps.split(",") if c]
    if set(caps) - set(CAPS):
        ap.error(f"--caps takes {CAPS}")
    pool = NPCPool.load(args.ckpt, args.device)
    server = make_server(Brain(pool, f"{pool.agent.cfg.model_name.split('/')[-1]} · {Path(args.ckpt).stem}", caps), args.port)
    print(f"http://localhost:{args.port}/village/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
