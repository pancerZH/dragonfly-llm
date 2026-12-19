"""Export a dragonfly checkpoint for the browser tank game (`web/`).

Writes two files into `--out`:
  - `dragonfly.onnx`: one life step `(x0, state, W) -> (logits, W_next)`;
  - `embed.bin` + `embed.json`: token table and feedback projection, applied in JS so that
    every game species can carry its own random novel vector.

Then checks ONNX Runtime against PyTorch on real eval transitions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dragonfly.core import DragonflyAgent
from dragonfly.eval import DirectNovelWorld, SocialAvoidWorld
from dragonfly.model import Attention, apply_rope


def _attn_forward_explicit_gqa(self, x, cos, sin, mask="bidir"):
    """Same math as `Attention.forward` with bidir mask, but repeats KV heads explicitly for ONNX."""
    B, T, _ = x.shape
    q = self.wq(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
    k = self.wk(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
    v = self.wv(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    rep = self.n_head // self.n_kv_head
    k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
    att = (q @ k.transpose(-1, -2)) * (1.0 / self.head_dim**0.5)
    y = F.softmax(att, dim=-1) @ v
    return self.wo(y.transpose(1, 2).reshape(B, T, -1))


def _strip_metadata(path: Path) -> None:
    """Drop exporter stack traces and doc strings (they embed local absolute source paths)."""
    import onnx

    m = onnx.load(str(path))
    m.doc_string = ""
    del m.metadata_props[:]

    def clean(graph) -> None:
        graph.doc_string = ""
        for coll in (graph.node, graph.input, graph.output, graph.value_info, graph.initializer):
            for item in coll:
                item.doc_string = ""
                if hasattr(item, "metadata_props"):
                    del item.metadata_props[:]
        for node in graph.node:
            for attr in node.attribute:
                if attr.g is not None and attr.HasField("g"):
                    clean(attr.g)

    clean(m.graph)
    onnx.save(m, str(path))
    blob = path.read_bytes()
    if b"/home/" in blob or b"\\Users\\" in blob:
        raise SystemExit("local path still present in ONNX file")


class LifeStep(nn.Module):
    def __init__(self, agent: DragonflyAgent):
        super().__init__()
        self.agent = agent

    def forward(self, x0, state, W):
        return self.agent.forward_embeds(x0, state, W, write=True)


def collect_transitions(n_steps: int = 64) -> list[tuple[np.ndarray, tuple[float, float], float, int]]:
    """Real 2-frame transitions with novel OOD tokens, driven by a fixed random walk."""
    out = []
    rng = np.random.default_rng(7)
    for world in (DirectNovelWorld(101), SocialAvoidWorld(102)):
        for _ in range(n_steps // 2):
            seq, fb, st = world.encode_obs()
            act = int(rng.integers(4))
            out.append((seq, fb, st, act))
            world.step(act)
            if not world.alive:
                break
    return out


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/starter-v10b-k8-s0.pt")
    ap.add_argument("--out", default="web/model")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    agent, meta = DragonflyAgent.load_checkpoint(args.ckpt, device="cpu")
    agent.float().eval()
    cfg = agent.cfg
    orig_forward = Attention.forward
    Attention.forward = _attn_forward_explicit_gqa

    T, d, k = 166, cfg.d_model, cfg.concept_dim
    step = LifeStep(agent).eval()
    ex = (torch.zeros(2, T, d), torch.zeros(2, cfg.state_dim), torch.zeros(2, d, k))
    onnx_path = out / "dragonfly.onnx"
    torch.onnx.export(
        step,
        ex,
        str(onnx_path),
        input_names=["x0", "state", "W"],
        output_names=["logits", "W_next"],
        opset_version=18,
        dynamic_shapes={"x0": {0: torch.export.Dim("B")}, "state": {0: torch.export.Dim("B")}, "W": {0: torch.export.Dim("B")}},
        dynamo=True,
        external_data=False,
    )
    Attention.forward = orig_forward  # parity reference uses the original SDPA path
    _strip_metadata(onnx_path)

    emb = agent.base.tok_emb.weight.float().numpy()
    fbw = agent.fb_proj.weight.float().numpy()  # (d, fb_dim)
    fbb = agent.fb_proj.bias.float().numpy()
    blob = np.concatenate([emb.ravel(), fbw.ravel(), fbb.ravel()]).astype("<f4")
    (out / "embed.bin").write_bytes(blob.tobytes())
    (out / "embed.json").write_text(
        json.dumps(
            {
                "vocab": int(emb.shape[0]),
                "d_model": d,
                "concept_dim": k,
                "fb_dim": int(fbw.shape[1]),
                "seq_len": T,
                "layout": ["tok_emb[vocab,d]", "fb_w[d,fb_dim]", "fb_b[d]"],
                "source_ckpt": Path(args.ckpt).name,
            },
            indent=2,
        )
    )

    # Parity: PyTorch vs ONNX Runtime over a real carried-W rollout.
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    W_t = agent.init_W(1, "cpu")
    W_o = W_t.numpy().copy()
    max_dl, max_dw, agree, n = 0.0, 0.0, 0, 0
    for seq, fb, st, _ in collect_transitions():
        codes = torch.tensor(seq[None], dtype=torch.long)
        x0 = agent.embed_tokens(codes, r_phys=torch.tensor([fb], dtype=torch.float32), fb_pos=-2)
        s = torch.tensor([[st]], dtype=torch.float32)
        lt, W_t = agent.forward_embeds(x0, s, W_t, write=True)
        lo, W_o = sess.run(None, {"x0": x0.numpy(), "state": s.numpy(), "W": W_o})
        max_dl = max(max_dl, float(np.abs(lt.numpy() - lo).max()))
        max_dw = max(max_dw, float(np.abs(W_t.numpy() - W_o).max()))
        agree += int(lt.argmax().item() == int(lo.argmax()))
        n += 1
    size_mb = onnx_path.stat().st_size / 1e6
    print(f"onnx {size_mb:.1f} MB | steps={n} argmax_agree={agree}/{n} max|dlogit|={max_dl:.2e} max|dW|={max_dw:.2e}")


if __name__ == "__main__":
    main()
