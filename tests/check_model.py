"""Gates before any training (from independent review items). Run: python tests/check_model.py [--parity N]
1 causality      changing tokens after position p leaves logits < p bit-identical (T=1, T=2 with non-zero gates)
2 isolation      in a packed batch, segment A is unaffected by segment B; B matches B run alone (allclose)
3 identity       zero-init adapter: logits(T=2) == logits(T=1) exactly
4 parity         LingLoop adapter: per-item NLL on held-out items vs the engine's Q8_0 scores, T=1 and T=2 (optional)
5 gradients      one backward: forget/gain get gradient, base tensors unchanged after an optimizer step
"""
import argparse, json, os, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import LingLoop, Ctx, VOCAB  # noqa: E402

# optional engine-parity inputs: the public LingLoop adapter and a folder with items.jsonl + q8-T1/T2.jsonl engine scores
LINGLOOP = os.environ.get("LINGLOOP_ADAPTER", "")
GAP = Path(os.environ.get("LING_GAP_DIR", "data/eval"))
ok_all = True


def report(name, ok, msg):
    global ok_all
    ok_all &= ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {msg}", flush=True)


def perturb_adapter(m, scale=0.05):
    with torch.no_grad():
        for p in m.trainable():
            p.add_(torch.randn_like(p) * scale)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parity", type=int, default=40)
    ap.add_argument("--moe-kernel", choices=["ref", "fused"], default="ref")
    ap.add_argument("--loss-kernel", choices=["ref", "fused"], default="ref")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--experts", default=None)
    a = ap.parse_args()
    torch.manual_seed(0)
    t0 = time.time()
    m = LingLoop(arm="loop", experts=a.experts, moe_kernel=a.moe_kernel, deterministic=a.deterministic)
    print(f"loaded in {time.time() - t0:.0f}s, cuda {torch.cuda.memory_allocated() / 1e9:.2f} GB, "
          f"trainable {m.n_trainable():,}, moe={a.moe_kernel}, loss={a.loss_kernel}, det={a.deterministic}", flush=True)
    dev = "cuda"

    # 3 identity (zero-init)
    ids = torch.randint(0, 150000, (1, 300), device=dev)
    ctx = Ctx([300], dev)
    l1 = m.logits(ids, ctx, T=1)
    l2 = m.logits(ids, ctx, T=2)
    report("identity", torch.equal(l1, l2), f"max |T2-T1| = {(l2 - l1).abs().max().item():.3e}")

    # 1 causality, T=1 and T=2 with random gates.
    # Under --moe-kernel ref, uses MoE.batch_invariant=True; under --moe-kernel fused --deterministic,
    # runs the real fused K1+K2+K4 deterministic kernels (zero fallback to slow reference loop!).
    from model import MoE
    if a.moe_kernel == "ref":
        MoE.batch_invariant = True
    else:
        MoE.deterministic = True
    saved = {k: v.clone() for k, v in m.adapter_state().items()}
    perturb_adapter(m)
    for T in (1, 2):
        ids2 = ids.clone()
        ids2[0, 200:] = torch.randint(0, 150000, (100,), device=dev)
        la, lb = m.logits(ids, ctx, T=T), m.logits(ids2, ctx, T=T)
        pre = (la[0, :200] - lb[0, :200]).abs().max().item()
        post = (la[0, 200:] - lb[0, 200:]).abs().max().item()
        report(f"causality T={T}", pre == 0.0 and post > 0, f"prefix max diff {pre:.3e}, suffix {post:.3e}")
    l2p = m.logits(ids, ctx, T=2)
    report("gates active", (l2p - l1).abs().max().item() > 1e-3, f"perturbed adapter moves T=2 by "
           f"{(l2p - l1).abs().max().item():.3e}")

    # 2 isolation in a packed batch: changing either segment leaves the other bit-identical (same shapes)
    A, A2 = ids[:, :180], torch.randint(0, 150000, (1, 180), device=dev)
    B, B2 = torch.randint(0, 150000, (1, 150), device=dev), torch.randint(0, 150000, (1, 150), device=dev)
    cpk = Ctx([180, 150], dev)
    for T in (1, 2):
        p1 = m.logits(torch.cat([A, B], 1), cpk, T=T)
        dA = (p1[0, :180] - m.logits(torch.cat([A, B2], 1), cpk, T=T)[0, :180]).abs().max().item()
        dB = (p1[0, 180:] - m.logits(torch.cat([A2, B], 1), cpk, T=T)[0, 180:]).abs().max().item()
        report(f"isolation T={T}", dA == 0.0 and dB == 0.0, f"A moves when B changes {dA:.3e}; B moves when A changes {dB:.3e}")
    MoE.batch_invariant = False
    MoE.deterministic = a.deterministic
    with torch.no_grad():
        for k, v in saved.items():
            m._param_by_key(k).copy_(v.cuda())

    # 5 gradients + frozen base
    probe = [m.layers[5].attn.q_proj, m.layers[7].mlp.gu_q, m.lm_head, m.layers[21].post_norm]
    before = [t.float().sum().item() for t in probe]
    opt = torch.optim.AdamW(m.trainable(), lr=1e-3)
    ids3 = torch.randint(0, 150000, (1, 256), device=dev)
    c3 = Ctx([256], dev)
    h = m.hidden(ids3, c3, T=2, grad=True)
    if a.loss_kernel == "fused":
        from strata_kernels.loss import fused_lm_head_loss
        labels3 = torch.full((ids3.shape[1],), -100, dtype=torch.long, device=dev)
        labels3[:-1] = ids3[0, 1:]
        ce3, _ = fused_lm_head_loss(h[0], m.lm_head, labels3, deterministic=a.deterministic)
        loss = ce3 / (ids3.shape[1] - 1)
    else:
        loss = F.cross_entropy(F.linear(h[0, :-1], m.lm_head).float(), ids3[0, 1:])
    loss.backward()
    b0 = m.bridges[0]
    gn = {n: (p.grad.norm().item() if p.grad is not None else 0.0) for n, p in
          (("forget", b0.attn_ctrl.forget.weight), ("gain", b0.attn_ctrl.gain.weight), ("down", b0.attn_ctrl.down.weight),
           ("query", b0.msg_query), ("ffn.gain", b0.ffn_ctrl.gain.weight))}
    opt.step()
    after = [t.float().sum().item() for t in probe]
    report("gradients", gn["forget"] > 0 and gn["gain"] > 0 and gn["ffn.gain"] > 0,
           "grad norms " + ", ".join(f"{k} {v:.2e}" for k, v in gn.items()) + " (down/query are 0 at step 0 by design)")
    report("base frozen", before == after, "probe tensors unchanged after optimizer step")
    with torch.no_grad():
        for k, v in saved.items():
            m._param_by_key(k).copy_(v.cuda())

    # 4 parity vs the engine's Q8_0 scores (LingLoop adapter); optional
    if not (LINGLOOP and Path(LINGLOOP).exists() and (GAP / "q8-T1.jsonl").exists()):
        print("SKIP parity/packed: set LINGLOOP_ADAPTER and LING_GAP_DIR to run them", flush=True)
        print("ALL PASS" if ok_all else "SOME CHECKS FAILED", flush=True)
        return
    m.load_adapter(LINGLOOP)
    items = [json.loads(l) for l in open(GAP / "items.jsonl", encoding="utf-8")]
    step = max(1, len(items) // a.parity)
    items = items[::step][: a.parity]
    ref = {T: {json.loads(l)["id"]: json.loads(l) for l in open(GAP / f"q8-T{T}.jsonl", encoding="utf-8")} for T in (1, 2)}
    # packed vs alone on real chat items (different shapes -> rounding only): NLL must agree closely
    pk = items[:3]
    seqs = [it["pre"] + it["tgt"] for it in pk]
    cat = torch.tensor([sum(seqs, [])], device=dev)
    cp = Ctx([len(x) for x in seqs], dev)
    for T in (1, 2):
        lgp = m.logits(cat, cp, T=T)[0]
        off, dmax = 0, 0.0
        for it, sq in zip(pk, seqs):
            la = m.logits(torch.tensor([sq], device=dev), Ctx([len(sq)], dev), T=T)[0]
            tg = torch.tensor(it["tgt"], device=dev)
            P = len(it["pre"])
            nl = lambda lg: -F.log_softmax(lg[P - 1:-1], -1).gather(1, tg[:, None]).mean().item()
            dmax = max(dmax, abs(nl(lgp[off:off + len(sq)]) - nl(la)))
            off += len(sq)
        report(f"packed=alone T={T}", dmax < 0.01, f"max per-item NLL diff {dmax:.4f} nats/tok over 3 real items")
    for T in (1, 2):
        ours, theirs, n = 0.0, 0.0, 0
        worst = 0.0
        for it in items:
            seq = torch.tensor([it["pre"] + it["tgt"]], device=dev)
            c = Ctx([seq.shape[1]], dev)
            lg = m.logits(seq, c, T=T)[0]
            lp = F.log_softmax(lg[len(it["pre"]) - 1: -1], -1)
            tg = torch.tensor(it["tgt"], device=dev)
            nl = -lp.gather(1, tg[:, None])[:, 0]
            mask = torch.tensor([x is not None for x in it["tlp"]], device=dev)
            o = nl[mask].sum().item()
            r = ref[T][it["id"]]
            ours += o; theirs += r["nll_t"]; n += r["n_t"]
            worst = max(worst, abs(o - r["nll_t"]) / max(r["n_t"], 1))
        d = (ours - theirs) / n
        report(f"parity T={T}", abs(d) < 0.01, f"{len(items)} items: ours {ours / n:.4f} vs engine Q8_0 {theirs / n:.4f} "
               f"(diff {d:+.4f} nats/tok, worst item {worst:.4f})")
    print("ALL PASS" if ok_all else "SOME CHECKS FAILED", flush=True)


if __name__ == "__main__":
    main()
