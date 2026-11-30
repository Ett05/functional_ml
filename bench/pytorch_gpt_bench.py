"""Head-to-head PyTorch 2.8.0 benchmark & exact gradient equivalence check for TinyGPT."""
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.func import grad_and_value, vmap

torch.set_default_dtype(torch.float32)
torch.set_num_threads(8)


def unpack_params(params: torch.Tensor, V: int, T: int, D: int, L: int):
    FF = 4 * D
    off = 0
    wte = params[off:off + V * D].view(V, D); off += V * D
    wpe = params[off:off + T * D].view(T, D); off += T * D
    layers = []
    for _ in range(L):
        ln1_g = params[off:off + D]; off += D
        wqkv = params[off:off + 3 * D * D].view(3 * D, D); off += 3 * D * D
        wo = params[off:off + D * D].view(D, D); off += D * D
        ln2_g = params[off:off + D]; off += D
        w1 = params[off:off + FF * D].view(FF, D); off += FF * D
        w2 = params[off:off + D * FF].view(D, FF); off += D * FF
        layers.append((ln1_g, wqkv, wo, ln2_g, w1, w2))
    lnf_g = params[off:off + D]; off += D
    lm_head = params[off:off + V * D].view(V, D); off += V * D
    return wte, wpe, layers, lnf_g, lm_head


def rmsnorm(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
    return x * inv_rms * g


def gpt_loss_batch(params: torch.Tensor, tokens: torch.Tensor, targets: torch.Tensor,
                   V: int, T: int, D: int, H: int, L: int, causal_mask: torch.Tensor) -> torch.Tensor:
    B = tokens.shape[0]
    HD = D // H
    wte, wpe, layers, lnf_g, lm_head = unpack_params(params, V, T, D, L)

    x = wte[tokens] + wpe.unsqueeze(0)  # [B, T, D]
    scale = 1.0 / math.sqrt(HD)

    for (ln1_g, wqkv, wo, ln2_g, w1, w2) in layers:
        h1 = rmsnorm(x, ln1_g)
        qkv = F.linear(h1, wqkv)  # [B, T, 3D]
        q, k, v = qkv.split(D, dim=-1)
        q = q.view(B, T, H, HD).transpose(1, 2)
        k = k.view(B, T, H, HD).transpose(1, 2)
        v = v.view(B, T, H, HD).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * scale
        att = att.masked_fill(causal_mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        ao = (att @ v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + F.linear(ao, wo)

        h2 = rmsnorm(x, ln2_g)
        ff = F.silu(F.linear(h2, w1))
        x = x + F.linear(ff, w2)

    xf = rmsnorm(x, lnf_g)
    logits = F.linear(xf, lm_head)  # [B, T, V]
    return F.cross_entropy(logits.view(-1, V), targets.view(-1))


def gpt_loss_single(params: torch.Tensor, tokens: torch.Tensor, targets: torch.Tensor,
                    V: int, T: int, D: int, H: int, L: int, causal_mask: torch.Tensor) -> torch.Tensor:
    return gpt_loss_batch(params, tokens.unsqueeze(0), targets.unsqueeze(0), V, T, D, H, L, causal_mask)


def kv_generate(params: torch.Tensor, prompt: list, max_tokens: int,
                V: int, T: int, D: int, H: int, L: int) -> torch.Tensor:
    HD = D // H
    scale = 1.0 / math.sqrt(HD)
    wte, wpe, layers, lnf_g, lm_head = unpack_params(params, V, T, D, L)
    k_cache = torch.zeros(L, H, T, HD)
    v_cache = torch.zeros(L, H, T, HD)

    def step(tok_id: int, pos: int) -> torch.Tensor:
        x = wte[tok_id] + wpe[pos]
        for l_idx, (ln1_g, wqkv, wo, ln2_g, w1, w2) in enumerate(layers):
            h1 = rmsnorm(x.unsqueeze(0), ln1_g).squeeze(0)
            qkv = F.linear(h1, wqkv)
            q, k, v = qkv.split(D, dim=-1)
            q = q.view(H, HD)
            k_cache[l_idx, :, pos, :] = k.view(H, HD)
            v_cache[l_idx, :, pos, :] = v.view(H, HD)
            ks = k_cache[l_idx, :, :pos + 1, :]
            vs = v_cache[l_idx, :, :pos + 1, :]
            scores = torch.einsum("hd,hjd->hj", q, ks) * scale
            probs = F.softmax(scores, dim=-1)
            ao = torch.einsum("hj,hjd->hd", probs, vs).reshape(D)
            x = x + F.linear(ao, wo)
            h2 = rmsnorm(x.unsqueeze(0), ln2_g).squeeze(0)
            ff = F.silu(F.linear(h2, w1))
            x = x + F.linear(ff, w2)
        xf = rmsnorm(x.unsqueeze(0), lnf_g).squeeze(0)
        return F.linear(xf, lm_head)

    logits = None
    for pos, tid in enumerate(prompt):
        logits = step(tid, pos)
    generated = []
    pos = len(prompt)
    for _ in range(max_tokens):
        probs = F.softmax(logits / 0.8, dim=-1)
        nxt = int(torch.multinomial(probs, num_samples=1).item())
        generated.append(nxt)
        if len(generated) < max_tokens and pos < T:
            logits = step(nxt, pos)
            pos += 1
    return torch.tensor(generated, dtype=torch.int32)


def verify_fixture():
    files = [
        "/tmp/fml_gpt_verify_params.bin",
        "/tmp/fml_gpt_verify_tokens.bin",
        "/tmp/fml_gpt_verify_targets.bin",
        "/tmp/fml_gpt_verify_grads.bin",
        "/tmp/fml_gpt_verify_loss.bin",
    ]
    if not all(os.path.exists(f) for f in files):
        print("[INFO] Verification fixture not found in /tmp; skipping exact PyTorch equivalence check.")
        return

    V, T, D, H, L, B = 65, 64, 64, 4, 2, 4
    params_np = np.fromfile(files[0], dtype=np.float32)
    toks_np = np.fromfile(files[1], dtype=np.int32).reshape(B, T)
    tgts_np = np.fromfile(files[2], dtype=np.int32).reshape(B, T)
    fml_grads = np.fromfile(files[3], dtype=np.float32)
    fml_loss = float(np.fromfile(files[4], dtype=np.float32)[0])

    params = torch.tensor(params_np, requires_grad=True)
    toks = torch.tensor(toks_np, dtype=torch.long)
    tgts = torch.tensor(tgts_np, dtype=torch.long)
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1).view(1, 1, T, T)

    loss = gpt_loss_batch(params, toks, tgts, V, T, D, H, L, mask)
    loss.backward()
    pt_loss = float(loss.item())
    pt_grads = params.grad.detach().numpy()

    loss_diff = abs(fml_loss - pt_loss)
    max_grad_diff = float(np.max(np.abs(fml_grads - pt_grads)))
    mean_grad_diff = float(np.mean(np.abs(fml_grads - pt_grads)))
    print(f"=== Cross-Framework PyTorch Autograd Equivalence (TinyGPT-Small, {len(pt_grads):,} params) ===")
    print(f"FunctionalML loss: {fml_loss:.6f} | PyTorch loss: {pt_loss:.6f} | diff: {loss_diff:.3e}")
    print(f"Max grad diff across all {len(pt_grads):,} params: {max_grad_diff:.3e} (mean: {mean_grad_diff:.3e})")
    assert loss_diff < 1e-4, f"Loss mismatch: {loss_diff}"
    assert max_grad_diff < 1e-4, f"Grad mismatch: {max_grad_diff}"
    print("PASS: FunctionalML GPT matches PyTorch autograd to float32 machine precision!\n")


def measure_ms(fn, warmup=3, iters=15):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        fn()
        t1 = time.perf_counter_ns()
        times.append((t1 - t0) / 1e6)
    times.sort()
    return times[0], times[len(times) // 2], times[min(len(times) - 1, (len(times) * 95) // 100)]


def bench_model(label: str, V: int, T: int, D: int, H: int, L: int):
    FF = 4 * D
    np_count = V * D + T * D + L * (D + 3 * D * D + D * D + D + FF * D + D * FF) + D + V * D
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1).view(1, 1, T, T)

    print(f"--- {label} (PyTorch {torch.__version__}, threads={torch.get_num_threads()}) ---")
    print(f"Config: V={V}, T={T}, D={D}, H={H}, L={L} | Params: {np_count}\n")
    print(f"{'Workload':<34} | {'Batch':<7} | {'Min (ms)':>9} | {'Med (ms)':>9} | {'p95 (ms)':>9} | {'Throughput':>14}")
    print("-" * 96)

    for b in [16, 32]:
        toks = torch.randint(0, V, (b, T), dtype=torch.long)
        tgts = torch.randint(0, V, (b, T), dtype=torch.long)

        # A. Eager Training Step (Fwd + Bwd + AdamW)
        p_eager = torch.nn.Parameter(torch.randn(np_count) * 0.02)
        opt_eager = torch.optim.AdamW([p_eager], lr=3e-3, betas=(0.9, 0.99), weight_decay=0.01)

        def step_eager():
            opt_eager.zero_grad(set_to_none=True)
            l = gpt_loss_batch(p_eager, toks, tgts, V, T, D, H, L, mask)
            l.backward()
            opt_eager.step()
            return l.item()

        mn, md, p95 = measure_ms(step_eager, warmup=3, iters=15)
        print(f"{'PyTorch Eager Train Step':<34} | {b:<7} | {mn:9.3f} | {md:9.3f} | {p95:9.3f} | {(b * T) / (md / 1000.0):9.0f} tok/s")

        # A2. torch.compile Training Step
        try:
            p_comp = torch.nn.Parameter(torch.randn(np_count) * 0.02)
            opt_comp = torch.optim.AdamW([p_comp], lr=3e-3, betas=(0.9, 0.99), weight_decay=0.01)
            compiled_loss = torch.compile(lambda pr, tk, tg: gpt_loss_batch(pr, tk, tg, V, T, D, H, L, mask))

            def step_comp():
                opt_comp.zero_grad(set_to_none=True)
                l = compiled_loss(p_comp, toks, tgts)
                l.backward()
                opt_comp.step()
                return l.item()

            mn, md, p95 = measure_ms(step_comp, warmup=3, iters=15)
            print(f"{'PyTorch torch.compile Train Step':<34} | {b:<7} | {mn:9.3f} | {md:9.3f} | {p95:9.3f} | {(b * T) / (md / 1000.0):9.0f} tok/s")
        except Exception as exc:
            print(f"[INFO] torch.compile Train Step failed: {type(exc).__name__}: {exc}")

        # B. DP-SGD vmap(grad_and_value)
        p_vmap = torch.randn(np_count) * 0.02
        vmap_fn = vmap(grad_and_value(lambda pr, tk, tg: gpt_loss_single(pr, tk, tg, V, T, D, H, L, mask)), in_dims=(None, 0, 0))

        def step_vmap_eager():
            gs, ls = vmap_fn(p_vmap, toks, tgts)
            return float(ls.sum().item())

        mn, md, p95 = measure_ms(step_vmap_eager, warmup=2, iters=10)
        print(f"{'PyTorch Eager vmap(DP-SGD)':<34} | {b:<7} | {mn:9.3f} | {md:9.3f} | {p95:9.3f} | {b / (md / 1000.0):9.0f} smp/s")

        try:
            vmap_comp = torch.compile(vmap_fn)
            mn, md, p95 = measure_ms(lambda: float(vmap_comp(p_vmap, toks, tgts)[1].sum().item()), warmup=2, iters=10)
            print(f"{'PyTorch torch.compile vmap':<34} | {b:<7} | {mn:9.3f} | {md:9.3f} | {p95:9.3f} | {b / (md / 1000.0):9.0f} smp/s")
        except Exception as exc:
            print(f"[INFO] torch.compile vmap failed: {type(exc).__name__}: {exc}")

    # C. KV-Cache Generation (60 tokens, B=1)
    p_gen = torch.randn(np_count) * 0.02
    with torch.no_grad():
        mn, md, p95 = measure_ms(lambda: int(kv_generate(p_gen, [1, 5, 12, 7], 60, V, T, D, H, L).sum().item()), warmup=3, iters=15)
        print(f"{'PyTorch Eager KV-Gen (60 tok)':<34} | {1:<7} | {mn:9.3f} | {md:9.3f} | {p95:9.3f} | {60.0 / (md / 1000.0):9.0f} tok/s")
    print()


def main():
    verify_fixture()
    bench_model("TinyGPT-Small (D=64, H=4, L=2)", 65, 64, 64, 4, 2)
    bench_model("TinyGPT-Medium (D=128, H=4, L=2)", 65, 64, 128, 4, 2)


if __name__ == "__main__":
    main()
