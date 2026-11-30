"""Head-to-head PyTorch benchmark for vmap(grad_and_value) on 2-layer and 3-layer MLPs."""
import time
import torch
import torch.nn.functional as F
from torch.func import vmap, grad_and_value

torch.set_default_dtype(torch.float64)

IN_DIM = 16
H1_DIM = 64
H2_DIM = 32
OUT_DIM = 4
BATCH_SIZES = [64, 256, 1024, 4096]


def single_sample_loss_2l(params: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    l1_w_end = H1_DIM * IN_DIM
    l1_b_end = l1_w_end + H1_DIM
    l2_w_end = l1_b_end + OUT_DIM * H1_DIM

    w1 = params[:l1_w_end].view(H1_DIM, IN_DIM)
    b1 = params[l1_w_end:l1_b_end]
    w2 = params[l1_b_end:l2_w_end].view(OUT_DIM, H1_DIM)
    b2 = params[l2_w_end:]

    h = F.relu(w1 @ x + b1)
    pred = torch.sigmoid(w2 @ h + b2)
    return torch.mean((pred - y) ** 2)


def single_sample_loss_3l(params: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    l1_w_end = H1_DIM * IN_DIM
    l1_b_end = l1_w_end + H1_DIM
    l2_w_end = l1_b_end + H2_DIM * H1_DIM
    l2_b_end = l2_w_end + H2_DIM
    l3_w_end = l2_b_end + OUT_DIM * H2_DIM

    w1 = params[:l1_w_end].view(H1_DIM, IN_DIM)
    b1 = params[l1_w_end:l1_b_end]
    w2 = params[l1_b_end:l2_w_end].view(H2_DIM, H1_DIM)
    b2 = params[l2_w_end:l2_b_end]
    w3 = params[l2_b_end:l3_w_end].view(OUT_DIM, H2_DIM)
    b3 = params[l3_w_end:]

    h1 = F.relu(w1 @ x + b1)
    h2 = torch.tanh(w2 @ h1 + b2)
    pred = torch.sigmoid(w3 @ h2 + b3)
    return torch.mean((pred - y) ** 2)


vmap_vg_2l = vmap(grad_and_value(single_sample_loss_2l), in_dims=(None, 0, 0))
vmap_vg_3l = vmap(grad_and_value(single_sample_loss_3l), in_dims=(None, 0, 0))


def bench(fn, params, xs, ys, warmup=5, iters=25):
    for _ in range(warmup):
        grads, losses = fn(params, xs, ys)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        grads, losses = fn(params, xs, ys)
        _ = losses.sum().item()
        t1 = time.perf_counter_ns()
        times.append((t1 - t0) / 1000.0)
    times.sort()
    return times[0], times[len(times) // 2], times[min(len(times) - 1, (len(times) * 95) // 100)]


def print_header():
    print(f"{'Batch':<8} | {'Backend':<28} | {'Min (us)':>11} | {'Med (us)':>11} | {'p95 (us)':>11} | {'Samples/sec':>12}")
    print("-" * 94)


def run_suite(label, fn_eager, params, xs_by_b, ys_by_b):
    print(f"\n--- {label} (threads={torch.get_num_threads()}) ---")
    print_header()
    for b in BATCH_SIZES:
        mn, md, p95 = bench(fn_eager, params, xs_by_b[b], ys_by_b[b])
        print(f"{b:<8} | {'PyTorch eager (' + str(torch.get_num_threads()) + 'T)':<28} | {mn:11.1f} | {md:11.1f} | {p95:11.1f} | {b / (md / 1e6):12.0f}")

    try:
        fn_compiled = torch.compile(fn_eager)
        # Warmup compilation once per batch shape
        for b in BATCH_SIZES:
            mn, md, p95 = bench(fn_compiled, params, xs_by_b[b], ys_by_b[b], warmup=3, iters=25)
            print(f"{b:<8} | {'PyTorch torch.compile (' + str(torch.get_num_threads()) + 'T)':<28} | {mn:11.1f} | {md:11.1f} | {p95:11.1f} | {b / (md / 1e6):12.0f}")
    except Exception as exc:
        print(f"[INFO] torch.compile unavailable/failed on {label}: {type(exc).__name__}: {exc}")


def main():
    num_p_2l = H1_DIM * IN_DIM + H1_DIM + OUT_DIM * H1_DIM + OUT_DIM
    num_p_3l = H1_DIM * IN_DIM + H1_DIM + H2_DIM * H1_DIM + H2_DIM + OUT_DIM * H2_DIM + OUT_DIM
    params_2l = torch.randn(num_p_2l) * 0.5
    params_3l = torch.randn(num_p_3l) * 0.35

    xs_by_b = {b: torch.randn(b, IN_DIM) for b in BATCH_SIZES}
    ys_by_b = {b: torch.rand(b, OUT_DIM) for b in BATCH_SIZES}

    print(f"PyTorch {torch.__version__} | dtype=float64")

    # Default 4T baseline on 2-layer MLP
    print(f"\n--- 2-Layer MLP (16 -> 64 -> 4) Default Threads ({torch.get_num_threads()}T) ---")
    print_header()
    for b in BATCH_SIZES:
        mn, md, p95 = bench(vmap_vg_2l, params_2l, xs_by_b[b], ys_by_b[b])
        print(f"{b:<8} | {'PyTorch eager (4T)':<28} | {mn:11.1f} | {md:11.1f} | {p95:11.1f} | {b / (md / 1e6):12.0f}")

    # Matched 8T comparisons
    torch.set_num_threads(8)
    run_suite("2-Layer MLP (16 -> 64 -> 4)", vmap_vg_2l, params_2l, xs_by_b, ys_by_b)
    run_suite("3-Layer MLP (16 -> 64 -> 32 -> 4)", vmap_vg_3l, params_3l, xs_by_b, ys_by_b)


if __name__ == "__main__":
    main()
