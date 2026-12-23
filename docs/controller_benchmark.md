# Single-laptop TWIST benchmark

CPU remains the single-environment default. On the i7-11600H and RTX 3050 Laptop
GPU under WSL, a full headless 20 ms control interval averaged 2.284 ms on CPU
and 2.588 ms with CUDA inference. This yielded 438 and 386 intervals/s,
respectively (8.76× and 7.73× simulated real time).

| Operation, microseconds | CPU mean / median / P95 | CUDA mean / median / P95 |
|---|---:|---:|
| Forward, batch 1 | 155 / 145 / 208 | 284 / 254 / 506 |
| Forward, batch 4 | 260 / 244 / 357 | 253 / 245 / 305 |
| Forward, batch 16 | 539 / 529 / 618 | 277 / 270 / 332 |
| Single observation to validated CPU action | 181 / 170 / 228 | 355 / 347 / 404 |
| Pageable host to device, one observation | — | 39 / 31 / 72 |
| Observation construction | 35 / 32 / 53 | 33 / 33 / 37 |
| PD, one tick | 7.2 / 7.1 / 7.4 | 8.0 / 7.2 / 12.2 |
| MuJoCo step, one tick | 77 / 72 / 101 | 78 / 73 / 101 |
| Complete standing control interval | 2284 / 2230 / 2634 | 2588 / 2482 / 3295 |

Each device ran in a fresh process with one PyTorch intra-op thread, Python
3.12.16, PyTorch 2.6.0+cu126 and MuJoCo 3.3.7. Each stage had 50 warm-ups and
300 timed iterations. The physics row times 6,000 individual MuJoCo steps in a
controlled standing rollout, equivalent to 12,970 and 12,811 physics ticks/s
in isolation. Physics, observations and PD always execute on CPU. The complete
interval includes inference transfers, state updates, saturation counting,
20 PD calculations, 20 physics steps and finite-state checks. It uses the
standing reference with rendering, motion sampling and sleeps disabled.

Resident-input forwards include dispatch and, on CUDA, device synchronization.
Transfers use ordinary NumPy-backed host memory. Round trip includes conversion,
both transfers and the finite-action check. Batch 16 amortizes forward time to
34 µs per robot on CPU and 17 µs on CUDA. This supports experimenting with a
shared batched policy when multiple observations are ready together. Parallel
simulation, scheduling and batched transfer costs need their own end-to-end run.

Process high-water RSS was 893 MiB (CPU) and 1,232 MiB (CUDA), including runtime,
weights, XML/meshes and simulator setup. Peak PyTorch CUDA tensor allocation was
13.5 MiB. RSS and tensor allocation measure different resources. These single-session
latencies depend on laptop clock speeds, thermal state and host load.

```bash
.venv-twist/bin/python -m twist_baseline.benchmark --device cpu --warmup 50 --iterations 300
.venv-twist/bin/python -m twist_baseline.benchmark --device cuda --warmup 50 --iterations 300
```

Full precision results are in the [CPU record](validation/phase2-benchmark-cpu.json)
and [CUDA record](validation/phase2-benchmark-cuda.json).
