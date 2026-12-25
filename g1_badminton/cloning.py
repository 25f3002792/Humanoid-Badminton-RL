"""Feed-level behaviour cloning for the stationary forehand."""
import json
import time

import numpy as np
import torch
from torch import nn

from .demonstrations import verify
from .reference import BOUNDS, Forehand
from .shuttle import Feed

LOW, HIGH = np.array(list(BOUNDS.values())).T
FEATURES = ("time_s", "x", "y", "z", "vx", "vy", "vz")


def features(feed):
    return np.array([feed.release, *feed.position, *feed.velocity], dtype=np.float32)


def action_vector(action):
    return np.array([getattr(action, k) for k in BOUNDS])


def encode(action):
    return (2*(action_vector(action)-LOW)/(HIGH-LOW)-1).astype(np.float32)


def decode(values):
    return Forehand(*np.clip(LOW + (np.asarray(values, dtype=float)+1)*.5*(HIGH-LOW), LOW, HIGH))


def rank(row):
    o = row["outcome"]
    return (o["landing_error_m"], -o["clearance_m"], o["saturation_fraction"],
            o["recovery_xy_excursion_m"], row["method"], row["attempt"])


def select(rows):
    feeds, best = {}, {}
    for row in rows:
        key, obs = row["feed_id"], row["observation"]
        feed = Feed(obs["time_s"], tuple(obs["position"]), tuple(obs["velocity"]))
        if feeds.setdefault(key, feed) != feed:
            raise ValueError("Inconsistent feed")
        if row["success"] and (key not in best or rank(row) < rank(best[key])):
            best[key] = row
    return dict(sorted(feeds.items())), {k: Forehand(**r["action"]) for k, r in best.items()}


def dataset(path):
    verify(path)
    def read(split):
        for label in ("success", "failure"):
            with (path/f"{split}_{label}.jsonl").open() as stream:
                yield from map(json.loads, stream)
    train, train_y = select(read("train"))
    valid, valid_y = select(read("validation"))
    if set(train.values()) & set(valid.values()) or train.keys() & valid.keys():
        raise ValueError("Scenario leakage")
    if not train_y or not valid_y:
        raise ValueError("Both splits need successful feeds for supervised validation")
    return train, train_y, valid, valid_y


def matrices(feeds, labels):
    keys = sorted(labels)
    return np.stack([features(feeds[k]) for k in keys]), np.stack([encode(labels[k]) for k in keys])


def network():
    return nn.Sequential(nn.Linear(len(FEATURES), 32), nn.ReLU(), nn.Linear(32, 32),
                         nn.ReLU(), nn.Linear(32, 4), nn.Tanh())


def nearest(x, train_x, train_y, scale):
    return train_y[np.argmin(np.sum(((train_x-x)/scale)**2, axis=1))]


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def save(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def train(directory, device, data, settings, resume=False):
    """Full batches stay on device. Resume at the last saved validation check."""
    directory.mkdir(parents=True, exist_ok=resume)
    x, y, vx, vy = data
    mean = x.mean(axis=0)
    scale = x.std(axis=0).clip(min=1e-6)
    torch.manual_seed(settings["seed"])
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = network().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"], foreach=False)
    tx, ty, val_x, val_y = [torch.as_tensor(a, device=device) for a in
                           ((x-mean)/scale, y, (vx-mean)/scale, vy)]
    state = dict(settings=settings, device=device, epoch=0, best_epoch=0, best_loss=float("inf"),
                 training_s=0., history=[], mean=torch.from_numpy(mean), scale=torch.from_numpy(scale))
    last = directory/"last.pt"
    if resume and last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["settings"] != settings or state["device"] != device:
            raise ValueError("Resume configuration mismatch")
        model.load_state_dict(state.pop("model"))
        optimizer.load_state_dict(state.pop("optimizer"))
    loss = nn.MSELoss()
    while (state["epoch"] < settings["epochs"] and
           state["epoch"]-state["best_epoch"] < settings["patience"]):
        sync(device)
        start = time.perf_counter()
        model.train()
        steps = min(5, settings["epochs"]-state["epoch"], settings["patience"]-(state["epoch"]-state["best_epoch"]))
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            train_loss = loss(model(tx), ty)
            train_loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            value = loss(model(val_x), val_y).item()
        if not np.isfinite(value):
            raise ValueError("Nonfinite validation error")
        state["training_s"] += time.perf_counter()-start
        state["epoch"] += steps
        state["history"].append([state["epoch"], train_loss.item(), value])
        if value < state["best_loss"]:
            state.update(best_loss=value, best_epoch=state["epoch"],
                         best={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        save(last, dict(state, model=model.state_dict(), optimizer=optimizer.state_dict()))
    model.load_state_dict(state["best"])
    model.eval()
    save(directory/"best.pt", {k: state[k] for k in ("best", "mean", "scale", "settings", "best_epoch")})
    metrics = {k: state[k] for k in ("epoch", "best_epoch", "best_loss", "training_s", "history")}
    metrics["hardware"] = torch.cuda.get_device_name() if device == "cuda" else "CPU"
    metrics["latency_us"] = benchmark(model, device, x, mean, scale)
    metrics["peak_allocated_bytes"] = torch.cuda.max_memory_allocated() if device == "cuda" else 0
    metrics["peak_reserved_bytes"] = torch.cuda.max_memory_reserved() if device == "cuda" else 0
    (directory/"metrics.json").write_text(json.dumps(metrics, indent=2)+"\n")
    return model, mean, scale


@torch.inference_mode()
def predict(model, device, x, mean, scale):
    return model(torch.as_tensor((x-mean)/scale, device=device)).cpu().numpy()


def benchmark(model, device, x, mean, scale):
    results = {}
    for batch in (1, 32, 128):
        values = x[np.arange(batch) % len(x)]
        for _ in range(10):
            predict(model, device, values, mean, scale)
        times = []
        for _ in range(100):
            start = time.perf_counter()
            predict(model, device, values, mean, scale)
            times.append((time.perf_counter()-start)*1e6)
        results[batch] = dict(median=float(np.median(times)), p95=float(np.percentile(times, 95)),
                              median_per_item=float(np.median(times)/batch))
    return results
