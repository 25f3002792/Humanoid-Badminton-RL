"""Validate Phase 5D.1C.2 and clone one six-action expert per solved feed."""
import json

import numpy as np
import torch
from torch import nn

from .cloning import features
from .demonstrations import successful
from .env import decode_action
from .warp_search import panel, rank

# feeds, solved feeds, successful candidates
DEV1024 = {"train": (819, 530, 39275), "validation": (205, 118, 8466)}


def records(path):
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Invalid record in {path}")
            yield row


def finite(value):
    if isinstance(value, dict):
        return all(finite(item) for item in value.values())
    if isinstance(value, list):
        return all(finite(item) for item in value)
    return not isinstance(value, float) or np.isfinite(value)


def validate(directory):
    """Keep only the winning rows and one attempt bitmap per launch."""
    config = json.loads((directory/"config.json").read_text())
    if config["feeds"] != 1024 or config["stages"] != [64, 32, 32] or config["mode"] != "hybrid":
        raise ValueError("Expected dev1024 hybrid search")
    return read_panel(directory, dict(panel(config["seed"], 1024)), 128, DEV1024)


def read_panel(directory, launches, budget, counts):
    feeds = {split: {} for split in counts}
    labels = {split: {} for split in counts}
    successes = dict.fromkeys(counts, 0)
    seen = {}
    observations = {}
    for row in records(directory/"feeds.jsonl"):
        key, split = row["feed_id"], row["split"]
        feed = launches.get(key)
        obs = row["observation"]
        if (key in seen or split not in feeds or not key.startswith(split+"-") or feed is None
                or obs != [feed.release, *feed.position, *feed.velocity]
                or row["budget"] != budget or not finite(row)):
            raise ValueError(f"Invalid or duplicate feed {key}")
        feeds[split][key] = feed
        observations[key] = obs
        seen[key] = bytearray(budget)
    if set(seen) != launches.keys() or len(set(launches.values())) != len(seen):
        raise ValueError("Missing or overlapping feeds")

    best = {}
    for row in records(directory/"candidates.jsonl"):
        key, split, attempt = row["feed_id"], row["split"], row["attempt"]
        if (key not in feeds.get(split, {}) or row["observation"] != observations[key]
                or row["method"] != "hybrid" or type(attempt) is not int or not 0 <= attempt < budget):
            raise ValueError(f"Invalid candidate identity or split for {key}")
        if seen[key][attempt]:
            raise ValueError(f"Duplicate candidate {key}/{attempt}")
        seen[key][attempt] = 1
        decode_action(row["action"])
        outcome = row["outcome"]
        if (not finite(row) or not outcome["valid"] or not outcome["finite"] or outcome["truncated"]
                or type(row["reward"]) not in (int, float)
                or row["success"] is not successful(outcome)):
            raise ValueError(f"Invalid candidate outcome for {key}/{attempt}")
        if row["success"]:
            if not outcome["contact"] or outcome["fall"] or outcome["landing_error_m"] is None:
                raise ValueError(f"Invalid success for {key}/{attempt}")
            successes[split] += 1
            if key not in best or rank(row) > rank(best[key]):
                best[key] = row
    if any(0 in attempts for attempts in seen.values()):
        raise ValueError("Missing candidates")
    for row in records(directory/"experts.jsonl"):
        key = row["feed_id"]
        if best.pop(key, None) != row:
            raise ValueError(f"Invalid, duplicate or lower-ranked expert for {key}")
        labels[row["split"]][key] = row["action"]
    if best:
        raise ValueError("Missing experts")
    for split, expected in counts.items():
        if (len(feeds[split]), len(labels[split]), successes[split]) != expected:
            raise ValueError(f"Count mismatch for {split}")
    return feeds, labels


def supervised(feeds, labels):
    keys = sorted(labels)
    return (np.stack([features(feeds[key]) for key in keys]),
            np.array([labels[key] for key in keys], dtype=np.float32))


def network(hidden=(64, 64)):
    layers = []
    width = 7
    for size in hidden:
        layers.extend([nn.Linear(width, size), nn.SiLU()])
        width = size
    return nn.Sequential(*layers, nn.Linear(width, 6), nn.Tanh())


def train(directory, device, data, settings):
    from time import perf_counter
    from .cloning import save, sync

    directory.mkdir()
    x, y, vx, vy = data
    mean = x.mean(axis=0)
    scale = x.std(axis=0).clip(min=1e-6)
    # Initialize and shuffle on CPU, independent of the accelerator RNG.
    torch.manual_seed(settings["seed"])
    generator = torch.Generator().manual_seed(settings["seed"])
    model = network(settings["hidden"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"],
                                  weight_decay=settings["weight_decay"], foreach=False)
    tx, ty, valid_x, valid_y = [torch.as_tensor(a, device=device) for a in
                                ((x-mean)/scale, y, (vx-mean)/scale, vy)]
    mse = nn.MSELoss()
    history = []
    best_loss = float("inf")
    best_epoch = 0
    sync(device)
    start = perf_counter()
    for epoch in range(1, settings["epochs"]+1):
        model.train()
        indices = torch.randperm(len(tx), generator=generator).to(device)
        total = tx.new_zeros(())
        for batch in indices.split(settings["batch"]):
            optimizer.zero_grad(set_to_none=True)
            loss = mse(model(tx[batch]), ty[batch])
            loss.backward()
            optimizer.step()
            total += loss.detach()*len(batch)
        model.eval()
        with torch.no_grad():
            value = mse(model(valid_x), valid_y).item()
        training = total.item()/len(tx)
        if not np.isfinite([value, training]).all():
            raise ValueError("Nonfinite cloning loss")
        history.append(dict(epoch=epoch, train_mse=training, validation_mse=value))
        if value < best_loss:
            best_loss, best_epoch = value, epoch
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch-best_epoch >= settings["patience"]:
            break
    metrics = dict(training_s=perf_counter()-start, best_epoch=best_epoch, best_loss=best_loss,
                   hardware=torch.cuda.get_device_name() if device == "cuda" else "CPU")
    model.load_state_dict(best)
    save(directory/"best.pt", dict(best=best, mean=torch.from_numpy(mean), scale=torch.from_numpy(scale),
                                   settings=settings, device=device, **metrics))
    (directory/"metrics.json").write_text(json.dumps(dict(**metrics, history=history), indent=2)+"\n")
    return (model, mean, scale), metrics
