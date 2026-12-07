"""Federated training: clients train locally, the server averages their weights (FedAvg).

Only the trainable weights travel between a client and the server; the preference data never
leaves the client. With DP on, each client's update is already clipped and noised before it is sent.
All clients are simulated in one process, one after another, sharing one model object to save memory.
"""
from .evaluation import evaluate
from .privacy import train_dp
from .training import train_plain


def trainable_state(model):
    """The weights a client sends to the server: trainable parameters only, on CPU."""
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def fedavg(updates):
    """updates: list of (state_dict, n_pairs). Returns the average weighted by n_pairs."""
    total = sum(n for _, n in updates)
    return {k: sum(state[k].float() * (n / total) for state, n in updates) for k in updates[0][0]}


class Client:
    def __init__(self, client_id, data):
        self.id, self.data = client_id, data

    def local_update(self, model, global_state, cfg, rnd, sigma=None, tag="fed"):
        """Start from the global weights, train on local data, return (update, n_pairs, log)."""
        model.load_state_dict(global_state)
        seed = cfg["seed"] + 1000 * rnd + self.id
        desc = f"{tag} r{rnd} c{self.id}"
        if sigma is None:
            loss = train_plain(model, self.data, cfg, cfg["local_epochs"], seed, desc)
            log = {}
        else:
            loss, steps, skipped = train_dp(model, self.data, cfg, sigma, seed, desc)
            log = {"steps": steps, "skipped_pairs": skipped}
        return trainable_state(model), len(self.data), {"round": rnd, "client": self.id,
                                                        "train_loss": round(loss, 4), **log}


class Server:
    def __init__(self, init_state):
        self.global_state = {k: v.clone() for k, v in init_state.items()}

    def aggregate(self, updates):
        self.global_state = {**self.global_state, **fedavg(updates)}
        return self.global_state


def run_federated(model, init_state, client_data, val, cfg, sigma=None, tag="federated", log=print):
    """Run all rounds. Returns (final global state, per-round validation curve, per-client log)."""
    server = Server(init_state)
    clients = [Client(i + 1, d) for i, d in enumerate(client_data)]
    curve, client_log = [], []
    for rnd in range(1, cfg["rounds"] + 1):
        updates = []
        for c in clients:
            state, n, entry = c.local_update(model, server.global_state, cfg, rnd, sigma, tag)
            updates.append((state, n))
            client_log.append(entry)
            log(f"  [{tag}] round {rnd} client {c.id}: local loss {entry['train_loss']:.4f}")
        model.load_state_dict(server.aggregate(updates))
        v = evaluate(model, val)
        mean_loss = sum(e["train_loss"] for e in client_log[-len(clients):]) / len(clients)
        curve.append({"step": rnd, "train_loss": round(mean_loss, 4), "val_accuracy": v["accuracy"]})
        log(f"[{tag}] round {rnd} after FedAvg: val acc {v['accuracy'] * 100:.1f}%")
    return server.global_state, curve, client_log
