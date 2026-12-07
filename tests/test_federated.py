import torch

from conftest import tiny_model, toy_pairs
from fedrlhf.federated import Server, fedavg, run_federated, trainable_state


def test_fedavg_is_weighted_by_client_size():
    a = {"w": torch.tensor([0.0, 0.0])}
    b = {"w": torch.tensor([4.0, 8.0])}
    avg = fedavg([(a, 300), (b, 100)])
    assert torch.allclose(avg["w"], torch.tensor([1.0, 2.0]))   # 0.75 * a + 0.25 * b


def test_fedavg_of_identical_updates_changes_nothing():
    s = {"w": torch.randn(3, 3)}
    assert torch.allclose(fedavg([(s, 10), (s, 30)])["w"], s["w"])


def test_clients_send_only_trainable_weights():
    m = tiny_model("top1")
    sent = trainable_state(m)
    assert sent and all(m.get_parameter(k).requires_grad for k in sent)
    assert not any(k.startswith("distilbert.embeddings") for k in sent)


def test_server_keeps_frozen_weights_from_the_initial_model():
    init = {"frozen": torch.ones(2), "w": torch.zeros(2)}
    server = Server(init)
    out = server.aggregate([({"w": torch.full((2,), 2.0)}, 1)])
    assert torch.equal(out["frozen"], init["frozen"]) and torch.equal(out["w"], torch.full((2,), 2.0))


def test_federated_rounds_learn_a_separable_task(cfg):
    m = tiny_model("all")
    init = {k: v.clone() for k, v in m.state_dict().items()}
    cfg = {**cfg, "rounds": 3, "local_epochs": 2, "lr": 3e-3}
    clients = [toy_pairs(16) for _ in range(3)]
    _, curve, log = run_federated(m, init, clients, toy_pairs(16), cfg, log=lambda *_: None)
    assert len(curve) == 3 and len(log) == 9
    assert curve[-1]["val_accuracy"] == 1.0
