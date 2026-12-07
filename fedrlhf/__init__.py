"""Federated RLHF v2: centralized vs federated vs federated + DP reward models.

Modules, in pipeline order:
    config      every setting in one place
    data        load, clean and split UltraFeedback; shard across clients
    encoding    turn (prompt, answer) into DistilBERT input ids
    model       the reward model, its loss and scoring
    training    normal mini-batch training
    privacy     DP-SGD (per-pair clipping + Gaussian noise) and the epsilon accountant
    federated   the clients' local training and the server's FedAvg
    evaluation  pairwise accuracy and baselines
    plots       training curves and the privacy-vs-accuracy chart
    pipeline    runs the whole experiment and saves the artifacts
"""
__version__ = "2.0.0"
