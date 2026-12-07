import torch
from flwr.app import ArrayRecord

from src.federated.task import _synthetic_dataset, load_fl_config, new_model, round_lr, train_local


def distance(model_a, model_b) -> float:
    return sum(((a - b) ** 2).sum().item() for a, b in zip(model_a.parameters(), model_b.parameters())) ** 0.5


def test_federated_config_forces_groupnorm():
    model = new_model(load_fl_config())
    assert any(isinstance(m, torch.nn.GroupNorm) for m in model.modules())
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules())


def test_arrayrecord_round_trip_keeps_every_weight():
    cfg = load_fl_config()
    model = new_model(cfg)
    restored = new_model(cfg)
    restored.load_state_dict(ArrayRecord(model.state_dict()).to_torch_state_dict())
    for key, value in model.state_dict().items():
        assert torch.equal(value, restored.state_dict()[key])


def test_fedprox_term_keeps_weights_closer_to_global_model():
    cfg = load_fl_config()
    loader = torch.utils.data.DataLoader(_synthetic_dataset(cfg, 8, seed=0), batch_size=4)
    torch.manual_seed(0)
    global_model = new_model(cfg)

    drift = {}
    for mu in [0.0, 10.0]:
        local = new_model(cfg)
        local.load_state_dict(global_model.state_dict())
        torch.manual_seed(1)
        train_local(local, loader, cfg, torch.device("cpu"), local_epochs=2, lr=1e-3, proximal_mu=mu)
        drift[mu] = distance(local, global_model)
    assert drift[10.0] < drift[0.0]


def test_round_lr_schedule():
    assert round_lr(1e-3, 7) == 1e-3  # every=0: constant lr
    assert [round_lr(1e-3, r, decay=0.5, every=5) for r in (1, 5, 6, 10, 11, 15)] == [1e-3, 1e-3, 5e-4, 5e-4, 2.5e-4, 2.5e-4]