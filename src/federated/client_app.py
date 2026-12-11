"""Flower ClientApp: one client = one satellite's training data."""
import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from src.federated.partition import CLIENT_SATELLITES
from src.federated.task import get_device, load_client_train_loader, load_fl_config, new_model, round_lr, train_local

app = ClientApp()


@app.train()
def train(msg: Message, context: Context) -> Message:
    # in simulation, Flower gives each virtual node its partition-id (0, 1, 2)
    partition_id = int(context.node_config["partition-id"])
    config = msg.content["config"]
    cfg = load_fl_config()
    torch.manual_seed(cfg["seed"] + 1000 * partition_id + int(config["server-round"]))

    # 1. receive the global model
    model = new_model(cfg)
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())

    # 2. train it on local data only
    loader = load_client_train_loader(cfg, partition_id, smoke_test=bool(config["smoke-test"]))
    lr = round_lr(float(config["lr"]), int(config["server-round"]),
                  decay=float(config.get("lr-decay", 1.0)), every=int(config.get("lr-decay-every", 0)))
    train_loss = train_local(
        model, loader, cfg, get_device(),
        local_epochs=int(config["local-epochs"]),
        lr=lr,
        proximal_mu=float(config.get("proximal-mu", 0.0)),  # set by the FedProx strategy only
    )

    # 3. send back the updated weights + how many samples they were trained on
    #    ("num-examples" is the n_k that FedAvg uses to weight this client)
    content = RecordDict({
        "arrays": ArrayRecord(model.state_dict()),
        "metrics": MetricRecord({
            "train_loss": train_loss,
            "num-examples": len(loader.dataset),
        }),
    })
    print(f"[client {CLIENT_SATELLITES[partition_id]}] round {config['server-round']} "
          f"n={len(loader.dataset)} lr={lr:.2e} train_loss={train_loss:.4f}")
    return Message(content=content, reply_to=msg)