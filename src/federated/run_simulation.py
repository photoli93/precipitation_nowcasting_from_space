"""Runs a federated training on this machine: Flower simulates the 3 satellite
clients (one process each, via Ray) and the server.

    python -m src.federated.run_simulation --smoke-test        # ~1 min check, fake data
    python -m src.federated.run_simulation --rounds 15 --local-epochs 2
    python -m src.federated.run_simulation --strategy fedprox --mu 0.01
    python -m src.federated.run_simulation --lr-decay 0.5 --lr-decay-every 5
"""
import argparse
import os

from flwr.simulation import run_simulation

from src.federated.client_app import app as client_app
from src.federated.partition import CLIENT_SATELLITES
from src.federated.server_app import make_server_app


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--local-epochs", type=int, default=2,
                        help="rounds x local epochs = 30 matches the 30 centralized epochs")
    parser.add_argument("--strategy", choices=["fedavg", "fedprox"], default="fedavg")
    parser.add_argument("--mu", type=float, default=0.01, help="FedProx proximal weight")
    parser.add_argument("--lr-decay", type=float, default=0.5,
                        help="multiply the client lr by this every --lr-decay-every rounds")
    parser.add_argument("--lr-decay-every", type=int, default=0,
                        help="0 = constant lr (default); 5 = halve every 5 rounds = every 10 epochs at E=2")
    parser.add_argument("--cpus-per-client", type=int, default=2,
                        help="Ray runs as many clients in parallel as total CPUs / this value allows")
    parser.add_argument("--smoke-test", action="store_true", help="2 rounds on random tensors")
    args = parser.parse_args()
    if args.smoke_test:
        args.rounds, args.local_epochs = 2, 1

    # MPS ops missing on Apple Silicon fall back to CPU instead of crashing
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    run_simulation(
        server_app=make_server_app(args.rounds, args.local_epochs, args.strategy, args.mu, args.smoke_test,
                                   args.lr_decay, args.lr_decay_every),
        client_app=client_app,
        num_supernodes=len(CLIENT_SATELLITES),
        backend_config={"client_resources": {"num_cpus": args.cpus_per_client, "num_gpus": 0.0}},
    )


if __name__ == "__main__":
    main()