"""Flower ServerApp: FedAvg (or FedProx) over the satellite clients, with a
centralized evaluation of the global model on the usual 7 validation locations."""
import json
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg, FedProx

from src.federated.partition import CLIENT_SATELLITES
from src.federated.task import get_device, load_fl_config, make_val_loaders, new_model, squared_error_sums


def make_server_app(num_rounds: int, local_epochs: int, strategy_name: str = "fedavg",
                    proximal_mu: float = 0.01, smoke_test: bool = False,
                    lr_decay: float = 1.0, lr_decay_every: int = 0) -> ServerApp:
    run_name = (f"federated_{strategy_name}_r{num_rounds}_e{local_epochs}"
                + ("_lrdecay" if lr_decay_every > 0 else "") + ("_smoke" if smoke_test else ""))
    app = ServerApp()

    @app.main()
    def main(grid: Grid, context: Context) -> None:
        cfg = load_fl_config()
        if smoke_test:  # keep fake-data outputs out of models/ and results/
            for key in ("models_dir", "metrics_dir", "figures_dir"):
                cfg["paths"][key] = str(Path(tempfile.gettempdir()) / "fl_smoke_test" / key)
        torch.manual_seed(cfg["seed"])
        device = get_device()
        n = len(CLIENT_SATELLITES)

        model = new_model(cfg)
        initial_arrays = ArrayRecord(model.state_dict())
        if strategy_name == "fedavg":
            strategy = FedAvg(fraction_evaluate=0.0, min_train_nodes=n, min_available_nodes=n)
        elif strategy_name == "fedprox":
            strategy = FedProx(fraction_evaluate=0.0, min_train_nodes=n, min_available_nodes=n,
                               proximal_mu=proximal_mu)
        else:
            raise ValueError(f"unknown strategy: {strategy_name}")

        val_loaders = make_val_loaders(cfg, smoke_test=smoke_test)
        models_dir = Path(cfg["paths"]["models_dir"])
        models_dir.mkdir(parents=True, exist_ok=True)
        best_model_path = models_dir / f"{run_name}_best.pt"
        history = []
        best = {"val_rmse": float("inf"), "round": None}
        start = time.time()

        def evaluate_global(server_round: int, arrays: ArrayRecord) -> MetricRecord:
            """Called by the strategy before round 1 (round 0 = random init) and after
            every round, on the freshly aggregated global model."""
            model.load_state_dict(arrays.to_torch_state_dict())
            metrics, total_se, total_n = {}, 0.0, 0
            for satellite, loader in val_loaders.items():
                se, count = squared_error_sums(model, loader, device)
                metrics[f"val_rmse_{satellite}"] = (se / count) ** 0.5
                total_se, total_n = total_se + se, total_n + count
            metrics["val_rmse"] = (total_se / total_n) ** 0.5
            history.append({"round": server_round, "elapsed_s": round(time.time() - start, 1), **metrics})
            if server_round > 0 and metrics["val_rmse"] < best["val_rmse"]:
                best.update(val_rmse=metrics["val_rmse"], round=server_round)
                torch.save(model.state_dict(), best_model_path)
            print(f"[server] round {server_round} val_rmse={metrics['val_rmse']:.4f}")
            return MetricRecord(metrics)

        result = strategy.start(
            grid=grid,
            initial_arrays=initial_arrays,
            num_rounds=num_rounds,
            train_config=ConfigRecord({"local-epochs": local_epochs, "lr": cfg["train"]["lr"],
                                       "lr-decay": lr_decay, "lr-decay-every": lr_decay_every,
                                       "smoke-test": smoke_test}),
            evaluate_fn=evaluate_global,
        )

        # also keep the last-round model: best-RMSE selection favours models that hedge
        # towards 0 mm on zero-inflated rain, so the final model is scored too (CSI).
        # The "_final_best.pt" name lets threshold_metrics load it as run "<run_name>_final".
        final_model_path = models_dir / f"{run_name}_final_best.pt"
        model.load_state_dict(result.arrays.to_torch_state_dict())
        torch.save(model.state_dict(), final_model_path)

        train_losses = {r: dict(m) for r, m in result.train_metrics_clientapp.items()}
        for entry in history:
            if entry["round"] in train_losses:
                entry["train_loss"] = train_losses[entry["round"]].get("train_loss")

        metrics_dir = Path(cfg["paths"]["metrics_dir"])
        metrics_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "run_name": run_name, "strategy": strategy_name, "num_rounds": num_rounds,
            "local_epochs": local_epochs, "proximal_mu": proximal_mu if strategy_name == "fedprox" else None,
            "lr": cfg["train"]["lr"], "lr_decay": lr_decay, "lr_decay_every": lr_decay_every,
            "clients": CLIENT_SATELLITES, "best_val_rmse": best["val_rmse"], "best_round": best["round"],
            "best_model_path": str(best_model_path), "final_model_path": str(final_model_path), "history": history,
        }
        metrics_path = metrics_dir / f"{run_name}.json"
        metrics_path.write_text(json.dumps(summary, indent=2))

        figures_dir = Path(cfg["paths"]["figures_dir"])
        figures_dir.mkdir(parents=True, exist_ok=True)
        rounds = [h["round"] for h in history]
        plt.figure(figsize=(7, 5))
        plt.plot(rounds, [h["val_rmse"] for h in history], label="val_rmse (all)", linewidth=2)
        for satellite in val_loaders:
            plt.plot(rounds, [h[f"val_rmse_{satellite}"] for h in history], label=f"val_rmse {satellite}", alpha=0.7)
        plt.xlabel("federated round")
        plt.ylabel("RMSE (mm)")
        plt.title(f"Federated training ({run_name})")
        plt.legend()
        figure_path = figures_dir / f"{run_name}_rounds.png"
        plt.savefig(figure_path)
        plt.close()
        print(f"[server] best val_rmse={best['val_rmse']:.4f} at round {best['round']} -> {best_model_path}")
        print(f"[server] metrics -> {metrics_path}, curve -> {figure_path}")

    return app