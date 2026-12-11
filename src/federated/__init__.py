"""Federated learning on top of the centralized pipeline: one Flower client per
satellite (GOES, Himawari, Meteosat), a FedAvg/FedProx server, and a local
simulation runner. See docs/learning/02_fedavg_noniid_groupnorm.md."""