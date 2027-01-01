# 06 - Threat model of the federated deployment

## 1. What is protected

1. **The data of each site:** it must neither leave the site nor be reconstructable.
2. **The site's machine:** it must only run trusted code.
3. **The model:** it must not be corrupted, stolen or leak its training data.
4. **The service:** the rounds must run to the end.

## 2. Against whom

- **A network observer** (passive, or active: man in the middle).
- **A malicious client:** sends poisoned updates, a backdoor, an inflated `num-examples`, or nothing useful (free rider).
- **A curious server:** follows the protocol but studies every update it receives.
- **A user of the final model:** queries it to learn about the training data.
- **An attacker of the infrastructure:** the SuperLink, the build chain, the dependencies.

## 3. The attack points of a round and their defences

| # | Point | Attack | Defence | In this project |
|---|---|---|---|---|
| 1 | Code received by the site (FAB, dependencies) | Malicious code, supply chain | Signed FABs, pinned dependencies installed by the site, container | FAB holds code only; dependencies pinned in `requirements-jetson.txt`; no FAB signature (only Flower Hub apps can be signed) |
| 2 | Network | Eavesdropping, man in the middle, fake client (Sybil) | TLS, SuperNode authentication | TLS with a private CA; SuperNodes registered by public key (2026-12-31) |
| 3 | Client update | Poisoning, backdoor, inflated `num-examples` | Robust aggregation, norm clipping, capping or checking `n_k` | Not covered: plain FedAvg trusts `num-examples` |
| 4 | Server | Reconstruction (gradient inversion), membership and property inference | Secure aggregation, DP | Planned: SecAgg+; client-level DP tested in simulation (2027-01-01) |
| 5 | Final model | Memorisation, membership inference | DP, limited access | DP in simulation only |
| 6 | Availability | A client that disappears, a slow client, a SuperLink down | Timeouts, client fraction below 1, monitoring | Measured on 2026-12-30: a lost client is detected in about 1 min, but the next round waits forever for 3 clients |
| 7 | Infrastructure | Compromised SuperLink or build machine | Hardening, end-to-end protection (see the next section) | The SuperLink is trusted |

## 4. Relays: the SuperLink and an MQTT broker

TLS is hop-by-hop. It protects each connection (SuperNode to SuperLink, SuperLink to ServerApp), but any relay in the middle sees the messages in clear. In Flower, the ServerApp and the SuperNodes never talk directly: every message goes through the SuperLink, which queues it until it is pulled. The SuperLink also stores the FAB that every site downloads. It behaves like a message broker.

A compromised relay is a single point of compromise. Unlike an attacker on one network link, it reaches every site at once. It could:

- read every client update (the curious-server attack),
- modify or forge messages in both directions,
- impersonate the server to the clients, and the clients to the server,
- serve a malicious FAB to every SuperNode.

MQTT is not less secure than gRPC as a protocol. The difference is who operates the relay. The SuperLink is usually run by the same party as the ServerApp. An MQTT broker is often a separate, sometimes shared or third-party service, which adds one more party to trust.

Mitigation: end-to-end protection that does not rely on the relay.

| What a compromised relay could do | End-to-end mitigation |
|---|---|
| Serve malicious code | Signed FABs, verified by each SuperNode (`--trusted-entities`) |
| Read updates | Secure aggregation (SecAgg+), or end-to-end encryption |
| Modify or forge updates | Per-client signatures on updates, checked by the ServerApp |
| Impersonate a client | Node authentication (`--enable-supernode-auth`); with MQTT, per-topic ACLs |

With these, the relay can only drop or delay messages, which is an availability issue, not a confidentiality or integrity one.

**Status in this project:** TLS and SuperNode authentication are in place. FAB signing is not: `--trusted-entities` only accepts apps signed through Flower Hub, so a local `flwr run .` FAB would be rejected. Secure aggregation is planned. Per-client signatures on updates are not planned. For now, the SuperLink is a trusted component, and this is listed as a residual risk.

## 5. What TLS and SuperNode authentication guarantee, and what they do not

- **Guaranteed:** the messages are encrypted on the network; a SuperNode only talks to a SuperLink whose certificate is signed by the project CA; only SuperNodes whose public key was registered can join (an unregistered key and a missing key were both refused, see `docs/flower_deployment.md`).
- **Not guaranteed:** that a registered client is honest (poisoning, inflated `num-examples`), that the server does not read the updates, that the final model leaks nothing, that the code the SuperNode receives is the expected one.
- **Operational limits:** the CA private key is a single file on the Mac; the server certificate lists the Mac's addresses, so a DHCP change requires a new certificate; registrations are lost when the SuperLink restarts, because `--database` fails with Flower 1.30.0 when its install path contains a space.

## 6. Tensions between defences

| Defence A | Defence B | Conflict |
|---|---|---|
| Secure aggregation | Robust aggregation | Rejecting a cheater requires seeing its update; SecAgg hides it |
| Differential privacy | Accuracy | Smaller epsilon, more noise, worse model |
| Robust aggregation | Fairness | With non-IID data, the most different honest clients look like attackers |
| Code signing and review | Research agility | Every new version must be signed and approved by every site |

## 7. Residual risks accepted

- The SuperLink is trusted: it sees updates in clear and serves the FAB, with no end-to-end signature or encryption yet.
- No FAB signature for local apps.
- Plain FedAvg: no defence against poisoning or an inflated `num-examples`; with 3 clients, robust aggregation (e.g. Krum, which needs n > 2f + 2) gives no guarantee anyway.
- No round timeout: a client that never comes back blocks the run.
- The data is public, so the privacy stakes are low; the threat model is written as if it were sensitive, as in CAFEIN's hospitals.