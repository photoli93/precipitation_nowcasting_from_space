# 05 - Communication protocols: gRPC, MQTT and what travels in a round

## 1. RPC vs publish/subscribe

- **RPC (remote procedure call):** a client calls a function that runs on a server, as if it were local, and waits for the answer. Both sides know each other and share a typed contract. gRPC is Google's RPC framework: Protobuf messages over HTTP/2.
- **Publish/subscribe:** nobody calls anybody. Every participant connects to a broker, publishes messages on topics and subscribes to the topics it wants. The publisher does not know who receives the message. MQTT is the standard pub/sub protocol for IoT.

## 2. gRPC in Flower 1.30

- **Stack:** gRPC + Protobuf (application) over HTTP/2, over TLS when enabled, over TCP, over IP.
- **Transport:** the Fleet API uses `grpc-rere` (request-response) by default. `rest` and `grpc-adapter` also exist. The old bidirectional stream (`grpc-bidi`) is deprecated.
- **Pull model:** the SuperNode always opens the connection to the SuperLink (port 9092) and asks for work (`PullMessages`), then sends its reply (`PushMessages`). Nothing has to be opened on the client side, which works through firewalls and NAT.
- **Heartbeats:** every 30 s by default. A node that misses 2 intervals is marked unavailable, and the ServerApp gets an error reply for it ("Node Unavailable").
- **What travels:** a message is a tree of objects, each identified by the SHA-256 of its content:
  `Message -> RecordDict -> ArrayRecord -> Array (one per tensor: name, shape, dtype, chunk ids) -> ArrayChunk (the numbers, at most 5 MiB)`.
  So about 2 objects per tensor, plus a few envelope objects (config, metrics). Each object is one `PushObject` / `PullObject` request, 2 at a time by default. Identical objects share an ID and are sent once.
- **Size limits:** one gRPC message can hold up to 2 GB, a limit of Protobuf (32-bit signed sizes), not of TCP. Only a tensor larger than 5 MiB is split into chunks, which is how Flower can move models larger than 2 GB.
- **My model:** 1,990,785 parameters, 7.96 MB in FP32 (7.6 MiB), in 52 tensors. The largest tensor (the 256 -> 256 3x3 bottleneck convolution) is 2.36 MB, so no tensor is chunked: one update is about 104 objects plus the envelope. FP16 would halve the payload to 3.98 MB.

## 3. MQTT essentials

- **Broker** (Mosquitto, HiveMQ, EMQX): every client connects to it; it routes messages.
- **Topics:** hierarchical addresses such as `fl/global` or `fl/update/<client>`. Wildcards: `+` (one level), `#` (all levels below).
- **QoS:** 0 = at most once (no acknowledgement), 1 = at least once (acknowledged with PUBACK, duplicates possible), 2 = exactly once (4-message handshake, slower).
- **Retained message:** the broker keeps the last message of a topic and gives it to any new subscriber (a late client still gets the current global model).
- **Last Will:** a message the broker publishes if a client disappears without disconnecting.
- **Keep-alive and persistent sessions:** made for intermittent links; the broker queues messages for an offline client.
- **Ports:** 1883 (plain), 8883 (TLS). Payloads up to 256 MB in the standard, often less by broker configuration.

## 4. Comparison for federated learning

| Criterion | gRPC (Flower) | MQTT |
|---|---|---|
| Pattern | Request-response with one server | Publish/subscribe through a broker |
| Message contract | Strict, typed (Protobuf) | Free bytes: the format is up to you |
| Large payloads (weights) | Designed for it: binary, chunking, multi-GB models | Possible up to 256 MB, broker tuning needed |
| Unreliable networks | Retries and heartbeats added by Flower | Native: QoS, persistent sessions, Last Will |
| One-to-many | The server answers each client | One publish reaches every subscriber |
| Infrastructure | One server (the SuperLink) | One more service to run and secure (the broker) |
| Security | TLS, SuperNode authentication | TLS, client credentials or certificates, per-topic ACLs |
| Devices | Servers, workstations, Jetson | Down to microcontrollers with a few KB of RAM |

Both are relays: TLS protects each hop, but the SuperLink or the broker sees the messages in clear. See note 06 for what this means for the threat model.

## 5. What it means for this project

- **Measured on 2026-12-28 (Mac + Jetson over Wi-Fi, reduced config):** the Jetson receives the global model in 14-45 s and uploads its update in 38-119 s, while its 13 training steps take about 1 s. Communication, not compute, dominates a short round on an edge client.
- **Flower vs raw transfer:** `scp` of a 7.8 MB file from the Jetson ran at 0.45-0.92 MB/s; Flower was 2-7x slower for the same size, likely because of one round trip per object on a high-latency link.
- **Measured on 2026-12-30 (client benchmark, batch 16):** on the Jetson, one training step costs 0.62 s of data loading (SD card and CPU preprocessing) for 0.08 s of compute, and each round pays 20 s to restart the ClientApp. A full local epoch on Meteosat takes about 9.5 min on the Jetson against 3.4 min on the Mac. For a full round, data loading dominates (about 17 min), well ahead of the network (1-3 min): the bottleneck depends on the workload.
- **Failure test (2026-12-30):** with the Jetson's Wi-Fi cut for 2 minutes, the server marked it unavailable 43 s later, aggregated the round on the 2 other clients, waited for 3 nodes before the next round, rejected the Jetson's late reply, and resumed on its own 1 s after the node reconnected.
- **Levers:** fewer rounds with more local epochs, smaller updates (FP16, quantization), more objects in flight, a wired network, and for many slow clients a client fraction below 1 or asynchronous aggregation.
- **Why gRPC here:** a few powerful, identified sites exchanging multi-MB binary weights; Flower provides it with TLS and node authentication.
- **Where MQTT would fit:** many small, intermittent devices (weather stations, sensors) sending small messages, possibly feeding a site that then talks gRPC to the aggregator.
- **CERN's CAFEIN uses MQTT.** No public source explains the choice. Plausible reasons: its origin in predictive maintenance (IoT-like equipment), the period it was built in (Flower was young), decoupling through a broker, outbound-only connections through hospital firewalls, and intermittent clients. A good question to ask in the interview.