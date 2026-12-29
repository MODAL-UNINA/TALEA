"""Real federated server for the Jetson test. Runs on the server:

    CUDA_VISIBLE_DEVICES=<free gpu> python \
        training/jetson/server.py --port 8765

Same data, same arguments and same aggregation as the simulated run 281 (train_federated.main()), but the 10 clients
are processes on the Jetsons (configurations in shared.CONFIG, chosen with --config) that download the model and the
server control variate over HTTP and send back their weights and the change of their own control variate. The server
waits for all clients at every round (as in simulation), aggregates, evaluates on validation, keeps best.pt and the
patience, and at the end evaluates best.pt on the test set of fold 0 with report() like the simulated run. It writes
to training/runs/<NNN>_dinov2_vits14_jetson_real_.../ with the same files as the simulated runs, plus
server_round.jsonl (times and bytes per round and client).
"""

import argparse
import io
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import shared

tf = shared.tf


class Status:
    def __init__(self):
        self.lock = threading.Lock()
        self.round = 0
        self.stop = False
        self.payload = b""
        self.updates = {}
        self.arrivals = {}
        self.all_items = threading.Event()
        self.n_client = 0
        self.config = {}


S = Status()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _reply(self, body, kind="application/json"):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/status":
            with S.lock:
                body = json.dumps({"round": S.round, "stop": S.stop}).encode()
            return self._reply(body)
        if u.path == "/config":
            cid = int(q["client"][0])
            return self._reply(json.dumps({**S.config, "n_train": S.config["n_train"][str(cid)]}).encode())
        if u.path == "/model":
            with S.lock:
                rnd, body = S.round, S.payload
            if int(q["round"][0]) != rnd:
                self.send_response(409)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            return self._reply(body, "application/octet-stream")
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        n = int(self.headers["Content-Length"])
        raw = self.rfile.read(n)
        cid, rnd = int(q["client"][0]), int(q["round"][0])
        U = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        with S.lock:
            ok = rnd == S.round and cid not in S.updates
            if ok:
                S.updates[cid] = U
                S.arrivals[cid] = {"t_arrival": time.time(), "byte_on": n}
                if len(S.updates) == S.n_client:
                    S.all_items.set()
        self._reply(json.dumps({"ok": ok}).encode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--wait-max", type=float, default=1800, help="maximum waiting time per round, in seconds")
    ap.add_argument("--config", default="dinov2_scaffold", choices=sorted(shared.CONFIG),
                    help="configuration (shared.CONFIG)")
    ap.add_argument("--dry-run", action="store_true",
                    help="functional test only: 2 rounds of 1 local epoch, run in /tmp, no bootstrap evaluation")
    args = ap.parse_args()
    argv = list(shared.CONFIG[args.config]["argv"])
    if args.dry_run:
        argv = argv[:argv.index("--rounds")] + ["--rounds", "2", "--local-epochs", "1", "--n-boot", "10",
                                                 "--out", "/tmp/jetson_dry_run_server"] + argv[argv.index("--rounds") + 2:]
    a, classes, parts, clients, masks, weights, df = shared.setup(argv)
    tf.seed_everything(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.amp = a.amp and device.type == "cuda"
    out = tf.new_run_dir(a.arch, a.name, a.out)
    log = open(os.path.join(out, "train.log"), "a", buffering=1)
    sys.stdout, sys.stderr = tf.Tee(sys.stdout, log), tf.Tee(sys.stderr, log)
    print(f"REAL federated run on Jetson ({args.config}, {a.arch}, {a.strategy}): {out}  ({time.strftime('%Y-%m-%d %H:%M')})")
    tr = parts["train"]
    pd.concat([p.assign(split=s) for s, p in parts.items()])[["sha256", "client", "fl_client", "label", "split",
                                                               "local_path"]].to_csv(
        os.path.join(out, "data_used.csv"), index=False)
    ds_val = tf.SawDataset(parts["val"], tf.build_transforms(a.image_size, train=False), a.cache_size or None,
                           masks["val"])
    ds_val.preload()
    val_loader = DataLoader(ds_val, batch_size=a.batch_size, shuffle=False, num_workers=a.workers,
                            pin_memory=device.type == "cuda", persistent_workers=a.workers > 0)
    model = tf.build_model(a.arch, len(classes), pretrained=a.pretrained).to(device)
    param_names, float_keys = shared.float_keys_and_params(model)
    cfg = {**vars(a), "out": out, "device": str(device), "classes": classes, "n_params": tf.count_params(model),
           "class_weights": dict(zip(classes, np.round(weights, 4).tolist())),
           "n_images": {s: len(p) for s, p in parts.items()}, "torch": torch.__version__,
           "epochs": a.rounds, "monitor": "loss", "optimizer": "sgd",
           "fl": {"strategy": a.strategy, "rounds": a.rounds, "local_epochs": a.local_epochs,
                  "aggregation": "mean weighted by n_train", "real": True, "config": args.config,
                  "reference_simulated": shared.CONFIG[args.config]["rif"],
                  "clients": {str(c["id"]): {"client": c["client"], "jetson": shared.JETSON[c["id"]],
                                              "n_train": len(c["idx"])} for c in clients}},
           "hosts_by_class": {c: sorted(h) for c, h in tf.HOSTS_BY_CLASS.items() if c in classes}}
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    client_args = {k: getattr(a, k) for k in ("arch", "strategy", "lr", "weight_decay", "amp", "mu", "local_loss", "seed",
                                              "local_epochs", "batch_size", "workers", "image_size")}
    S.config = {"args": client_args, "classes": classes, "weights": [float(w) for w in weights],
                "param_names": param_names, "float_keys": float_keys,
                "n_train": {str(c["id"]): len(c["idx"]) for c in clients}}
    S.n_client = len(clients)
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"server listening on port {args.port}; expected clients: {S.n_client}")

    global_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    # FedAvg: no control variate (empty list, so nothing is sent over the network), as in train_federated
    server_cv = ([torch.zeros_like(global_sd[n], dtype=torch.float32) for n in param_names]
                 if a.strategy == "scaffold" else [])
    if a.strategy not in ("scaffold", "fedavg"):
        raise ValueError("the real federated run supports only scaffold and fedavg")
    history, client_hist, best_loss, since_best, best_round = [], [], float("inf"), 0, None
    y_val = parts["val"].y.to_numpy()
    val_client = parts["val"].fl_client.to_numpy()
    w_total = sum(c["w"] for c in clients)
    jl = open(os.path.join(out, "server_round.jsonl"), "a", buffering=1)
    state = None
    for rnd in range(1, a.rounds + 1):
        t0 = time.time()
        buf = io.BytesIO()
        torch.save({"round": rnd, "sd": {k: v.cpu() for k, v in global_sd.items()},
                    "cv": [t.cpu() for t in server_cv]}, buf)
        with S.lock:
            S.updates, S.arrivals = {}, {}
            S.all_items.clear()
            S.payload = buf.getvalue()
            S.round = rnd
        t_pub = time.time()
        if not S.all_items.wait(args.wait_max):
            with S.lock:
                missing = sorted(set(range(S.n_client)) - set(S.updates))
            print(f"round {rnd}: clients missing after {args.wait_max:.0f} s: {missing}. Stopping.")
            break
        t_all = time.time()
        with S.lock:
            updates, arrivals = dict(S.updates), dict(S.arrivals)
        acc = {k: torch.zeros_like(global_sd[k], dtype=torch.float32) for k in float_keys}
        cv_delta = [torch.zeros_like(c) for c in server_cv]
        sum_loss, sum_acc = 0.0, 0.0
        with torch.no_grad():
            for c in clients:  # same order as in the simulation
                U = updates[c["id"]]
                for k in float_keys:
                    acc[k].add_(U["sd"][k].to(device).float(), alpha=c["w"])
                if U["cv_delta"] is not None and U["steps"] > 0:
                    for j in range(len(cv_delta)):
                        cv_delta[j].add_(U["cv_delta"][j].to(device), alpha=c["w"])
                n_i = len(c["idx"])
                sum_loss += U["train_loss"] * n_i
                sum_acc += U["train_acc"] * n_i
                client_hist.append({"round": rnd, "client_id": c["id"], "client": c["client"], "n_train": n_i,
                                    "steps": U["steps"], "train_loss": U["train_loss"], "train_acc": U["train_acc"]})
            for k in float_keys:
                global_sd[k] = (acc[k] / w_total).to(global_sd[k].dtype)
            for j in range(len(server_cv)):
                server_cv[j].add_(cv_delta[j] / w_total * (len(clients) / len(clients)))
        del acc, updates
        model.load_state_dict(global_sd)
        probs = tf.predict(model, val_loader, device, a.amp)
        vm = tf.overall(y_val, probs.argmax(1), len(classes))
        vl = tf.val_loss(probs, y_val, weights)
        for r in client_hist[-len(clients):]:
            sel = val_client == r["client"]
            r["n_val"] = int(sel.sum())
            r["val_loss"] = tf.val_loss(probs[sel], y_val[sel], weights) if sel.any() else float("nan")
            r["val_acc"] = float((probs[sel].argmax(1) == y_val[sel]).mean()) if sel.any() else float("nan")
        n_round = sum(len(c["idx"]) for c in clients)
        row = {"epoch": rnd, "train_loss": sum_loss / n_round, "train_acc": sum_acc / n_round, "val_loss": vl,
               "val_acc": vm["accuracy"], "val_bal_acc": vm["balanced_accuracy"], "val_macro_f1": vm["macro_f1"],
               "seconds": round(time.time() - t0, 1)}
        history.append(row)
        pd.DataFrame(history).to_csv(os.path.join(out, "history.csv"), index=False)
        pd.DataFrame(client_hist).to_csv(os.path.join(out, "clients_history.csv"), index=False)
        state = {"model": global_sd, "classes": classes, "arch": a.arch, "epoch": rnd, "round": rnd,
                 "strategy": a.strategy}
        improved = vl < best_loss - 1e-4
        if improved:
            best_loss, since_best, best_round = vl, 0, rnd
            torch.save(state, os.path.join(out, "best.pt"))
        else:
            since_best += 1
        t_end = time.time()
        jl.write(json.dumps({"round": rnd, "t_start": t0, "t_published": t_pub, "t_all": t_all,
                             "t_end": t_end, "byte_down_per_client": len(S.payload),
                             "arrivals": {str(k): v for k, v in arrivals.items()}}) + "\n")
        print(f"round {rnd:3d}  train loss {row['train_loss']:.4f} acc {row['train_acc']:.3f} | val loss {vl:.4f} "
              f"acc {vm['accuracy']:.3f} macro-F1 {vm['macro_f1']:.3f}{' *' if improved else ''}  "
              f"({row['seconds']} s, client wait {t_all - t_pub:.1f} s)")
        if a.patience and since_best >= a.patience:
            print(f"early stopping: {a.patience} rounds without improvement")
            break
    with S.lock:
        S.stop = True
    if state is not None:
        torch.save(state, os.path.join(out, "last.pt"))
    if best_round is None:
        print("no round completed: no evaluation")
        time.sleep(30)
        return
    model.load_state_dict(torch.load(os.path.join(out, "best.pt"), map_location=device, weights_only=True)["model"])
    ds_test = tf.SawDataset(parts["test"], tf.build_transforms(a.image_size, train=False), None, masks["test"])
    for split, ds in (("val", ds_val), ("test", ds_test)):
        loader = DataLoader(ds, shuffle=False, batch_size=a.batch_size, num_workers=a.workers)
        res = tf.report(parts[split], tf.predict(model, loader, device, a.amp), classes,
                        os.path.join(out, f"eval_{split}"), n_boot=a.n_boot, seed=a.seed)
        tf.print_summary(res, split)
    print(f"checkpoint: round {best_round} (minimum val loss)")
    time.sleep(30)  # the clients see stop=True and exit


if __name__ == "__main__":
    main()
