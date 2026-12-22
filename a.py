import sys
from pathlib import Path
 
PATCHES = {}
 
 
def patch(path, old, new, count=1):
    PATCHES.setdefault(path, []).append((old, new, count))
 
 
ENCODE_OLD = """                z_nodes, z_global, x, ei, mu, logvar = encode_graph(vgae, env, device, cfg)
                z_nodes_cpu = z_nodes.cpu() if train else None
            continue
"""
STALE_NEW = """                stale = True
                if cfg.vgae.temporal:
                    z_nodes, z_global, x, ei, mu, logvar = encode_graph(vgae, env, device, cfg)
                    z_nodes_cpu = z_nodes.cpu() if train else None
                    stale = False
            continue
"""
 
patch("scripts/train.py", """    z_nodes_cpu = z_nodes.cpu() if train else None
 
    while not done:
""", """    z_nodes_cpu = z_nodes.cpu() if train else None
    stale = False
 
    while not done:
""")
patch("scripts/train.py", ENCODE_OLD, STALE_NEW, 2)
patch("scripts/train.py", """        if (
            train
            and vgae_optimizer is not None
""", """        if stale:
            z_nodes, z_global, x, ei, mu, logvar = encode_graph(vgae, env, device, cfg, update_temporal=False)
            z_nodes_cpu = z_nodes.cpu() if train else None
            stale = False
 
        if (
            train
            and vgae_optimizer is not None
""")
patch("scripts/train.py", """            sfc_vgae_count += 1
 
            z_nodes, z_global, x, ei, _, _ = encode_graph(
                vgae, env, device, cfg, update_temporal=False
            )
            z_nodes_cpu = z_nodes.cpu() if train else None
""", """            sfc_vgae_count += 1
            stale = True
""")
patch("scripts/train.py", """            next_feats = [
                build_sfc_feature_cpu(q, env.t, z_nodes_cpu, env)
                for q in next_sfcs
            ]
""", """            next_feats = []
            if next_sfcs:
                if stale:
                    z_nodes, z_global, x, ei, mu, logvar = encode_graph(vgae, env, device, cfg, update_temporal=False)
                    z_nodes_cpu = z_nodes.cpu()
                    stale = False
                next_scalars = torch.from_numpy(np.stack([env.get_sfc_scalar_features(q, env.t) for q in next_sfcs]))
                next_feats = torch.cat([
                    z_nodes_cpu[[q.source for q in next_sfcs]],
                    z_nodes_cpu[[q.dest for q in next_sfcs]],
                    next_scalars,
                ], dim=-1)
""")
patch("scripts/train.py", """            if not done:
                z_nodes, z_global, x, ei, _mu, _logvar = encode_graph(vgae, env, device, cfg)
                z_nodes_cpu = z_nodes.cpu() if train else None
""", """            if not done:
                stale = True
                if cfg.vgae.temporal:
                    z_nodes, z_global, x, ei, mu, logvar = encode_graph(vgae, env, device, cfg)
                    z_nodes_cpu = z_nodes.cpu() if train else None
                    stale = False
""")
patch("scripts/train.py", """                if val_paths and (not is_warmup or epoch == args.epochs):
""", """                if epoch == args.warmup_epochs:
                    print("WARMUP COMPLETE", flush=True)
 
                if val_paths and (not is_warmup or epoch == args.epochs):
""")
 
patch("agents/hl_agent.py", """                eval_sf.append(torch.stack(nfeats) if isinstance(nfeats[0], torch.Tensor) else torch.from_numpy(np.stack(nfeats)))
""", """                if torch.is_tensor(nfeats):
                    eval_sf.append(nfeats)
                else:
                    eval_sf.append(torch.stack(nfeats) if isinstance(nfeats[0], torch.Tensor) else torch.from_numpy(np.stack(nfeats)))
""")
 
FEATURES_OLD = """    nodes = sorted(G.nodes())
    n = len(nodes)
    node_idx = {u: i for i, u in enumerate(nodes)}
    cpu_totals = np.array([G.nodes[u]["cpu_total"] for u in nodes], dtype=np.float32)
    cpu_frees = np.array([
        _query_sparse(
            G.nodes[u].get("_cpu_times", [0.0]),
            G.nodes[u].get("_cpu_values", [G.nodes[u]["cpu_total"]]),
            float(t),
        )
        for u in nodes
    ], dtype=np.float32)
    is_fn = np.array(
        [float(G.nodes[u]["is_function_node"]) for u in nodes], dtype=np.float32
    )
    proc_delays = np.array(
        [G.nodes[u].get("proc_delay", 0.0) for u in nodes], dtype=np.float32
    )
    cost_cpus = np.array(
        [G.nodes[u].get("cost_cpu", 0.0) for u in nodes], dtype=np.float32
    )
    cpu_max = cpu_totals.max() if cpu_totals.max() > 0 else 1.0
    cpu_util = np.where(
        cpu_totals > 0, 1.0 - cpu_frees / np.where(cpu_totals > 0, cpu_totals, 1.0), 0.0
    )
    cpu_free_norm = cpu_frees / cpu_max
    cpu_total_norm = cpu_totals / cpu_max
    degrees = np.array([G.degree(u) for u in nodes], dtype=np.float32)
    degree_norm = degrees / max(1, n - 1)
    avg_bw_util = np.zeros(n, dtype=np.float32)
    for u, v, d in G.edges(data=True):
        bw_total = float(d.get("bw_total", 0.0))
        bw_free = _query_sparse(
            d.get("_bw_times", [0.0]),
            d.get("_bw_values", [bw_total]),
            float(t),
        )
        util = 1.0 - bw_free / bw_total if bw_total > 0 else 0.0
        i, j = node_idx[u], node_idx[v]
        avg_bw_util[i] += util
        avg_bw_util[j] += util
    avg_bw_util = np.where(degrees > 0, avg_bw_util / degrees, 0.0)
    fn_mask = is_fn > 0.5
    proc_max = float(proc_delays[fn_mask].max()) if np.any(fn_mask) else 0.0
    cost_max = float(cost_cpus[fn_mask].max()) if np.any(fn_mask) else 0.0
    proc_delay_norm = (
        np.where(fn_mask & (proc_max > 1e-12), proc_delays / max(proc_max, 1e-12), 0.0)
    ).astype(np.float32)
    cost_cpu_norm = (
        np.where(fn_mask & (cost_max > 1e-12), cost_cpus / max(cost_max, 1e-12), 0.0)
    ).astype(np.float32)
"""
FEATURES_NEW = """    cache = G.graph.get("_obs_static")
    shape = (G.number_of_nodes(), G.number_of_edges())
    if cache is None or cache[0] is not G or cache[1] != shape:
        nodes = sorted(G.nodes())
        n = len(nodes)
        node_idx = {u: i for i, u in enumerate(nodes)}
        node_data = [G.nodes[u] for u in nodes]
        cpu_totals = np.array([d["cpu_total"] for d in node_data], dtype=np.float32)
        is_fn = np.array([float(d["is_function_node"]) for d in node_data], dtype=np.float32)
        proc_delays = np.array([d.get("proc_delay", 0.0) for d in node_data], dtype=np.float32)
        cost_cpus = np.array([d.get("cost_cpu", 0.0) for d in node_data], dtype=np.float32)
        cpu_max = cpu_totals.max() if cpu_totals.max() > 0 else 1.0
        cpu_total_norm = cpu_totals / cpu_max
        degrees = np.array([G.degree(u) for u in nodes], dtype=np.float32)
        degree_norm = degrees / max(1, n - 1)
        fn_mask = is_fn > 0.5
        proc_max = float(proc_delays[fn_mask].max()) if np.any(fn_mask) else 0.0
        cost_max = float(cost_cpus[fn_mask].max()) if np.any(fn_mask) else 0.0
        proc_delay_norm = (
            np.where(fn_mask & (proc_max > 1e-12), proc_delays / max(proc_max, 1e-12), 0.0)
        ).astype(np.float32)
        cost_cpu_norm = (
            np.where(fn_mask & (cost_max > 1e-12), cost_cpus / max(cost_max, 1e-12), 0.0)
        ).astype(np.float32)
        edges = [(node_idx[u], node_idx[v], d) for u, v, d in G.edges(data=True)]
        cache = (G, shape, (n, node_data, cpu_totals, cpu_max, cpu_total_norm, is_fn,
                            degrees, degree_norm, proc_delay_norm, cost_cpu_norm, edges))
        G.graph["_obs_static"] = cache
    (n, node_data, cpu_totals, cpu_max, cpu_total_norm, is_fn,
     degrees, degree_norm, proc_delay_norm, cost_cpu_norm, edges) = cache[2]
    t = float(t)
    cpu_frees = np.array([
        _query_sparse(d.get("_cpu_times", [0.0]), d.get("_cpu_values", [d["cpu_total"]]), t)
        for d in node_data
    ], dtype=np.float32)
    cpu_util = np.where(
        cpu_totals > 0, 1.0 - cpu_frees / np.where(cpu_totals > 0, cpu_totals, 1.0), 0.0
    )
    cpu_free_norm = cpu_frees / cpu_max
    avg_bw_util = np.zeros(n, dtype=np.float32)
    for i, j, d in edges:
        bw_total = float(d.get("bw_total", 0.0))
        bw_free = _query_sparse(d.get("_bw_times", [0.0]), d.get("_bw_values", [bw_total]), t)
        util = 1.0 - bw_free / bw_total if bw_total > 0 else 0.0
        avg_bw_util[i] += util
        avg_bw_util[j] += util
    avg_bw_util = np.where(degrees > 0, avg_bw_util / degrees, 0.0)
"""
patch("data/loader.py", FEATURES_OLD, FEATURES_NEW)
 
for expr in (
    "self.bandwidth / max(1e-6, bw_scale)",
    "self.F_k / max(1.0, fk_scale)",
    "(self.deadline - t) / max(1.0, dl_scale)",
    "self.total_cpu_req() / max(1e-6, cpu_scale)",
    "hop_dist_norm",
):
    patch("utils/graph_generator.py",
          f"float(np.clip({expr}, 0.0, 1.0))",
          f"min(1.0, max(0.0, float({expr})))")
 
patch("env/nfv_env.py", """        res_query = self._res_query
        utils = [1.0 - res_query(bt, bv, t) / tot for bt, bv, tot in self._edge_bw_timelines]
""", """        bisect_right = bisect.bisect_right
        utils = [
            1.0 - float(bv[-1] if (len(bt) == 1 or t >= bt[-1]) else bv[max(0, bisect_right(bt, t) - 1)]) / tot
            for bt, bv, tot in self._edge_bw_timelines
        ]
""")
 
 
def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    results, errors = {}, []
    for rel, items in PATCHES.items():
        raw = (root / rel).read_bytes()
        crlf = b"\r\n" in raw
        text = raw.decode("utf-8").replace("\r\n", "\n")
        for old, new, count in items:
            found = text.count(old)
            if found != count:
                errors.append(f"{rel}: expected {count} match(es), found {found}: {old.strip().splitlines()[0]}")
                continue
            text = text.replace(old, new)
        try:
            compile(text, rel, "exec")
        except SyntaxError as e:
            errors.append(f"{rel}: {e}")
        results[rel] = (raw, (text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))
    if errors:
        print("Nothing was modified:")
        print("\n".join(errors))
        sys.exit(1)
    for rel, (raw, out) in results.items():
        (root / (rel + ".bak")).write_bytes(raw)
        (root / rel).write_bytes(out)
        print(f"patched {rel}")
 
 
if __name__ == "__main__":
    main()
 