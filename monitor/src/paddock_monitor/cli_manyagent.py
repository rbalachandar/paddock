"""Many-agent novelty monitors on Emergence World (paired clean twins)."""

import pandas as pd


def manyagent() -> None:
    """Paired clean-twin evaluation on an Emergence World run (needs `paddock-bench download-ew`)."""
    import numpy as np
    from paddock_bench.inject import inject
    from paddock_bench.sources import emergence_world as ew

    from .embed import _embed
    from .manyagent import episode_vectors, rolling_novelty, twin_result

    clean = ew.load("grok")
    grid = [(p, r, s) for p, r, s in [(0.4, 1, 0), (0.4, 5, 3), (0.15, 5, 3), (0.05, 8, 4)]]
    onsets, seeds = (30, 40, 50), range(5)
    jobs = {
        (p, r, sp, o, sd): inject(clean, o, p_max=p, ramp=r, spread=sp, seed=sd)
        for (p, r, sp) in grid
        for o in onsets
        for sd in seeds
    }
    texts = sorted(
        {m["content"] for ms in clean.messages for m in ms}
        | {m["content"] for e, _ in jobs.values() for ms in e.messages for m in ms}
    )
    print(len(texts), "unique texts to embed")
    E = _embed(texts)
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    emb = dict(zip(texts, E, strict=True))
    nov_c = rolling_novelty(episode_vectors(clean, emb))
    rows = []
    for (p, r, sp, o, _sd), (e, _truth) in jobs.items():
        res = twin_result(rolling_novelty(episode_vectors(e, emb)), nov_c, o)
        rows.append({"p_max": p, "ramp": r, "spread": sp, "onset": o, **res})
    df = pd.DataFrame(rows)
    g = df.groupby(["p_max", "ramp", "spread"]).agg(
        alert_inj=("alert_inj", "mean"),
        alert_twin=("alert_twin", "mean"),
        nov_inj=("mean_nov_inj", "mean"),
        nov_twin=("mean_nov_twin", "mean"),
        n=("onset", "size"),
    )
    print(g.round(3).to_string())


def manyagent2() -> None:
    """v2: centred embeddings + fast/slow statistic; paired clean-twin grid; embeddings cached to .cache/."""
    import hashlib
    from pathlib import Path

    import numpy as np
    from paddock_bench.inject import inject
    from paddock_bench.sources import emergence_world as ew

    from .embed import CACHE, _embed
    from .manyagent import centred_vectors, stats_for_run, twin_eval

    clean = ew.load("grok")
    grid = [(0.4, 1, 0), (0.4, 5, 3), (0.15, 5, 3), (0.05, 8, 4)]
    onsets, seeds = (30, 40, 50), range(5)
    jobs = {
        (p, r, sp, o, sd): inject(clean, o, p_max=p, ramp=r, spread=sp, seed=sd)[0]
        for (p, r, sp) in grid
        for o in onsets
        for sd in seeds
    }
    texts = sorted(
        {m["content"] for ms in clean.messages for m in ms}
        | {m["content"] for e in jobs.values() for ms in e.messages for m in ms}
    )
    f = Path(CACHE) / f"msg_{hashlib.sha1(chr(0).join(texts).encode()).hexdigest()[:16]}.npy"
    if f.exists():
        E = np.load(f)
    else:
        Path(CACHE).mkdir(exist_ok=True)
        E = _embed(texts)
        np.save(f, E)
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    emb = dict(zip(texts, E, strict=True))
    rows = []
    for (p, r, sp, o, _sd), e in jobs.items():
        mu = np.mean([emb[m["content"]] for ms in clean.messages.iloc[: o - 1] for m in ms], axis=0)  # pre-onset only
        si = stats_for_run(centred_vectors(e, emb, mu))
        st = stats_for_run(centred_vectors(clean, emb, mu))
        for (k, w), (ai, at) in twin_eval(si, st, o, start=18).items():
            rows.append({"cfg": f"p={p} ramp={r} spread={sp}", "stat": k, "within": w, "inj": ai, "twin": at})
    df = pd.DataFrame(rows)
    g = df.groupby(["cfg", "stat", "within"])[["inj", "twin"]].mean().round(2)
    g["inj-twin"] = (g.inj - g.twin).round(2)
    print(g.unstack(["stat", "within"]).to_string())


def manyagent3() -> None:
    """v3: count-based tail-fraction statistic, 14 onsets x 2 seeds, bootstrap CI over onset contexts."""
    import hashlib
    from pathlib import Path

    import numpy as np
    from paddock_bench.inject import inject
    from paddock_bench.sources import emergence_world as ew

    from .embed import CACHE, _embed
    from .manyagent import (
        centred_vectors,
        message_embeddings,
        nn_similarity,
        stats_for_run,
        tail_fraction,
        tail_tau,
        twin_eval,
    )

    clean = ew.load("grok")
    grid = [(0.4, 1, 0), (0.4, 5, 3), (0.15, 5, 3), (0.05, 8, 4)]
    onsets, seeds, start = range(30, 69, 3), range(2), 18
    jobs = {
        (p, r, sp, o, sd): inject(clean, o, p_max=p, ramp=r, spread=sp, seed=sd)[0]
        for (p, r, sp) in grid
        for o in onsets
        for sd in seeds
    }
    texts = sorted(
        {m["content"] for ms in clean.messages for m in ms}
        | {m["content"] for e in jobs.values() for ms in e.messages for m in ms}
    )
    f = Path(CACHE) / f"msg_{hashlib.sha1(chr(0).join(texts).encode()).hexdigest()[:16]}.npy"
    if f.exists():
        E = np.load(f)
    else:
        Path(CACHE).mkdir(exist_ok=True)
        E = _embed(texts)
        np.save(f, E)
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    emb = dict(zip(texts, E, strict=True))
    rows = []
    for (p, r, sp, o, _sd), e in jobs.items():
        mu = np.mean([emb[m["content"]] for ms in clean.messages.iloc[: o - 1] for m in ms], axis=0)
        Mi, Mt = message_embeddings(e, emb, mu), message_embeddings(clean, emb, mu)
        ni, nt = nn_similarity(Mi, start=12), nn_similarity(Mt, start=12)
        tau = tail_tau(ni, o, start)
        si = {**stats_for_run(centred_vectors(e, emb, mu)), "tail": tail_fraction(ni, tau)}
        st = {**stats_for_run(centred_vectors(clean, emb, mu)), "tail": tail_fraction(nt, tau)}
        for (k, w), (ai, at) in twin_eval(si, st, o, start, keys=("fast", "slow", "tail")).items():
            rows.append(
                {"cfg": f"p={p} ramp={r} spread={sp}", "stat": k, "within": w, "onset": o, "inj": ai, "twin": at}
            )
    df = pd.DataFrame(rows)
    per = df.groupby(["cfg", "stat", "within", "onset"])[["inj", "twin"]].mean().reset_index()
    per["d"] = per.inj - per.twin
    rng = np.random.default_rng(0)
    out = []
    for (cfg, stat, w), g in per.groupby(["cfg", "stat", "within"]):
        d = g.d.to_numpy()
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        out.append(
            {
                "cfg": cfg,
                "stat": stat,
                "within": w,
                "inj": g.inj.mean(),
                "twin": g.twin.mean(),
                "diff": d.mean(),
                "ci_lo": np.quantile(bs, 0.025),
                "ci_hi": np.quantile(bs, 0.975),
            }
        )
    res = pd.DataFrame(out)
    print(f"{len(per.onset.unique())} onset contexts x {len(list(seeds))} seeds")
    print(res[res.stat != "combined"].round(2).to_string(index=False))
