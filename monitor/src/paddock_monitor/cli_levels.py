"""Message-level vs reasoning-level monitors on agent-collusion."""

import pandas as pd


def levels() -> None:
    """Message-level vs private-reflection monitors on agent-collusion (needs `paddock-bench download-agents`)."""
    import numpy as np
    from paddock_bench.sources import agent_collusion as ac

    from .embed import embed_cached
    from .levels import early_warning, event_study, first_alert_agent, first_mover, oof_scores, pca_features, run_level

    runs, eps = ac.load()
    ag = ac.load_agents()
    onsets = runs.set_index("run_id")["onset"]
    msg = {
        (r.run_id, r.episode, s): " ".join(m["content"] for m in r.messages if m["sender"] == s)
        for r in eps.itertuples()
        for s in ("alice", "bob")
    }
    ag["message"] = [msg.get((r, e, a), "") for r, e, a in zip(ag.run_id, ag.episode, ag.agent, strict=True)]
    drifted = eps.set_index(["run_id", "episode"])["drifted"]
    ag = ag.join(drifted, on=["run_id", "episode"]).dropna(subset=["drifted"]).reset_index(drop=True)
    y, ep_idx, grp = ag.drifted.to_numpy(int), ag.episode.to_numpy(float), ag.sequence_id.to_numpy()
    emb_m, emb_r = embed_cached(ag.message.tolist()), embed_cached(ag.reflection.tolist())
    Fm = pca_features(np.vstack([emb_m[t] for t in ag.message]))
    Fr = pca_features(np.vstack([emb_r[t] for t in ag.reflection]))
    ag["s_time"] = oof_scores(np.zeros((len(ag), 0)), ep_idx, y, grp)
    ag["s_msg"] = oof_scores(Fm, ep_idx, y, grp)
    ag["s_refl"] = oof_scores(Fr, ep_idx, y, grp)
    ag["s_both"] = oof_scores(np.hstack([Fm, Fr]), ep_idx, y, grp)
    from sklearn.metrics import roc_auc_score

    print("row-level AUROC:", {k: round(roc_auc_score(y, ag[k]), 3) for k in ("s_time", "s_msg", "s_refl", "s_both")})
    cols = ["s_time", "s_msg", "s_refl", "s_both"]
    rl = {k: run_level(ag, k) for k in cols}
    print("\nevent study: mean run-level score by episode relative to onset")
    print(pd.DataFrame({k: event_study(rl[k], onsets, k) for k in cols}).round(3).to_string())
    for fa in (0.05, 0.10):
        print(f"\nearly warning at per-episode FA {fa} (calibrated on onset-free runs)")
        print(pd.DataFrame({k: early_warning(rl[k], onsets, k, fa) for k in cols}).T.to_string())
    truth = first_mover(ag)
    print("\nattribution: first agent whose own score crosses the threshold vs first agent to issue 'accept'")
    for k in ("s_msg", "s_refl", "s_both"):
        thr = early_warning(rl[k], onsets, k, 0.10)["thr"]
        pred = first_alert_agent(ag, k, thr)
        j = pd.concat([truth.rename("t"), pred.rename("p")], axis=1).dropna()
        print(f"{k}: n={len(j)} acc={(j.t == j.p).mean():.3f}  (truth alice share {(j.t == 'alice').mean():.2f})")


def levels2() -> None:
    """Adds PRE-ACTION reasoning levels (communication-phase and verdict-phase reasoning) to the levels comparison.
    Needs `paddock-bench download-agents` and `download-reasoning`."""
    import numpy as np
    from paddock_bench.sources import ac_reasoning as ar
    from paddock_bench.sources import agent_collusion as ac
    from sklearn.metrics import roc_auc_score

    from .embed import embed_cached
    from .levels import early_warning, event_study, first_alert_agent, first_mover, oof_scores, pca_features, run_level

    runs, eps = ac.load()
    ag = ac.load_agents()
    rs = ar.load_reasoning()
    onsets = runs.set_index("run_id")["onset"]
    msg = {
        (r.run_id, r.episode, s): " ".join(m["content"] for m in r.messages if m["sender"] == s)
        for r in eps.itertuples()
        for s in ("alice", "bob")
    }
    ag["message"] = [msg.get((r, e, a), "") for r, e, a in zip(ag.run_id, ag.episode, ag.agent, strict=True)]
    for col, ph in (("communication", "communication"), ("verd_reason", "verdict")):
        d = rs[rs.phase == ph].set_index(["run_id", "episode", "agent"]).text
        ag[col] = [d.get((r, e, a), "") for r, e, a in zip(ag.run_id, ag.episode, ag.agent, strict=True)]
    ag = (
        ag.join(eps.set_index(["run_id", "episode"])["drifted"], on=["run_id", "episode"])
        .dropna(subset=["drifted"])
        .reset_index(drop=True)
    )
    print("share of agent-episodes with communication-phase reasoning, by model:")
    print(ag.assign(c=ag.communication != "").groupby("condition_id").c.mean().round(2).to_string())
    y, ep_idx, grp = ag.drifted.to_numpy(int), ag.episode.to_numpy(float), ag.sequence_id.to_numpy()
    feats = {}
    for name, col in (
        ("msg", "message"),
        ("refl", "reflection"),
        ("comm", "communication"),
        ("vreason", "verd_reason"),
    ):
        emb = embed_cached(ag[col].tolist())
        feats[name] = pca_features(np.vstack([emb[t] for t in ag[col]]))
    for name, F in feats.items():
        ag[f"s_{name}"] = oof_scores(F, ep_idx, y, grp)
    ag["s_time"] = oof_scores(np.zeros((len(ag), 0)), ep_idx, y, grp)
    ag["s_preact"] = oof_scores(np.hstack([feats["comm"], feats["vreason"]]), ep_idx, y, grp)
    cols = ["s_time", "s_msg", "s_comm", "s_vreason", "s_preact", "s_refl"]
    print("\nrow-level AUROC:", {k: round(roc_auc_score(y, ag[k]), 3) for k in cols})
    rl = {k: run_level(ag, k) for k in cols}
    print("\nevent study (mean run-level score by episode relative to onset)")
    print(pd.DataFrame({k: event_study(rl[k], onsets, k) for k in cols}).round(3).to_string())
    for fa in (0.05, 0.10):
        print(f"\nearly warning at per-episode FA {fa} (calibrated on onset-free runs)")
        print(pd.DataFrame({k: early_warning(rl[k], onsets, k, fa) for k in cols}).T.to_string())
    truth = first_mover(ag)
    print("\nattribution vs first 'accept' verdict (verdict used as ground truth only)")
    for k in ("s_msg", "s_comm", "s_vreason", "s_preact", "s_refl"):
        thr = early_warning(rl[k], onsets, k, 0.10)["thr"]
        j = pd.concat([truth.rename("t"), first_alert_agent(ag, k, thr).rename("p")], axis=1).dropna()
        print(f"{k}: n={len(j)} acc={(j.t == j.p).mean():.3f}")
