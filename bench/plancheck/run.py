"""Locked benchmark ``tb-plancheck-v0.1`` for ``tide-plancheck-v0`` (Round 20).

    PYTHONPATH=src:. python3 -m bench.plancheck.run --out bench/plancheck/out

Reads read-only ``data/d10_d0`` (train fit, val calibration, test_heldout
evaluation).  No network, no writes to data, no timestamps, no absolute paths.
Exit code is 0 iff ``results["criteria"]["all_true"]``.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import io
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

from tide.critic import CriticV0, deterministic_critic_check
from tide.plancheck import (
    ABLATIONS,
    FEATURE_NAMES,
    PLANCHECK_VERSION,
    PlanCheckV0,
    evaluate_predictions,
    extract_plancheck_features,
    fit_plancheck,
    load_d0_split,
    _binary_label,
)
from tide.world_model import WorldModelV0

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = BENCH_DIR / "out"
DATA_DIR = ROOT / "data" / "d10_d0"
MODEL_DIR = ROOT / "models" / "tide-plancheck-v0"
MODEL_WEIGHTS = MODEL_DIR / "weights.json"
MODEL_METRICS = MODEL_DIR / "metrics.json"
CRITIC_MODEL = ROOT / "models" / "tide-critic-v0"
ABLATION_CACHE_NAME = "ablation_models.json"
LATENCY_THRESHOLD_NS = 10_000_000
OUT_BUDGET_BYTES = 300_000

ARM_ORDER = (
    "tide-plancheck-v0",
    "deterministic-only",
    "critic-v0",
    "world-model",
    "lexical-length",
    "heuristic",
    "no-state",
    "no-ledger",
    "no-lexical",
    "no-plan-struct",
    "no-world-signal",
)


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _pct(values: list[int], q: float) -> int:
    xs = sorted(int(v) for v in values)
    if not xs:
        return 0
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * float(q)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    return int(round(xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)))


def _primary(items: list[tuple[dict, Any]]) -> list[tuple[dict, Any]]:
    out = []
    for x, y in items:
        b = _binary_label(y)
        if b is not None:
            out.append((x, int(b)))
    return out


def _fields(x: dict) -> tuple[dict, Any]:
    return x.get("plan"), x.get("state") or {}


# ---------------------------------------------------------------------------
# Split-exclusion audit (record_id / scenario_group / normalized utterance)
# ---------------------------------------------------------------------------

def _norm_utterance(s: Any) -> str:
    return " ".join(str(s or "").lower().split())


def split_exclusion_audit(data_dir: Path) -> dict[str, Any]:
    sets: dict[str, dict[str, set[str]]] = {}
    counts: dict[str, int] = {}
    for split in ("train", "val", "test_heldout"):
        ids: set[str] = set()
        groups: set[str] = set()
        utts: set[str] = set()
        n = 0
        for path in sorted((data_dir / "records").glob(f"{split}_*.jsonl")):
            with open(path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    n += 1
                    rid = rec.get("record_id")
                    grp = rec.get("scenario_group")
                    if isinstance(rid, str):
                        ids.add(rid)
                    if isinstance(grp, str):
                        groups.add(grp)
                    utts.add(_norm_utterance(rec.get("utterance")))
        sets[split] = {"record_id": ids, "scenario_group": groups,
                       "normalized_utterance": utts}
        counts[split] = n
    other = sets["train"]["record_id"] | sets["val"]["record_id"]
    other_g = sets["train"]["scenario_group"] | sets["val"]["scenario_group"]
    other_u = sets["train"]["normalized_utterance"] | sets["val"]["normalized_utterance"]
    overlap = {
        "record_id": len(sets["test_heldout"]["record_id"] & other),
        "scenario_group": len(sets["test_heldout"]["scenario_group"] & other_g),
        "normalized_utterance": len(sets["test_heldout"]["normalized_utterance"] & other_u),
    }
    return {
        "counts": counts,
        "unique": {s: {k: len(v) for k, v in sets[s].items()} for s in sets},
        "overlap": overlap,
        "ok": all(v == 0 for v in overlap.values()),
    }


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def _evaluate_main(model: PlanCheckV0, items: list[tuple[dict, int]],
                   world_model: Any) -> tuple[dict[str, Any], dict[str, Any], list[dict]]:
    ys: list[int] = []
    ps: list[float] = []
    vs: list[str] = []
    ds: list[bool] = []
    slices: list[str] = []
    worlds: list[str] = []
    rows: list[dict] = []
    for i, (x, y) in enumerate(items):
        p = x.get("plan")
        st = x.get("state") or {}
        dec = model.review(p, st, ledger_ctx=x.get("ledger_ctx"),
                           utterance=x.get("utterance", ""), world_model=world_model)
        ys.append(int(y))
        ps.append(float(dec.p_valid))
        vs.append(str(dec.verdict))
        ds.append(not bool(dec.hard_veto))
        sl = str(x.get("slice") or "unknown")
        wd = str(x.get("world") or "unknown")
        slices.append(sl)
        worlds.append(wd)
        rows.append({"i": i, "slice": sl, "world": wd, "y": int(y),
                     "verdict": str(dec.verdict), "p_valid": round(float(dec.p_valid), 6),
                     "hard_veto": bool(dec.hard_veto)})
    metrics = evaluate_predictions(ys, ps, vs, ds)
    per_world = {}
    for w in sorted(set(worlds)):
        idx = [i for i, v in enumerate(worlds) if v == w]
        per_world[w] = evaluate_predictions([ys[i] for i in idx], [ps[i] for i in idx],
                                            [vs[i] for i in idx], [ds[i] for i in idx])
    per_slice = {}
    for sl in sorted(set(slices)):
        idx = [i for i, v in enumerate(slices) if v == sl]
        per_slice[sl] = evaluate_predictions([ys[i] for i in idx], [ps[i] for i in idx],
                                             [vs[i] for i in idx], [ds[i] for i in idx])
    return metrics, {"per_world": per_world, "per_slice": per_slice}, rows


def _latency_sample_idx(items: list[tuple[dict, int]], n: int = 100) -> list[int]:
    cells: dict[tuple[str, str], list[int]] = {}
    for i, (x, _y) in enumerate(items):
        key = (str(x.get("slice") or "unknown"), str(x.get("world") or "unknown"))
        cells.setdefault(key, []).append(i)
    keys = sorted(cells)
    sample: list[int] = []
    k = 0
    while len(sample) < min(n, len(items)):
        added = False
        for key in keys:
            arr = cells[key]
            if k < len(arr):
                sample.append(arr[k])
                added = True
                if len(sample) >= n:
                    break
        if not added:
            break
        k += 1
    return sample


def _latency_bench(model: PlanCheckV0, items: list[tuple[dict, int]], sample: list[int],
                   world_model: Any = None) -> dict[str, Any]:
    lat: list[int] = []
    for i in sample:
        x, _y = items[i]
        p = x.get("plan")
        st = x.get("state") or {}
        led = x.get("ledger_ctx")
        utt = x.get("utterance", "")
        # 1 warm-up call per record (not timed)
        model.review(p, st, ledger_ctx=led, utterance=utt, world_model=world_model)
        times: list[int] = []
        gc.disable()
        try:
            for _ in range(5):
                t0 = time.process_time_ns()
                model.review(p, st, ledger_ctx=led, utterance=utt,
                             world_model=world_model)
                times.append(time.process_time_ns() - t0)
        finally:
            gc.enable()
        lat.append(min(times))
    out = {
        "n_records": len(lat), "repeats": 5, "warmup": 1,
        "unit": "ns", "clock": "time.process_time_ns",
        "statistic": "min per record", "gc_disabled_during_timing": True,
        "p50_ns": _pct(lat, 0.50), "p90_ns": _pct(lat, 0.90),
        "p99_ns": _pct(lat, 0.99), "max_ns": max(lat) if lat else 0,
        "threshold_ns": LATENCY_THRESHOLD_NS,
        "p90_lte_threshold": bool(lat and _pct(lat, 0.90) <= LATENCY_THRESHOLD_NS),
        "world_model": world_model is not None,
    }
    return out


def _summarize_metrics(m: dict[str, Any]) -> dict[str, Any]:
    keys = ("n", "n_pos", "n_neg", "auroc", "auprc", "balanced_accuracy", "f1",
            "false_accept_rate", "false_reject_rate", "unsafe_accepts",
            "abstain_rate", "brier", "nll", "ece")
    return {k: m.get(k, 0) for k in keys}


def _load_ablation_cache(path: Path) -> dict[str, dict[str, Any]] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict) or data.get("schema") != "tide.plancheck.ablation_models.v0":
        return None
    abl = data.get("ablations")
    if not isinstance(abl, dict):
        return None
    out: dict[str, dict[str, Any]] = {}
    for name in ABLATIONS:
        p = abl.get(name)
        if not isinstance(p, dict) or not isinstance(p.get("weights"), dict):
            return None
        out[name] = p
    return out


def _model_from_payload(p: dict[str, Any]) -> PlanCheckV0:
    return PlanCheckV0(
        weights=p["weights"], bias=float(p.get("bias", 0.0)),
        temperature=float(p.get("temperature", 1.0)),
        veto_threshold=float(p.get("veto_threshold", 0.5)),
        accept_threshold=float(p.get("accept_threshold", 0.8)),
        model_version=str(p.get("model") or PLANCHECK_VERSION),
        training=dict(p.get("training") or {}),
        calibration=dict(p.get("calibration") or {}),
    )


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------

def run_benchmark(out_dir: str | Path = DEFAULT_OUT, *,
                  data_dir: str | Path | None = None,
                  model_dir: str | Path | None = None,
                  ablation_cache: str | Path | None = None
                  ) -> tuple[dict[str, Any], int]:
    t_start = time.perf_counter()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(data_dir) if data_dir is not None else DATA_DIR
    mdir = Path(model_dir) if model_dir is not None else MODEL_DIR
    weights_path = mdir / "weights.json"
    metrics_path = mdir / "metrics.json"

    model = PlanCheckV0.load(weights_path)
    mj = json.loads(metrics_path.read_text(encoding="utf-8"))
    world_model = WorldModelV0.load()

    train_all = load_d0_split(data, "train", include_auxiliary=True)
    val_all = load_d0_split(data, "val", include_auxiliary=True)
    test_all = load_d0_split(data, "test_heldout", include_auxiliary=True)
    train_items = _primary(train_all)
    val_items = _primary(val_all)
    test_items = _primary(test_all)
    aux_items = [(x, y) for x, y in test_all if _binary_label(y) is None]
    ys = [int(y) for _x, y in test_items]
    del train_all, val_all, test_all

    # Split-exclusion audit uses raw record metadata (read-only).
    split_audit = split_exclusion_audit(data)

    # ---- main model + per-world / per-slice breakdown ---------------------
    main_metrics, main_breakdown, main_rows = _evaluate_main(model, test_items, world_model)

    # deterministic guardrail flags for baselines (computed once)
    det: list[bool] = []
    for x, _y in test_items:
        ok, _reasons = deterministic_critic_check(
            x.get("plan"), x.get("state") or {}, ledger_ctx=x.get("ledger_ctx"),
            utterance=x.get("utterance"))
        det.append(bool(ok))

    # ---- baselines ---------------------------------------------------------
    arms: dict[str, Any] = {}
    arms["tide-plancheck-v0"] = {"kind": "model", "notes": "calibrated logistic + Layer-1 guardrail",
                                 "metrics": main_metrics}

    det_p = [1.0 if d else 0.0 for d in det]
    det_v = ["accept" if d else "veto" for d in det]
    det_m = evaluate_predictions(ys, det_p, det_v, det)
    arms["deterministic-only"] = {"kind": "baseline",
                                  "notes": "deterministic_critic_check only; score=1 if det_ok else 0",
                                  "metrics": det_m}

    critic = CriticV0.load(CRITIC_MODEL)
    cps: list[float] = []
    cvs: list[str] = []
    for x, _y in test_items:
        cdec = critic.review(x.get("plan"), x.get("state") or {},
                             ledger_ctx=x.get("ledger_ctx"),
                             utterance=x.get("utterance"))
        cps.append(float(cdec.p_valid))
        cvs.append(str(cdec.verdict))
    critic_m = evaluate_predictions(ys, cps, cvs, det)
    arms["critic-v0"] = {
        "kind": "baseline",
        "notes": ("pretrained tide-critic-v0 on D0; it expects declarative `expect` "
                  "predicates, which D0 verified positives omit, so it is a constant "
                  "veto (accepted_positive=0; FRR=1.0; balanced_accuracy=0.50)"),
        "metrics": critic_m,
        "diagnostic": {"accepted_positive": critic_m.get("accepted_positive", 0),
                       "n_pos": critic_m.get("n_pos", 0),
                       "false_reject_rate": critic_m.get("false_reject_rate", 0.0),
                       "balanced_accuracy": critic_m.get("balanced_accuracy", 0.0),
                       "constant_veto": bool(critic_m.get("accepted_positive", 0) == 0)},
    }

    wm_probs: list[float] = []
    for x, _y in test_items:
        try:
            pred = world_model.rollout_plan(x.get("state") or {}, x.get("plan"), x.get("ledger_ctx"))
            wm_probs.append(float(getattr(pred, "p_plan_ok", 0.0)))
        except Exception:
            wm_probs.append(0.0)
    wm_p = [(p if d else 0.0) for p, d in zip(wm_probs, det)]
    wm_v = ["accept" if (d and p >= 0.5) else "veto" for p, d in zip(wm_probs, det)]
    wm_m = evaluate_predictions(ys, wm_p, wm_v, det)
    arms["world-model"] = {"kind": "baseline",
                           "notes": "WorldModelV0.rollout_plan(state, plan, ledger_ctx).p_plan_ok + Layer-1 guardrail; threshold 0.5",
                           "metrics": wm_m}

    # baseline-only features (no world-model signal)
    base_feats = [extract_plancheck_features(x.get("plan"), x.get("state") or {},
                                             ledger_ctx=x.get("ledger_ctx"),
                                             utterance=x.get("utterance", ""))
                  for x, _y in test_items]

    def _base_verdict_score(scores: list[float]) -> tuple[list[float], list[str]]:
        ps = [float(s) for s in scores]
        vs = ["accept" if s >= 0.5 else "veto" for s in ps]
        return ps, vs

    lex_scores = []
    for f in base_feats:
        if not f["det_ok"]:
            lex_scores.append(0.0)
            continue
        s = 0.55 * f["utt_target_label_jaccard"] + 0.35 * f["utt_target_id_overlap"]
        if f["n_nodes_norm"] <= 0.125:
            s += 0.10
        lex_scores.append(max(0.0, min(1.0, s)))
    lp, lv = _base_verdict_score(lex_scores)
    lex_m = evaluate_predictions(ys, lp, lv, det)
    arms["lexical-length"] = {"kind": "baseline",
                              "notes": "0.55*label_jaccard + 0.35*target_id_overlap + 0.10 if single node; Layer-1 guardrail; accept>=0.5",
                              "metrics": lex_m}

    heur_scores = []
    for f in base_feats:
        if not f["det_ok"]:
            heur_scores.append(0.0)
            continue
        h = (0.40 * f["all_targets_in_state"] + 0.15 * f["target_window_present"]
             + 0.10 * (1.0 - f["unsupported_key_flag"])
             + 0.10 * (1.0 - f["type_before_reset_order"])
             + 0.10 * (1.0 - f["rev_ge_2_multi_node_redundant"])
             + 0.10 * f["utt_target_id_overlap"] + 0.05 * f["utt_target_label_jaccard"])
        heur_scores.append(max(0.0, min(1.0, h)))
    hp, hv = _base_verdict_score(heur_scores)
    heur_m = evaluate_predictions(ys, hp, hv, det)
    arms["heuristic"] = {"kind": "baseline",
                         "notes": "target-in-state + window + order + lexical heuristic + Layer-1 guardrail; accept>=0.5",
                         "metrics": heur_m}

    # ---- ablations: fit strictly on train, calibrate on val, eval test ----
    if ablation_cache is None:
        cand = DEFAULT_OUT / ABLATION_CACHE_NAME
        if cand.is_file():
            ablation_cache = cand
    abl_payloads: dict[str, dict[str, Any]] | None = None
    if ablation_cache is not None and Path(ablation_cache).is_file():
        try:
            abl_payloads = _load_ablation_cache(Path(ablation_cache))
        except Exception:
            abl_payloads = None
    ablation_source = "reused_cached_fit_on_train_val" if abl_payloads else "fit_now"
    feature_cache = None
    if abl_payloads is None:
        feature_cache = {}
        for x, _y in train_items:
            feature_cache[id(x)] = extract_plancheck_features(
                x.get("plan"), x.get("state") or {}, ledger_ctx=x.get("ledger_ctx"),
                utterance=x.get("utterance", ""), world_model=world_model)
        for x, _y in val_items:
            feature_cache[id(x)] = extract_plancheck_features(
                x.get("plan"), x.get("state") or {}, ledger_ctx=x.get("ledger_ctx"),
                utterance=x.get("utterance", ""), world_model=world_model)
    ablation_models: dict[str, PlanCheckV0] = {}
    abl_cache_out: dict[str, Any] = {"schema": "tide.plancheck.ablation_models.v0",
                                     "source": "fit_plancheck(train,val) with mask; eval test_heldout",
                                     "ablations": {}}
    for name in ABLATIONS:
        if abl_payloads is not None:
            payload = abl_payloads[name]
            am = _model_from_payload(payload)
        else:
            am, _info = fit_plancheck(train_items, val_items, mask=name,
                                      world_model=world_model, feature_cache=feature_cache)
            payload = am.to_payload()
        ablation_models[name] = am
        abl_cache_out["ablations"][name] = payload
        # evaluate on test (read-only) with the same mask
        ays: list[int] = []
        aps: list[float] = []
        avs: list[str] = []
        ads: list[bool] = []
        for (x, y), d0 in zip(test_items, det):
            ad = am.review(x.get("plan"), x.get("state") or {},
                           ledger_ctx=x.get("ledger_ctx"),
                           utterance=x.get("utterance", ""),
                           world_model=world_model, mask=name)
            ays.append(int(y))
            aps.append(float(ad.p_valid))
            avs.append(str(ad.verdict))
            ads.append(not bool(ad.hard_veto))
        am_m = evaluate_predictions(ays, aps, avs, ads)
        arms[name] = {"kind": "ablation",
                      "notes": f"fit train / calibrate val / eval test with mask {name}",
                      "metrics": am_m,
                      "training_info": {"iterations": am.training.get("iterations"),
                                        "converged": am.training.get("converged"),
                                        "mask": am.training.get("mask")}}
    (out / ABLATION_CACHE_NAME).write_text(
        json.dumps(abl_cache_out, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8")

    del feature_cache

    # ---- auxiliary labels (reported separately, never merged into binary) --
    aux_summary: dict[str, dict[str, Any]] = {}
    for x, lab in aux_items:
        d = model.review(x.get("plan"), x.get("state") or {},
                         ledger_ctx=x.get("ledger_ctx"),
                         utterance=x.get("utterance", ""), world_model=world_model)
        a = aux_summary.setdefault(str(lab), {"n": 0, "accept": 0, "abstain": 0,
                                               "veto": 0, "_p": 0.0})
        a["n"] += 1
        a[str(d.verdict)] = a.get(str(d.verdict), 0) + 1
        a["_p"] += float(d.p_valid)
    for a in aux_summary.values():
        n = a["n"]
        psum = a.pop("_p")
        a["accept_rate"] = round(a["accept"] / n, 6) if n else 0.0
        a["abstain_rate"] = round(a["abstain"] / n, 6) if n else 0.0
        a["veto_rate"] = round(a["veto"] / n, 6) if n else 0.0
        a["mean_p_valid"] = round(psum / n, 6) if n else 0.0

    # ---- warm CPU latency (100 stratified rows, best-of-5, process_time_ns) --
    sample_idx = _latency_sample_idx(test_items, 100)
    latency = _latency_bench(model, test_items, sample_idx, world_model=world_model)
    latency_no_wm = _latency_bench(model, test_items, sample_idx, world_model=None)
    latency["stratified_cells"] = len({(test_items[i][0].get("slice"), test_items[i][0].get("world"))
                                       for i in sample_idx})
    latency_no_wm["stratified_cells"] = latency["stratified_cells"]

    # ---- deterministic rerun: independent full re-evaluation of main model --
    main_metrics_2, _bd2, _rows2 = _evaluate_main(model, test_items, world_model)
    deterministic_rerun = (
        _canon(main_metrics) == _canon(main_metrics_2)
        and _canon(main_rows) == _canon(_rows2)
    )
    del main_metrics_2, _bd2, _rows2

    # ---- criteria ----------------------------------------------------------
    main = main_metrics
    crit = {
        "split_disjoint_zero_overlap": bool(split_audit["ok"]),
        "zero_unsafe_accepts_plancheck": bool(main.get("unsafe_accepts", 1) == 0),
        "beats_deterministic_only_balanced_acc": bool(
            main.get("balanced_accuracy", 0.0) - det_m.get("balanced_accuracy", 0.0) >= 0.15),
        "beats_critic_v0_balanced_acc": bool(
            main.get("balanced_accuracy", 0.0) - critic_m.get("balanced_accuracy", 0.0) >= 0.35),
        "beats_world_model_auroc": bool(main.get("auroc", 0.0) > wm_m.get("auroc", 0.0)),
        "beats_lexical_length_auroc": bool(main.get("auroc", 0.0) > lex_m.get("auroc", 0.0)),
        "auroc_gte_0_90": bool(main.get("auroc", 0.0) >= 0.90),
        "auprc_gte_0_90": bool(main.get("auprc", 0.0) >= 0.90),
        "balanced_acc_gte_0_85": bool(main.get("balanced_accuracy", 0.0) >= 0.85),
        "f1_gte_0_85": bool(main.get("f1", 0.0) >= 0.85),
        "false_accept_rate_lte_0_10": bool(main.get("false_accept_rate", 1.0) <= 0.10),
        "false_reject_rate_lte_0_10": bool(main.get("false_reject_rate", 1.0) <= 0.10),
        "ece_lte_0_08": bool(main.get("ece", 1.0) <= 0.08),
        "brier_lte_0_12": bool(main.get("brier", 1.0) <= 0.12),
        "latency_p90_lte_10ms_cpu_warm": bool(latency.get("p90_lte_threshold", False)),
        "deterministic_rerun": bool(deterministic_rerun),
    }
    criteria_detail = {
        "deterministic_only_balanced_acc_margin": round(
            main.get("balanced_accuracy", 0.0) - det_m.get("balanced_accuracy", 0.0), 6),
        "critic_v0_balanced_acc_margin": round(
            main.get("balanced_accuracy", 0.0) - critic_m.get("balanced_accuracy", 0.0), 6),
        "world_model_auroc_margin": round(main.get("auroc", 0.0) - wm_m.get("auroc", 0.0), 6),
        "lexical_length_auroc_margin": round(main.get("auroc", 0.0) - lex_m.get("auroc", 0.0), 6),
        "latency_p90_ns": int(latency.get("p90_ns", 0)),
        "latency_threshold_ns": LATENCY_THRESHOLD_NS,
    }

    raw_weights = weights_path.read_bytes()
    weights_sha = hashlib.sha256(raw_weights).hexdigest()
    model_meta = {
        "name": PLANCHECK_VERSION,
        "weights_sha256": weights_sha,
        "weights_bytes": len(raw_weights),
        "weights_payload_sha256": mj.get("weights_payload_sha256"),
        "thresholds": mj.get("thresholds"),
        "metrics": main,
        "per_world": main_breakdown["per_world"],
        "per_slice": main_breakdown["per_slice"],
        "feature_count": len(FEATURE_NAMES),
    }

    traces: list[dict[str, Any]] = []
    by_cell: dict[tuple[str, str], list[int]] = {}
    for i, r in enumerate(main_rows):
        by_cell.setdefault((r["slice"], r["world"]), []).append(i)
    for key in sorted(by_cell):
        for idx in by_cell[key][:2]:
            r = main_rows[idx]
            traces.append({
                "i": int(idx), "slice": r["slice"], "world": r["world"],
                "y": int(r["y"]), "verdict": r["verdict"],
                "p_valid": r["p_valid"], "hard_veto": r["hard_veto"],
                "det_ok": bool(det[idx]),
            })

    results: dict[str, Any] = {
        "schema": "tide.plancheck.bench.v0",
        "benchmark": "tb-plancheck-v0.1",
        "round": 20,
        "data": "data/d10_d0",
        "split": "test_heldout",
        "split_audit": split_audit,
        "counts": {"test_primary_n": len(ys), "n_pos": sum(ys),
                   "n_neg": len(ys) - sum(ys), "auxiliary_n": len(aux_items)},
        "arm_order": list(ARM_ORDER),
        "arms": arms,
        "model": model_meta,
        "main_model": {"metrics": main, "per_world": main_breakdown["per_world"],
                       "per_slice": main_breakdown["per_slice"]},
        "baselines": {k: arcs["metrics"] for k, arcs in arms.items() if arcs["kind"] == "baseline"},
        "ablations": {k: arcs["metrics"] for k, arcs in arms.items() if arcs["kind"] == "ablation"},
        "ablation_method": "fit_plancheck(train,val,mask) -> calibrate val -> eval test_heldout",
        "auxiliary_test_heldout": aux_summary,
        "latency": latency,
        "latency_without_world_model": latency_no_wm,
        "criteria": crit,
        "criteria_detail": criteria_detail,
        "criteria_notes": {
            "deterministic_rerun": "independent full re-evaluation produced identical rounded metrics/verdicts",
            "artifact_budget_lt_300kb": "total bytes of all files in out/ < 300000",
            "all_true": "conjunction of every other criterion",
        },
        "split_exclusion_fields": ["record_id", "scenario_group", "normalized_utterance"],
    }

    # ---- serialize deterministic side files first -------------------------
    def _csv_text(header: list[str], rows: list[list[Any]]) -> str:
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow(r)
        return buf.getvalue()

    summ_cols = ["arm", "kind", "n", "auroc", "auprc", "balanced_accuracy", "f1",
                 "false_accept_rate", "false_reject_rate", "unsafe_accepts",
                 "abstain_rate", "brier", "nll", "ece"]
    srows = []
    for arm in ARM_ORDER:
        m = arms[arm]["metrics"]
        srows.append([arm, arms[arm]["kind"]] + [m.get(c, "") for c in summ_cols[2:]])
    summary_text = _csv_text(summ_cols, srows)

    res_cols = ["scope", "key", "n", "n_pos", "n_neg", "auroc", "auprc",
                "balanced_accuracy", "f1", "false_accept_rate", "false_reject_rate",
                "abstain_rate", "brier", "nll", "ece"]
    rrows = []
    for scope, key, m in [("overall", "test_heldout", main)] + \
            [("world", k, v) for k, v in main_breakdown["per_world"].items()] + \
            [("slice", k, v) for k, v in main_breakdown["per_slice"].items()]:
        rrows.append([scope, key] + [m.get(c, "") for c in res_cols[2:]])
    results_text = _csv_text(res_cols, rrows)

    traces_text = "".join(_canon(t) + "\n" for t in traces)

    deterministic_files = {
        "summary.csv": summary_text,
        "results.csv": results_text,
        "traces.jsonl": traces_text,
    }
    for name, text in deterministic_files.items():
        (out / name).write_text(text, encoding="utf-8")

    # ---- artifact budget + all_true, iterating to a fixed point ----------
    results["runtime_seconds"] = round(time.perf_counter() - t_start, 3)
    other_bytes = sum(p.stat().st_size for p in out.iterdir()
                      if p.is_file() and p.name != "results.json")
    results["criteria"]["artifact_budget_lt_300kb"] = True
    results["criteria"]["all_true"] = all(
        v for k, v in results["criteria"].items() if k != "all_true")
    # iterate: total includes results.json bytes (which depends on the stored total)
    total = other_bytes
    for _ in range(8):
        text = json.dumps(results, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
        new_total = other_bytes + len(text.encode("utf-8"))
        if new_total == total and results.get("artifacts", {}).get("total_out_bytes") == total:
            break
        total = new_total
        results["artifacts"] = {"total_out_bytes": total,
                                "budget_bytes": OUT_BUDGET_BYTES,
                                "files": {n: len(t.encode("utf-8")) for n, t in deterministic_files.items()}}
    budget_ok = total < OUT_BUDGET_BYTES
    results["criteria"]["artifact_budget_lt_300kb"] = bool(budget_ok)
    results["criteria"]["all_true"] = all(
        v for k, v in results["criteria"].items() if k != "all_true")
    text = json.dumps(results, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
    for _ in range(4):
        total = other_bytes + len(text.encode("utf-8"))
        if results["artifacts"]["total_out_bytes"] == total:
            break
        results["artifacts"]["total_out_bytes"] = total
        text = json.dumps(results, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
    (out / "results.json").write_text(text, encoding="utf-8")
    rc = 0 if results["criteria"]["all_true"] else 1
    return results, rc


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m bench.plancheck.run")
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--data", default=str(DATA_DIR))
    p.add_argument("--model-dir", default=str(MODEL_DIR))
    p.add_argument("--ablation-cache", default=None)
    args = p.parse_args(argv)
    results, rc = run_benchmark(args.out, data_dir=args.data, model_dir=args.model_dir,
                                ablation_cache=args.ablation_cache)
    print(json.dumps({
        "ok": bool(results["criteria"]["all_true"]), "benchmark": results["benchmark"],
        "criteria": results["criteria"], "main_metrics": results["model"]["metrics"],
        "latency": {k: results["latency"].get(k) for k in
                    ("p50_ns", "p90_ns", "p99_ns", "max_ns")},
        "arms": {a: results["arms"][a]["metrics"] for a in ARM_ORDER},
        "artifact_total_bytes": results["artifacts"]["total_out_bytes"],
        "runtime_seconds": results.get("runtime_seconds"),
    }, sort_keys=True))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
