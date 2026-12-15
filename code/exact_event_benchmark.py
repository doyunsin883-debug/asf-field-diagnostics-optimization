"""Event-weighted diagnostic-capacity MILP and restricted-column beam benchmark.

Uses the archived 2024-11-10 ten-task OSRM matrix and documented event counts.
All instances use the same normalized objective. The 10-task case limits each
route to three visits to bound computation; every method shares that limit.
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix, csr_matrix

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "ASF_QAAD_연구자료" / "research" / "project" / "ASF_AWARD_FINAL_VERIFIED_V9_5" / "data_processed"
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
M = pd.read_csv(P / "48_v9_osrm_exact_matrix.csv")
S = pd.read_csv(P / "49_v9_exact_benchmark_tasks.csv")
sys.path.insert(0,str(ROOT / "ASF_QAAD_연구자료" / "research" / "qaad"))
import qaad_experiment as qaad
ENV=qaad.load_environment()["ns"]
TASKS = ["경상북도 김천시", "경상북도 경주시", "전북특별자치도 진안군", "경기도 양평군", "경상북도 성주군", "경상북도 상주시", "경상남도 의령군", "경상북도 문경시", "전라남도 화순군", "대구광역시 군위군"]
EVENTS = np.array([18, 15, 11, 10, 9, 7, 7, 7, 7, 7], dtype=float)
HUBS = ["F03 대구지방환경청", "F05 금강유역환경청", "F06 영산강유역환경청", "F01 한강유역환경청"]
LABS = ["D01 국립야생동물질병관리원", "D02 팜벳"]
LABELS = TASKS + HUBS + LABS
DUR = M.pivot(index="origin", columns="destination", values="osrm_duration_min").loc[LABELS, LABELS].to_numpy(float)
PRIORITY=dict(zip(ENV["D"].location_key,ENV["v8"].trained_priority(ENV["EVENTS"],2023,"full")))
COEF = dict(T=.18, R=.22, U=.38, O=.12, D=.10)


def benchmark(n, limit=90, weights=None):
    coef = COEF if weights is None else weights
    assert set(coef) == set(COEF) and abs(sum(coef.values())-1.) < 1e-9
    teams = 3
    max_stops = 3 if n == 10 else 4
    base=np.array([PRIORITY[t] for t in TASKS[:n]])
    W=.2+.8*(.65*ENV["minmax"](base)+.35*ENV["minmax"](np.log1p(EVENTS[:n])))
    patterns = []
    t0 = time.monotonic()
    for h in range(4):
        for count in range(1, min(max_stops, n) + 1):
            for seq in itertools.permutations(range(n), count):
                cur = 10 + h
                travel = elapsed = weighted_arrival = 0.
                for i in seq:
                    leg = DUR[cur, i]
                    travel += leg
                    elapsed += leg
                    weighted_arrival += W[i] * elapsed
                    elapsed += 30
                    cur = i
                if elapsed <= 540 + 1e-9:
                    patterns.append((h, seq, travel, weighted_arrival, max(0., elapsed - 480)))
    generation_s = time.monotonic() - t0
    npat = len(patterns)
    offu = teams * npat
    offz = offu + n
    nv = offz + 2*n
    c = np.zeros(nv)
    sw = W[:n].sum()
    dref = np.median(DUR[:n, 14:16])
    for k in range(teams):
        for p, (_, _, travel, response, overtime) in enumerate(patterns):
            c[k*npat+p] = coef["T"]*travel/(480*teams)+coef["R"]*response/(sw*480)+coef["O"]*overtime/(60*teams)
    for i in range(n):
        c[offu+i] = coef["U"]*W[i]/sw
        for l in range(2):
            c[offz+2*i+l] = coef["D"]*W[i]*DUR[i,14+l]/(sw*dref)
    rows, low, high = [], [], []
    def add(row, lo, hi):
        rows.append(row); low.append(lo); high.append(hi)
    for k in range(teams):
        add({k*npat+p: 1 for p in range(npat)}, -np.inf, 1.)
    contained = [[] for _ in range(n)]
    for p, (_, seq, _, _, _) in enumerate(patterns):
        for i in seq:
            contained[i].append(p)
    for i in range(n):
        row = {offu+i: 1.}
        for k in range(teams):
            row.update({k*npat+p: 1. for p in contained[i]})
        add(row, 1., 1.)
        add({offu+i: 1., offz+2*i: 1., offz+2*i+1: 1.}, 1., 1.)
    for l in range(2):
        add({offz+2*i+l: EVENTS[i] for i in range(n)}, -np.inf, 61.)
    for h in range(4):
        add({k*npat+p: 1. for k in range(teams) for p, pv in enumerate(patterns) if pv[0] == h}, -np.inf, 2.)
    mat = lil_matrix((len(rows), nv), dtype=float)
    for r, row in enumerate(rows):
        for j, v in row.items(): mat[r,j] = v
    mat = csr_matrix(mat)
    start = time.monotonic()
    res = milp(c, integrality=np.ones(nv), bounds=Bounds(np.zeros(nv), np.ones(nv)),
               constraints=LinearConstraint(mat, low, high), options={"time_limit": limit, "mip_rel_gap": 0.})
    milp_s = time.monotonic() - start
    exact_feasible = res.x is not None and np.max(np.maximum(np.array(low)-mat@res.x, mat@res.x-np.array(high))) <= 1e-6
    exact_obj = float(res.fun) if exact_feasible else np.nan
    dual_bound = float(res.mip_dual_bound) if getattr(res, "mip_dual_bound", None) is not None else np.nan

    start = time.monotonic()
    bestdiag = np.min(c[offz:].reshape(n, 2), axis=1)
    rank = []
    for p, (_, seq, _, _, _) in enumerate(patterns):
        saving = sum(c[offu+i] - bestdiag[i] for i in seq) - c[p]
        if saving > 0: rank.append((saving, p))
    shortlist = [p for _, p in sorted(rank, reverse=True)[:400]]
    beam = [(float(c[offu:offu+n].sum()), tuple(), frozenset(), (0,0,0,0))]
    for k in range(teams):
        candidates = []
        for _, chosen, covered, hubs in beam:
            base = sum(c[kk*npat+p] for kk,p in chosen) + sum(bestdiag[i] for i in covered) + sum(c[offu+i] for i in range(n) if i not in covered)
            candidates.append((base, chosen, covered, hubs))
            for p in shortlist:
                h, seq = patterns[p][:2]
                if hubs[h] >= 2 or covered.intersection(seq): continue
                chosen2 = chosen + ((k,p),)
                covered2 = covered.union(seq)
                hubs2 = list(hubs); hubs2[h] += 1
                cost = sum(c[kk*npat+pp] for kk,pp in chosen2) + sum(bestdiag[i] for i in covered2) + sum(c[offu+i] for i in range(n) if i not in covered2)
                candidates.append((cost, chosen2, frozenset(covered2), tuple(hubs2)))
        candidates.sort(key=lambda x:x[0])
        beam = candidates[:200]
    beam_obj = np.inf
    best_x = None
    for _, chosen, covered, _ in beam:
        served = sorted(covered)
        for assignment in itertools.product(range(2), repeat=len(served)):
            loads = [0., 0.]
            for i,l in zip(served, assignment): loads[l] += EVENTS[i]
            if max(loads) > 61: continue
            x = np.zeros(nv)
            for k,p in chosen: x[k*npat+p] = 1
            for i in range(n): x[offu+i] = i not in covered
            for i,l in zip(served, assignment): x[offz+2*i+l] = 1
            obj = float(c@x)
            if obj < beam_obj: beam_obj, best_x = obj, x
    beam_s = time.monotonic() - start
    beam_feasible = best_x is not None and np.max(np.maximum(np.array(low)-mat@best_x, mat@best_x-np.array(high))) <= 1e-8
    exact_route_ids = [p for k in range(teams) for p in range(npat) if exact_feasible and res.x[k*npat+p] > .5]
    beam_route_ids = [p for k in range(teams) for p in range(npat) if beam_feasible and best_x[k*npat+p] > .5]
    def selected_tasks(route_ids):
        return sorted({TASKS[i] for p in route_ids for i in patterns[p][1]})
    def lab_loads(x):
        return [float(sum(EVENTS[i]*x[offz+2*i+l] for i in range(n))) for l in range(2)]
    def objective_terms(x):
        if x is None: return {}
        raw = dict(
            T=sum(patterns[p][2]*x[k*npat+p] for k in range(teams) for p in range(npat))/(480*teams),
            R=sum(patterns[p][3]*x[k*npat+p] for k in range(teams) for p in range(npat))/(sw*480),
            U=sum(W[i]*x[offu+i] for i in range(n))/sw,
            O=sum(patterns[p][4]*x[k*npat+p] for k in range(teams) for p in range(npat))/(60*teams),
            D=sum(W[i]*DUR[i,14+l]*x[offz+2*i+l] for i in range(n) for l in range(2))/(sw*dref),
        )
        return {**{f'normalized_{k}':float(v) for k,v in raw.items()}, **{f'weighted_{k}':float(coef[k]*v) for k,v in raw.items()}}
    return dict(tasks=n, teams=teams, event_count=int(EVENTS[:n].sum()), max_stops=max_stops,
                patterns=npat, milp_status=int(res.status), milp_message=str(res.message),
                milp_objective=exact_obj, milp_dual_bound=dual_bound,
                beam_objective=float(beam_obj), relative_gap_to_optimum_pct=100*(beam_obj/exact_obj-1) if res.status==0 and exact_feasible else np.nan,
                milp_seconds=milp_s, beam_seconds=beam_s, pattern_generation_seconds=generation_s,
                milp_feasible=bool(exact_feasible), beam_feasible=bool(beam_feasible),
                lab_capacity_unit="events per institution per day", lab_capacity_each=61,
                exact_route_ids=json.dumps(exact_route_ids), beam_route_ids=json.dumps(beam_route_ids),
                exact_selected_tasks=json.dumps(selected_tasks(exact_route_ids), ensure_ascii=False),
                beam_selected_tasks=json.dumps(selected_tasks(beam_route_ids), ensure_ascii=False),
                exact_lab_loads=json.dumps(lab_loads(res.x)) if exact_feasible else "",
                beam_lab_loads=json.dumps(lab_loads(best_x)) if beam_feasible else "",
                exact_routes_in_beam_shortlist=all(p in shortlist for p in exact_route_ids),
                **objective_terms(res.x if exact_feasible else None))


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows=[]
    for n in (5,8,10):
        result=benchmark(n)
        rows.append(result)
        pd.DataFrame(rows).to_csv(args.output_dir / "milp_beam_event_capacity.csv", index=False, encoding="utf-8-sig")
        print(json.dumps(result, ensure_ascii=False), flush=True)

