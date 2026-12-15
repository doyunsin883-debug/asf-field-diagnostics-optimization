"""Reproducible queue-aware extension of the original annual ASF policy.

Original project and earlier analyses are read-only. Definitions are extracted
with AST; original archive top-level build routines are never executed.
Run --prepare first, --worker=0/1/2 in separate processes, then --aggregate.
"""
from pathlib import Path
import argparse
import ast
import hashlib
import json
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "reanalysis"
LAMBDAS = [0, .05, .10, .20, .30, .50, .75, 1.0]
SERVICES = [30, 60, 90]
POLICIES = ["nearest", "priority_first", "proposed"]
_ENV = None
PROJECT_OVERRIDE = None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def replace_once(src, old, new):
    assert src.count(old) == 1, old
    return src.replace(old, new, 1)


def load_environment():
    global _ENV
    if _ENV is not None:
        return _ENV
    base_script = PREVIOUS / "replay_cutoff_audit.py"
    base_src = base_script.read_text(encoding="utf-8")
    setup = base_src.split('print("Original replay started", flush=True)')[0]
    if PROJECT_OVERRIDE is not None:
        setup = replace_once(setup, 'ROOT = Path(__file__).resolve().parents[1] / "project" / "ASF_AWARD_FINAL_VERIFIED_V9_5"', 'ROOT = QAAD_PROJECT_ROOT')
    cutoff = base_src.split('# Preserve the original priority function')[1].split('\n', 1)[1].split('print("Receipt-cutoff-corrected replay started", flush=True)')[0]
    env = {"__file__": str(base_script), "__name__": "qaad_safe_setup", "QAAD_PROJECT_ROOT": PROJECT_OVERRIDE}
    exec(compile(setup, str(base_script), "exec"), env)
    exec(compile(cutoff, str(base_script), "exec"), env)
    ns = env["ns"]
    text = env["v9_path"].read_text(encoding="utf-8")
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "large_rolling")
    source = ast.get_source_segment(text, node)
    ns.update(T_REF=float(np.median(ns["DL"].min(axis=1))), AUDIT={}, LAB_AUDIT=[])
    env.update(source=source, t_ref=ns["T_REF"])
    _ENV = env
    return env


def instrument(source, qaad=False, fast_penalty=True):
    """Source substitutions preserve all existing routing expressions.

    Instrumentation adds decisions/queues only. The optional reporting speedup
    uses backlog event/date sufficient statistics; it does not enter choices.
    """
    src = replace_once(source, "workday=480):", "workday=480, lam=0.):")
    src = replace_once(src, "from collections import deque", "from collections import deque\n    audit=[]; lab_rows=[]")
    src = replace_once(src, "for date in dates:\n", "for date in dates:\n        queue_start=labq.copy(); diag_assigned=np.zeros(len(labq)); diag_done=np.zeros(len(labq))\n")
    src = replace_once(src, "served.append({'node':node,'arrival':arr,'units':units_batch})", "served.append({'node':node,'arrival':arr,'units':units_batch})\n                audit.append({'date':date,'team':k,'stop':stops,'hub':hub,'node':node,'batch_arrival':arr,'events':units_batch,'leg_min':leg,'elapsed_min':elapsed})")
    src = replace_once(src, "for q in served:\n", "for decision,q in zip(audit[-len(served):] if served else [],served):\n")
    src = replace_once(src, "diag_transfer+=DL[q['node'],l]*q['units']", "diag_transfer+=DL[q['node'],l]*q['units']; diag_assigned[l]+=q['units']; decision['lab']=l; decision['actual_diag_min']=float(DL[q['node'],l])")
    src = replace_once(src, "labq[l]-=x; processed+=x", "labq[l]-=x; processed+=x; diag_done[l]=x")
    src = replace_once(src, "active=np.array([i for i,q in enumerate(queues) if q],dtype=int)\n        field_batches=", "for l in range(len(labq)):\n            lab_rows.append({'date':date,'lab':l,'start_queue':queue_start[l],'assigned_events':diag_assigned[l],'capacity_events':lab_caps[l],'processed_events':diag_done[l],'end_queue':labq[l]})\n        active=np.array([i for i,q in enumerate(queues) if q],dtype=int)\n        field_batches=")
    src = replace_once(src, "return pd.DataFrame(rows)", "AUDIT['decisions']=audit; AUDIT['labs']=lab_rows\n    return pd.DataFrame(rows)")
    if qaad:
        old = "score=benefit/(lleg+service_min+.10*DL[aa].min(axis=1)+1e-9); pick=int(feas[np.argmax(score)])"
        new = "diagnostic_cost=DL[aa]+lam*T_REF*(labq/np.maximum(lab_caps,1))[None,:]\n                    score=benefit/(lleg+service_min+.10*diagnostic_cost.min(axis=1)+1e-9); pick=int(feas[np.argmax(score)])"
        src = replace_once(src, old, new)
        src = replace_once(src, "served.append({'node':node,'arrival':arr,'units':units_batch})", "chosen_lab=int(np.argmin(DL[node]+lam*T_REF*(labq/np.maximum(lab_caps,1))))\n                labq[chosen_lab]+=units_batch\n                served.append({'node':node,'arrival':arr,'units':units_batch,'lab':chosen_lab})")
        src = replace_once(src, "l=int(np.argmin(DL[q['node']])); labq[l]+=q['units'];", "l=q['lab'];")
    if fast_penalty:
        src = replace_once(src, "backlog_units=np.zeros(len(D)); rows=[]", "backlog_units=np.zeros(len(D)); backlog_date_units=np.zeros(len(D)); origin=pd.Timestamp(f'{year}-01-01'); rows=[]")
        src = replace_once(src, "queue_start=labq.copy();", "day_index=(date-origin).days\n        queue_start=labq.copy();")
        src = replace_once(src, "backlog_units[node]+=float(r.events);", "backlog_units[node]+=float(r.events); backlog_date_units[node]+=day_index*float(r.events);")
        src = replace_once(src, "backlog_units[node]-=units_batch", "backlog_units[node]-=units_batch; backlog_date_units[node]-=(arr-origin).days*units_batch")
        src = replace_once(src, "for i in active:\n            for arr,u in queues[i]: penalty+=(.2+.8*pn[i])*(1+(date-arr).days/7)*u", "penalty=float(np.sum((.2+.8*pn)*(backlog_units+(day_index*backlog_units-backlog_date_units)/7)))")
    return src


def compile_rolling(qaad=False, fast_penalty=True):
    env = load_environment()
    ns = dict(env["ns"])
    ns["AUDIT"] = {}
    src = instrument(env["source"], qaad, fast_penalty)
    exec(compile(src, str(HERE / ("qaad_instrumented" if qaad else "source_instrumented")), "exec"), ns)
    return ns["large_rolling"], ns, src


def scenarios():
    rows=[]
    for service in SERVICES:
        for policy in POLICIES:
            rows.append(dict(id=f"s{service}_{policy}", service=service, policy=policy, lam=0.))
        for lam in LAMBDAS:
            rows.append(dict(id=f"s{service}_qaad_l{lam:.2f}".replace('.', 'p'), service=service, policy="qaad", lam=lam))
    return rows


def prepare():
    env = load_environment()
    paths = [Path(__file__), PREVIOUS / "replay_cutoff_audit.py", env["v8_path"], env["v9_path"], PREVIOUS / "receipt_cutoff_daily.csv", PREVIOUS / "service_sensitivity_daily.csv"]
    datafiles = [p for folder in [env["ROOT"] / "data_processed", env["ROOT"] / "data_raw"] if folder.exists() for p in folder.rglob('*') if p.is_file()]
    ns=env["ns"]
    config = dict(protocol_version=1, prepared_utc=datetime.now(timezone.utc).isoformat(),
                  services=SERVICES, lambdas=LAMBDAS, year=2024, days=366, teams=4, workday_min=480, maximum_stops_per_team=6,
                  t_ref_min=env["t_ref"], t_ref_definition="Median over all existing district nodes of nearest diagnostic transfer proxy minutes; fixed before outputs",
                  queue_pressure="provisional Q_l / max(C_l, 1); unclipped; provisional Q includes earlier same-day committed batch events",
                  diagnostic_cost="DL_i,l + lambda * T_ref * queue_pressure_l",
                  denominator="field_leg + service_min + 0.10 * min_l(diagnostic_cost) + 1e-9",
                  benefits="0.55*normalized_priority + 0.25*min(log1p(district_backlog_events)/4,1) + 0.20*min(oldest_age_days/14,1)",
                  start_target="0.60*normalized_priority + 0.25*district_backlog/max_active_backlog + 0.15*min(oldest_age_days/14,1)",
                  actual_transfer_metric="sum(batch_events * DL_node,selected_lab); generalized congestion cost never counted as actual minutes",
                  diagnostic_daily_capacity_total=float(env["v8"].capacity_proxy(env["events"],2023)["P50"]),
                  labs=ns["LAB_ACTIVE"].to_dict('records'), field_hubs=ns["FIELD_ALL"].to_dict('records'),
                  priority_cutoff="discovery year <= 2023 AND receipt <= 2023-12-31",
                  fixed_arrivals="Original 2024 discovery-date counterfactual stream; not real-time receipt-available deployment",
                  reporting_speedup="Equivalent backlog-event and arrival-day-weighted-event moments replace only scalar penalty summation; routing unchanged; daily outputs checked against original archived CSV and slow source replay",
                  pareto_objectives=["mean_priority_age_backlog_penalty", "mean_diagnostic_queue_events_proxy"],
                  claim="Finite tested-grid nondominance only; no globally optimal lambda claim",
                  source_hashes={p.name:sha(p) for p in paths}, data_hashes={str(p.relative_to(env['ROOT'])):sha(p) for p in datafiles},
                  scenarios=scenarios())
    target=HERE / "experiment_protocol.json"
    if target.exists():
        prev=json.loads(target.read_text(encoding='utf-8'))
        assert prev['source_hashes']==config['source_hashes'], 'Source changed after protocol; investigate before overwriting'
        return prev
    dump(target,config)
    return config


def expected_daily(service, policy):
    p=PREVIOUS / ("receipt_cutoff_daily.csv" if service==30 else "service_sensitivity_daily.csv")
    e=pd.read_csv(p, parse_dates=['date'])
    return e[(e.policy==policy)&(e.service_time_min_per_stop==service)].sort_values('date').reset_index(drop=True)


def validate(g, decisions, labs, service, policy, lam):
    base=expected_daily(30,'nearest')
    g=g.sort_values('date').reset_index(drop=True)
    eq=lambda a,b: bool(np.allclose(a,b,rtol=1e-12,atol=1e-7))
    out=dict(days_366=len(g)==366,
             identical_dates=bool(np.array_equal(g.date,base.date)),
             fixed_arrivals=bool(np.array_equal(g[['new_batches','new_workload_events']],base[['new_batches','new_workload_events']])),
             field_batch_balance=eq((g.new_batches-g.served_batches).cumsum(),g.field_backlog_batches),
             field_event_balance=eq((g.new_workload_events-g.served_workload_events).cumsum(),g.field_backlog_workload_events),
             diagnostic_balance=eq((g.served_workload_events-g.diagnostic_processed_events_proxy).cumsum(),g.diagnostic_queue_events_proxy),
             finite_numeric=bool(np.isfinite(g.select_dtypes('number')).all().all()),
             nonnegative_queues=bool((g[['field_backlog_batches','field_backlog_workload_events','diagnostic_queue_events_proxy']]>=-1e-8).all().all()),
             fixed_settings=bool((g.teams==4).all() and (g.workday_min==480).all() and (g.service_time_min_per_stop==service).all()),
             visit_limit=bool((g.served_batches<=24).all()),
             team_route_time_limit=bool((decisions.elapsed_min<=480+1e-8).all()),
             no_future_batch=bool((decisions.batch_arrival<=decisions.date).all()),
             lab_balance=eq(labs.start_queue+labs.assigned_events-labs.processed_events,labs.end_queue),
             lab_capacity=bool((labs.processed_events<=labs.capacity_events+1e-8).all()),
             nonnegative_lab_queue=bool((labs[['start_queue','end_queue']]>=-1e-8).all().all()),
             lab_sum_matches_total=eq(labs.groupby('date').end_queue.sum(),g.diagnostic_queue_events_proxy),
             lab_assignment_matches_field=eq(labs.groupby('date').assigned_events.sum(),g.served_workload_events),
             decision_event_sum=eq(decisions.groupby('date').events.sum().reindex(g.date,fill_value=0),g.served_workload_events),
             actual_transfer_metric=eq((decisions.events*decisions.actual_diag_min).groupby(decisions.date).sum().reindex(g.date,fill_value=0),g.diagnostic_transfer_weighted_min))
    for lab,h in labs.groupby('lab'):
        out[f'lab{lab}_carryover']=eq(h.start_queue.iloc[1:].values,h.end_queue.iloc[:-1].values)
    if policy!='qaad' or lam==0:
        expected=expected_daily(service,'proposed' if policy=='qaad' else policy)
        if len(expected):
            cols=expected.select_dtypes('number').columns
            out['every_source_daily_numeric_metric_matches']=eq(g[cols],expected[cols])
            out['source_max_absolute_difference']=float(np.max(np.abs(g[cols].values-expected[cols].values)))
    bad={k:v for k,v in out.items() if isinstance(v,bool) and not v}
    assert not bad,bad
    return out


def decision_hash(d):
    return hashlib.sha256(d.to_csv(index=False, date_format='%Y-%m-%d',float_format='%.17g').encode()).hexdigest()


def run(s, force=False, suffix=''):
    prepare()
    base=HERE / ('run_'+s['id']+suffix)
    meta_path=base.with_suffix('.json')
    if meta_path.exists() and not force:
        m=json.loads(meta_path.read_text(encoding='utf-8'))
        assert m['implementation_sha256']==sha(__file__)
        print(f"CACHED {s['id']}",flush=True)
        return m
    t=time.monotonic()
    fn,ns,src=compile_rolling(qaad=s['policy']=='qaad')
    g=fn(policy=s['policy'], year=2024, teams=4, service_min=s['service'],workday=480,lam=s['lam'])
    dec=pd.DataFrame(ns['AUDIT']['decisions']); labs=pd.DataFrame(ns['AUDIT']['labs'])
    checks=validate(g,dec,labs,s['service'],s['policy'],s['lam'])
    for df in [g,dec,labs]:
        df.insert(0,'scenario',s['id']); df.insert(1,'lambda',s['lam']); df.insert(2,'service_time_min',s['service'])
    g.to_csv(base.with_suffix('.csv'),index=False,encoding='utf-8-sig')
    dec.to_csv(Path(str(base)+'_decisions.csv'),index=False,encoding='utf-8-sig')
    labs.to_csv(Path(str(base)+'_labs.csv'),index=False,encoding='utf-8-sig')
    m=dict(scenario=s,elapsed_seconds=time.monotonic()-t,checks=checks,implementation_sha256=sha(__file__),instrumented_source_sha256=hashlib.sha256(src.encode()).hexdigest(),
           decision_sha256=decision_hash(dec.drop(columns=['scenario','lambda','service_time_min'])),
           file_hashes={p.name:sha(p) for p in [base.with_suffix('.csv'),Path(str(base)+'_decisions.csv'),Path(str(base)+'_labs.csv')]})
    dump(meta_path,m)
    print(f"DONE {s['id']} {m['elapsed_seconds']:.2f}s penalty={g.priority_age_backlog_penalty.mean():.3f} queue={g.diagnostic_queue_events_proxy.mean():.3f}",flush=True)
    return m


def source_proof(service):
    """Independent unaccelerated source control for exact choice/order proof."""
    fn,ns,src=compile_rolling(qaad=False,fast_penalty=False)
    t=time.monotonic()
    g=fn(policy='proposed',year=2024,teams=4,service_min=service,workday=480)
    dec=pd.DataFrame(ns['AUDIT']['decisions'])
    qaad=pd.read_csv(HERE/f'run_s{service}_qaad_l0p00.csv')
    qdec=pd.read_csv(HERE/f'run_s{service}_qaad_l0p00_decisions.csv',parse_dates=['date','batch_arrival'],float_precision='round_trip').drop(columns=['scenario','lambda','service_time_min'])
    nums=g.select_dtypes('number').columns
    exact=decision_hash(dec)==decision_hash(qdec)
    close=bool(np.allclose(g[nums],qaad[nums],rtol=1e-12,atol=1e-7))
    result=dict(service=service,all_source_numeric_metrics_match=close,exact_decisions_and_order_and_nearest_lab_match=exact,
                source_decision_hash=decision_hash(dec),qaad_zero_decision_hash=decision_hash(qdec),
                max_absolute_numeric_difference=float(np.max(np.abs(g[nums].values-qaad[nums].values))),elapsed_seconds=time.monotonic()-t,
                source_instrumented_sha256=hashlib.sha256(src.encode()).hexdigest())
    assert exact and close,result
    dump(HERE/f'lambda_zero_source_proof_s{service}.json',result)
    print('SOURCE PROOF',result,flush=True)


def aggregate():
    rows=[]; allg=[]; checks={}
    for s in scenarios():
        path=HERE/f"run_{s['id']}.csv"
        g=pd.read_csv(path,parse_dates=['date']); m=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        assert m['implementation_sha256']==sha(__file__)
        checks[s['id']]=m['checks'];allg.append(g)
        rows.append(dict(scenario=s['id'],policy=s['policy'],service_time_min=s['service'],lambda_value=s['lam'],days=len(g),
                         total_new_batches=int(g.new_batches.sum()),total_new_workload_events=int(g.new_workload_events.sum()),
                         mean_priority_age_backlog_penalty=float(g.priority_age_backlog_penalty.mean()),
                         total_field_route_hours=float(g.field_route_time_min.sum()/60),
                         total_served_batches=int(g.served_batches.sum()),final_field_backlog_batches=int(g.field_backlog_batches.iloc[-1]),
                         total_served_workload_events=float(g.served_workload_events.sum()),
                         total_diagnostic_processed_events_proxy=float(g.diagnostic_processed_events_proxy.sum()),
                         mean_diagnostic_queue_events_proxy=float(g.diagnostic_queue_events_proxy.mean()),
                         final_diagnostic_queue_events_proxy=float(g.diagnostic_queue_events_proxy.iloc[-1]),
                         p90_diagnostic_queue_events_proxy=float(g.diagnostic_queue_events_proxy.quantile(.9)),
                         max_diagnostic_queue_events_proxy=float(g.diagnostic_queue_events_proxy.max()),
                         total_diagnostic_transfer_weighted_min=float(g.diagnostic_transfer_weighted_min.sum()),
                         mean_diagnostic_transfer_min_per_served_event=float(g.diagnostic_transfer_weighted_min.sum()/g.served_workload_events.sum()),
                         final_field_backlog_workload_events=float(g.field_backlog_workload_events.iloc[-1]),
                         decision_sha256=m['decision_sha256']))
    summary=pd.DataFrame(rows)
    for service in SERVICES:
        mask=summary.service_time_min==service
        nearest=summary[mask&(summary.policy=='nearest')].iloc[0]
        prop=summary[mask&(summary.policy=='proposed')].iloc[0]
        summary.loc[mask,'penalty_reduction_vs_nearest_pct']=100*(1-summary.loc[mask,'mean_priority_age_backlog_penalty']/nearest.mean_priority_age_backlog_penalty)
        summary.loc[mask,'travel_reduction_vs_nearest_pct']=100*(1-summary.loc[mask,'total_field_route_hours']/nearest.total_field_route_hours)
        summary.loc[mask,'diagnostic_queue_reduction_vs_proposed_pct']=100*(1-summary.loc[mask,'mean_diagnostic_queue_events_proxy']/prop.mean_diagnostic_queue_events_proxy)
        summary.loc[mask,'retained_original_penalty_improvement_pct']=100*(nearest.mean_priority_age_backlog_penalty-summary.loc[mask,'mean_priority_age_backlog_penalty'])/(nearest.mean_priority_age_backlog_penalty-prop.mean_priority_age_backlog_penalty)
        summary.loc[mask,'actual_diag_transfer_change_vs_proposed_pct']=100*(summary.loc[mask,'total_diagnostic_transfer_weighted_min']/prop.total_diagnostic_transfer_weighted_min-1)
        # Finite tested-grid Pareto set, with λ=0 retained as the duplicate baseline.
        c=summary[mask&(summary.policy=='qaad')]
        for i,r in c.iterrows():
            dominates=(c.mean_priority_age_backlog_penalty<=r.mean_priority_age_backlog_penalty)&(c.mean_diagnostic_queue_events_proxy<=r.mean_diagnostic_queue_events_proxy)&((c.mean_priority_age_backlog_penalty<r.mean_priority_age_backlog_penalty)|(c.mean_diagnostic_queue_events_proxy<r.mean_diagnostic_queue_events_proxy))
            summary.loc[i,'pareto_nondominated_on_tested_lambda_grid']=not bool(dominates.any())
    zero=[]
    for service in SERVICES:
        p=summary[(summary.service_time_min==service)&(summary.policy=='proposed')].iloc[0]
        q=summary[(summary.service_time_min==service)&(summary.policy=='qaad')&(summary.lambda_value==0)].iloc[0]
        cols=[c for c in summary.select_dtypes('number').columns if c not in ['lambda_value']]
        ok=bool(np.allclose(p[cols].astype(float),q[cols].astype(float),rtol=1e-12,atol=1e-7))
        assert ok and p.decision_sha256==q.decision_sha256
        zero.append(dict(service=service,numeric_equal=ok,exact_decision_hash_equal=True))
    summary.to_csv(HERE/'all_policies_comparison.csv',index=False,encoding='utf-8-sig')
    summary[summary.policy=='qaad'].to_csv(HERE/'lambda_sensitivity.csv',index=False,encoding='utf-8-sig')
    pd.concat(allg,ignore_index=True).to_csv(HERE/'qaad_experiment_daily.csv',index=False,encoding='utf-8-sig')
    dump(HERE/'experiment_validation.json',dict(all_scenarios=len(rows),checks=checks,lambda_zero_checks=zero,
                                              source_proofs=[json.loads((HERE/f'lambda_zero_source_proof_s{s}.json').read_text(encoding='utf-8')) for s in SERVICES],
                                              implementation_sha256=sha(__file__),output_hashes={p.name:sha(p) for p in [HERE/'all_policies_comparison.csv',HERE/'lambda_sensitivity.csv',HERE/'qaad_experiment_daily.csv']}))
    print(summary.to_string(index=False),flush=True)


def main():
    global PROJECT_OVERRIDE, PREVIOUS
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--worker',type=int);ap.add_argument('--aggregate',action='store_true');ap.add_argument('--proof',type=int);ap.add_argument('--rerun');ap.add_argument('--scenario');ap.add_argument('--project-root',type=Path);ap.add_argument('--reference-root',type=Path);args=ap.parse_args()
    if args.project_root:PROJECT_OVERRIDE=args.project_root.resolve()
    if args.reference_root:PREVIOUS=args.reference_root.resolve()
    if args.prepare:
        p=prepare();print(json.dumps({k:p[k] for k in ['t_ref_min','diagnostic_daily_capacity_total','services','lambdas']},indent=2));return
    if args.aggregate: aggregate();return
    if args.proof: source_proof(args.proof);return
    if args.rerun:
        s=next(s for s in scenarios() if s['id']==args.rerun);m=run(s,force=True,suffix='_reproduced');old=json.loads((HERE/f"run_{s['id']}.json").read_text(encoding='utf-8'))
        keys=['decision_sha256'];assert all(m[k]==old[k] for k in keys)
        pairs=[(HERE/k,HERE/k.replace('_reproduced','')) for k in m['file_hashes']]
        equal=all(sha(a)==sha(b) for a,b in pairs);assert equal
        dump(HERE/'selected_reproduction.json',dict(scenario=s,all_csv_bytes_identical=equal,decision_hash_equal=True,files=[a.name for a,b in pairs]));return
    selected=scenarios() if args.worker is None else scenarios()[args.worker::3]
    if args.scenario:selected=[s for s in scenarios() if s['id']==args.scenario]
    for s in selected:run(s)


if __name__=='__main__':main()

