from pathlib import Path
from itertools import permutations
import json, math, sys, shutil, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix, csr_matrix

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'core'))
import importlib
v8=importlib.import_module('11_build_v8_research')
from core_v7 import D, minmax
OUT=ROOT/'data_processed'; FIG=ROOT/'figures'; REP=ROOT/'reports'; ASSET=ROOT/'submission_assets'
for p in [OUT,FIG,REP,ASSET]: p.mkdir(exist_ok=True)

# -----------------------------------------------------------------------------
# V9 small exact benchmark — actual OSRM matrix captured 2026-09-19.
# 10 real 2024-11-10 high-workload districts + 4 field anchors + 2 diagnostic hubs.
# Exact optimization uses the first 8 district tasks for computational safety.
# -----------------------------------------------------------------------------
LABELS=["경상북도 김천시","경상북도 경주시","전북특별자치도 진안군","경기도 양평군","경상북도 성주군","경상북도 상주시","경상남도 의령군","경상북도 문경시","전라남도 화순군","대구광역시 군위군","F03 대구지방환경청","F05 금강유역환경청","F06 영산강유역환경청","F01 한강유역환경청","D01 국립야생동물질병관리원","D02 팜벳"]
COORDS=["128.077845,36.060516","129.235873,35.826691","127.430080,35.828893","127.579195,37.518037","128.233394,35.907245","128.066990,36.429550","128.277101,35.392456","128.148697,36.690810","127.033539,35.008254","128.648119,36.170117","128.529204,35.827486","127.333298,36.376822","126.850724,35.135697","127.205944,37.522820","126.752903,35.165043","128.577206,35.928928"]
DUR=np.array([[0,6784.8,6778.7,10452.3,2423.8,3252.5,6213.4,4953.7,10810.3,4725,3826.2,4936.5,9750.4,10429.4,10324.6,3533.3],[6713,0,11476.2,13520,5535.1,7057.8,7235.9,8021.4,13879,4273.8,4157.3,10213.2,13113.2,13529.4,13687.4,4043.1],[6850.9,11545.2,0,13214.7,7910.2,7843.1,8089.5,10423.1,8229.7,10482.5,8043.9,5947.1,7169.8,11572.9,7744,8470.2],[10429.8,13690.5,13155.3,0,10725.1,8698.1,15005.8,6997.2,17622.9,11134.6,11753.4,8105,15909.3,2818.5,16020.4,11629.4],[2426.1,5546.7,7907.8,10719.7,0,4349.5,4743,5221.1,10607,3715.7,2466.7,6402.6,9547.1,10729.1,10121.3,2295.2],[3190.8,7095,7854.1,8659.7,4231.3,0,8503.1,3161.1,13737.1,4539.1,5259.6,4687.2,12491.5,8595.7,12602.6,5135.6],[6218.5,7051.4,8087.5,14919.5,4739,8549.3,0,9420.9,8844.9,7229.4,4553.7,10181.5,9739,14928.9,10313.2,5217.1],[4801.4,8194.6,10309.5,6904.4,5229.2,3069.7,9509.9,0,15384.3,5638.7,6257.5,6349.7,14154,6913.8,14265.1,6133.5],[10835.3,13798.9,8277.7,17724.6,10628.3,13639.8,8810.8,15412.7,0,13144.7,10706.1,10311.3,2137.9,15196.2,3120.8,11132.4],[4684.8,4328,10456.2,11130.3,3778.4,4668.1,7300.4,5631.7,13153.1,0,3234.7,7823.5,12093.2,11139.7,12667.4,2748.7],[3844.3,4185.8,7945.1,11709.8,2496.7,5339.6,4640.4,6211.2,10642,3208.3,0,7352.9,9582.1,11719.2,10156.3,1137.2],[5131.7,10491.1,5741.3,8474.9,6557.3,4975.5,10004.9,6623.7,9517.9,7966.9,7532.5,0,7804.3,6833.1,7915.4,7408.5],[9719.6,13091.7,7162,15992.1,9512.6,12463.2,9652.3,14140.9,2176.5,12029,9590.4,8578.8,0,13463.7,1263.1,10016.7],[10410.4,13671.1,11576,2763.3,10705.7,8674.7,14986.4,6977.8,15341.8,11115.2,11734,6525.7,13628.2,0,13739.3,11610],[10325.9,13698,7768.3,16193.3,10118.9,12664.4,10258.6,14342.1,3097.4,12635.3,10196.7,8780,1326.3,13664.9,0,10623],[3483.4,4136.6,8483.4,11522,2305.5,5112.7,5327.6,6023.4,11180.3,2693.4,1116.9,7165.1,10120.4,11531.4,10694.6,0]],float)/60.0
DIS=np.array([[0,134347.4,100223.2,215616.3,34310.6,55858.9,106327.6,87224.7,200643.2,71228.4,65721.5,100182,188558.6,234446,193903.3,62750.6],[133791.3,0,219191.7,297716.3,114270.5,147512,134877.4,169324.7,288686.9,80728.1,81585.4,230605.5,282824.3,305516,288169,81281.5],[100972.3,219343.2,0,251578.2,126355,116408.4,136848.2,163347.4,134013.8,190910.9,137367.1,97654,121929.2,228903.4,127273.9,150715.6],[216134,299831.5,251755.2,0,233348.5,180934.5,312581.4,141653.1,364953.9,235957.2,253659.8,173891.3,340713.7,46218.4,337221.4,252485.9],[34412.6,114196.6,126830.9,232993.2,0,80746,84987.3,104601.6,205422.4,65250.5,35148.8,127179.7,193337.9,240792.9,198682.5,42599.8],[55849.8,148604.1,116858.4,180445.3,82380.3,0,154910.3,52053.6,243775.6,84729.7,102691.6,99555.9,266378.3,193085,262885.9,101517.7],[106344,133134.5,141764.1,311434.5,84893.6,159187.3,0,183042.9,167927.7,137147.8,79571.1,211877,195297.5,319234.2,200642.1,96952.5],[84903.7,171529.6,164802.3,140838.4,105046.6,49704.2,184279.5,0,307692.5,107655.3,125357.9,124043,290865.4,148638.1,287373.1,124184],[200383.1,285072,134187.1,364663.9,205627.6,242151.7,167958.5,307671.1,0,266414.7,212870.9,205191,27536.1,323308.7,40376.7,226219.4],[73824.1,81482.9,190994,235253.2,66026.6,85048.9,138128.3,106861.6,266711.1,0,56978.2,168142.4,254626.6,243052.8,259971.3,47190],[65689.1,83470.7,137496.2,252648,35449.7,100400.8,82714.4,124256.4,213213.3,56334.7,0,156212.1,201128.8,260447.7,206473.4,14622.2],[98447.1,223253,92484.7,177502.3,125170.6,103208.8,202667.3,126883.2,191062.6,170510,154627.1,0,166822.4,154827.6,163330.1,153453.2],[186124,280587.8,119928,340168,191368.5,253471.2,188160.5,289548.8,28510.9,252155.6,198611.8,180695.1,0,298812.7,14577.3,211960.3],[223854.1,307551.7,229088.1,45726.4,241068.7,194331.5,320301.6,149373.2,324115.7,243677.3,261379.9,151224.1,299875.5,0,296383.2,260206],[193630.1,288093.9,127434.1,339510.8,198874.6,252814,195666.6,288891.7,40086.4,259661.7,206117.9,180037.9,15303.2,298155.6,0,219466.4],[62757.5,80947.6,151278.7,251655.5,43236.7,100198.1,98413,123263.9,226995.8,46822.1,15103,155219.5,214911.3,259455.2,220255.9,0]],float)/1000.0

# long-format matrix for audit
mat=[]
for i,a in enumerate(LABELS):
    for j,b in enumerate(LABELS):
        mat.append((a,b,DUR[i,j],DIS[i,j]))
pd.DataFrame(mat,columns=['origin','destination','osrm_duration_min','osrm_distance_km']).to_csv(OUT/'48_v9_osrm_exact_matrix.csv',index=False,encoding='utf-8-sig')

# 2024-11-10 actual workload counts from unique-service-event data
DAY_COUNTS={"경상북도 김천시":18,"경상북도 경주시":15,"전북특별자치도 진안군":11,"경기도 양평군":10,"경상북도 성주군":9,"경상북도 상주시":7,"경상남도 의령군":7,"경상북도 문경시":7,"전라남도 화순군":7,"대구광역시 군위군":7}
TASKS=LABELS[:8]
FIELD_LABELS=LABELS[10:14]
LAB_LABELS=LABELS[14:16]
TASK_IDX={x:LABELS.index(x) for x in TASKS}
FIELD_IDX={x:LABELS.index(x) for x in FIELD_LABELS}
LAB_IDX={x:LABELS.index(x) for x in LAB_LABELS}

# future-blind static priority through 2023 + current-day workload signal
EVENTS=v8.prepare_events()
pri_all=v8.trained_priority(EVENTS,2023,'full')
pri_map=dict(zip(D.location_key,pri_all))
work=np.array([DAY_COUNTS[t] for t in TASKS],float)
base=np.array([pri_map[t] for t in TASKS],float)
op=.65*minmax(base)+.35*minmax(np.log1p(work))
op=.20+.80*op  # positive operational weights
TASK_DF=pd.DataFrame({'task_id':[f'T{i+1:02d}' for i in range(len(TASKS))],'location_key':TASKS,'actual_2024_11_10_workload_events':work,'prior_through_2023_priority':base,'operational_weight':op})
TASK_DF.to_csv(OUT/'49_v9_exact_benchmark_tasks.csv',index=False,encoding='utf-8-sig')

# objective weights; transparent scenario, not claimed as agency preference
OBJ_W={'field_travel':.18,'weighted_response':.22,'unserved_priority':.38,'overtime':.12,'diagnostic_transfer':.10}


def route_pattern(hub_label, seq, service_min=30, workday=480):
    h=FIELD_IDX[hub_label]
    travel=0.; elapsed=0.; warr=0.; cur=h
    for name in seq:
        i=TASK_IDX[name]
        leg=DUR[cur,i]; travel+=leg; elapsed+=leg
        warr += float(op[TASKS.index(name)])*elapsed
        elapsed += service_min; cur=i
    overtime=max(0.,elapsed-workday)
    return {'hub':hub_label,'seq':tuple(seq),'travel_min':travel,'work_min':elapsed,'overtime_min':overtime,'weighted_response_num':warr,'n_tasks':len(seq)}


def generate_patterns(service_min=30, workday=480, max_overtime=60, max_stops=4):
    pats=[]
    for hub in FIELD_LABELS:
        # one empty pattern per hub is unnecessary; team may choose no route
        for r in range(1,max_stops+1):
            for seq in permutations(TASKS,r):
                p=route_pattern(hub,seq,service_min,workday)
                if p['work_min'] <= workday+max_overtime+1e-9:
                    pats.append(p)
    return pats


def build_model(patterns, teams=3, lab_caps=(4,6), service_min=30, eps_travel_limit=None, objective_mode='balanced', min_served=None):
    workday=480
    nT=len(TASKS); nL=len(LAB_LABELS); nP=len(patterns)
    # vars: route(k,p), unserved(i), lab(i,l)
    n_route=teams*nP; off_u=n_route; off_z=off_u+nT; nvar=off_z+nT*nL
    c=np.zeros(nvar,float)
    sumpri=float(op.sum()); diag_ref=float(np.median([DUR[TASK_IDX[t],LAB_IDX[l]] for t in TASKS for l in LAB_LABELS]))
    if objective_mode=='balanced': W=OBJ_W
    elif objective_mode=='response': W={'field_travel':.10,'weighted_response':.32,'unserved_priority':.40,'overtime':.08,'diagnostic_transfer':.10}
    elif objective_mode=='travel': W={'field_travel':.34,'weighted_response':.14,'unserved_priority':.34,'overtime':.10,'diagnostic_transfer':.08}
    else: raise ValueError(objective_mode)
    for k in range(teams):
        for pidx,p in enumerate(patterns):
            c[k*nP+pidx]=(W['field_travel']*p['travel_min']/(workday*teams) + W['weighted_response']*p['weighted_response_num']/(sumpri*workday) + W['overtime']*p['overtime_min']/(60*teams))
    for i in range(nT): c[off_u+i]=W['unserved_priority']*op[i]/sumpri
    for i,t in enumerate(TASKS):
        for l,lab in enumerate(LAB_LABELS):
            c[off_z+i*nL+l]=W['diagnostic_transfer']*op[i]*DUR[TASK_IDX[t],LAB_IDX[lab]]/(sumpri*diag_ref)

    rows=[]; lbs=[]; ubs=[]
    # each team <=1 route
    for k in range(teams):
        rr={k*nP+p:1. for p in range(nP)}; rows.append(rr); lbs.append(-np.inf); ubs.append(1.)
    # task exactly one route or unserved
    task_patterns=[[] for _ in range(nT)]
    for pidx,p in enumerate(patterns):
        for t in p['seq']: task_patterns[TASKS.index(t)].append(pidx)
    for i in range(nT):
        rr={off_u+i:1.}
        for k in range(teams):
            for pidx in task_patterns[i]: rr[k*nP+pidx]=1.
        rows.append(rr); lbs.append(1.); ubs.append(1.)
    # lab assignment iff served: sum z + u =1
    for i in range(nT):
        rr={off_u+i:1.}
        for l in range(nL): rr[off_z+i*nL+l]=1.
        rows.append(rr); lbs.append(1.); ubs.append(1.)
    # lab capacities (task-batch scenario, not measured physical capacity)
    for l,cap in enumerate(lab_caps):
        rr={off_z+i*nL+l:1. for i in range(nT)}; rows.append(rr); lbs.append(-np.inf); ubs.append(float(cap))
    # no more than two teams start at same candidate field anchor
    for hub in FIELD_LABELS:
        rr={}
        for k in range(teams):
            for pidx,p in enumerate(patterns):
                if p['hub']==hub: rr[k*nP+pidx]=1.
        rows.append(rr); lbs.append(-np.inf); ubs.append(2.)
    # epsilon travel bound if used
    if eps_travel_limit is not None:
        rr={}
        for k in range(teams):
            for pidx,p in enumerate(patterns): rr[k*nP+pidx]=p['travel_min']
        rows.append(rr); lbs.append(-np.inf); ubs.append(float(eps_travel_limit))
    if min_served is not None:
        # nT - sum u >= min_served -> sum u <= nT-min_served
        rr={off_u+i:1. for i in range(nT)}; rows.append(rr); lbs.append(-np.inf); ubs.append(nT-min_served)
    A=lil_matrix((len(rows),nvar),dtype=float)
    for r,rr in enumerate(rows):
        for j,val in rr.items(): A[r,j]=val
    con=LinearConstraint(csr_matrix(A),np.array(lbs),np.array(ubs))
    res=milp(c,integrality=np.ones(nvar),bounds=Bounds(np.zeros(nvar),np.ones(nvar)),constraints=con,options={'time_limit':90,'mip_rel_gap':0.0})
    return res,c,{'nP':nP,'nT':nT,'nL':nL,'off_u':off_u,'off_z':off_z,'teams':teams,'W':W,'diag_ref':diag_ref}


def decode_solution(res,patterns,meta,c):
    x=res.x; nP=meta['nP']; teams=meta['teams']; off_u=meta['off_u']; off_z=meta['off_z']; nL=meta['nL']
    routes=[]
    for k in range(teams):
        ids=np.where(x[k*nP:(k+1)*nP]>.5)[0]
        if len(ids):
            p=patterns[int(ids[0])].copy(); p['team']=k+1; routes.append(p)
    un=[TASKS[i] for i in range(len(TASKS)) if x[off_u+i]>.5]
    labs=[]
    for i,t in enumerate(TASKS):
        for l,lab in enumerate(LAB_LABELS):
            if x[off_z+i*nL+l]>.5: labs.append((t,lab,DUR[TASK_IDX[t],LAB_IDX[lab]]))
    return routes,un,labs,float(res.fun)


def lab_assign_for_served(served,lab_caps=(4,6)):
    choices=[]; cap=list(lab_caps)
    # move difficult choices first by min diagnostic travel
    for t in served:
        i=TASKS.index(t); vals=[DUR[TASK_IDX[t],LAB_IDX[l]] for l in LAB_LABELS]
        choices.append((min(vals),t,vals))
    choices.sort()
    out=[]
    for _,t,vals in choices:
        order=np.argsort(vals)
        pick=None
        for l in order:
            if cap[int(l)]>0: pick=int(l); break
        if pick is None: return None
        cap[pick]-=1; out.append((t,LAB_LABELS[pick],vals[pick]))
    return out


def heuristic_solution(patterns,teams=3,lab_caps=(4,6),service_min=30,objective_mode='balanced',c=None,meta_dummy=None):
    """Restricted-column beam heuristic using the same V9 objective.

    It is intentionally not exact: only the individually most useful route columns
    enter a width-limited beam. This gives a scalable quality benchmark while
    remaining materially different from the all-column exact MILP.
    """
    if c is None or meta_dummy is None:
        raise ValueError('heuristic_solution requires objective vector/meta from the exact model build')
    nP=meta_dummy['nP']; off_u=meta_dummy['off_u']; off_z=meta_dummy['off_z']; nL=meta_dummy['nL']
    ucost={TASKS[i]:c[off_u+i] for i in range(len(TASKS))}
    best_diag={TASKS[i]:min(c[off_z+i*nL+l] for l in range(nL)) for i in range(len(TASKS))}
    # rank route columns by standalone objective saving vs leaving tasks unserved
    rank=[]
    for pidx,pv in enumerate(patterns):
        ss=set(pv['seq'])
        saving=sum(ucost[t]-best_diag[t] for t in ss)-c[pidx]
        if saving>0: rank.append((saving,pidx,pv))
    shortlist=[z[1] for z in sorted(rank,reverse=True,key=lambda z:z[0])[:1200]]
    # state = (approx objective, [(team,pidx)], covered frozenset, hubcount dict)
    all_u=sum(ucost.values())
    beam=[(all_u,[],frozenset(),{h:0 for h in FIELD_LABELS})]
    width=500
    for k in range(teams):
        cand=[]
        for _,chosen,covered,hc in beam:
            # no route for this team
            served=set(covered)
            approx=sum(c[kk*nP+pp] for kk,pp in chosen)+sum(best_diag[t] for t in served)+sum(ucost[t] for t in TASKS if t not in served)
            cand.append((approx,list(chosen),covered,dict(hc)))
            for pidx in shortlist:
                pv=patterns[pidx]; ss=set(pv['seq'])
                if ss & set(covered) or hc[pv['hub']]>=2: continue
                ch=list(chosen)+[(k,pidx)]; cov=frozenset(set(covered)|ss); h2=dict(hc); h2[pv['hub']]+=1
                approx=sum(c[kk*nP+pp] for kk,pp in ch)+sum(best_diag[t] for t in cov)+sum(ucost[t] for t in TASKS if t not in cov)
                cand.append((approx,ch,cov,h2))
        cand.sort(key=lambda z:z[0]); beam=cand[:width]
    def best_lab_cost(served):
        served=list(served); best=None; bestassign=None
        if not served: return 0.,[]
        for bits in range(2**len(served)):
            caps=list(lab_caps); cost=0.; arr=[]; ok=True
            for q,t in enumerate(served):
                l=(bits>>q)&1
                if l>=nL or caps[l]<=0: ok=False; break
                caps[l]-=1; i=TASKS.index(t); cost+=c[off_z+i*nL+l]; arr.append((t,LAB_LABELS[l],DUR[TASK_IDX[t],LAB_IDX[LAB_LABELS[l]]]))
            if ok and (best is None or cost<best): best=cost; bestassign=arr
        return (best if best is not None else 1e9),(bestassign or [])
    best=None
    for _,chosen,covered,hc in beam:
        lcost,labs=best_lab_cost(covered)
        obj=sum(c[k*nP+p] for k,p in chosen)+sum(ucost[t] for t in TASKS if t not in covered)+lcost
        if best is None or obj<best[0]: best=(obj,chosen,covered,labs)
    obj,chosen,covered,labs=best
    out=[(k,pidx,patterns[pidx]) for k,pidx in chosen]
    return out,sorted(set(TASKS)-set(covered)),labs,float(obj)

def solve_exact_sensitivity():
    rows=[]; route_rows=[]; lab_rows=[]
    for service in [30,60,90]:
        pats=generate_patterns(service_min=service,max_stops=4)
        for mode in ['balanced','response','travel']:
            t0=time.time(); res,c,meta=build_model(pats,teams=3,lab_caps=(4,6),service_min=service,objective_mode=mode); secs=time.time()-t0
            if not res.success and res.x is None: raise RuntimeError(f'MILP failed service={service}, mode={mode}: {res.message}')
            routes,un,labs,obj=decode_solution(res,pats,meta,c)
            hchosen,hun,hlabs,hobj=heuristic_solution(pats,3,(4,6),service,mode,c,meta)
            gap=100*(hobj-obj)/(abs(obj)+1e-12)
            rows.append({'service_time_min':service,'objective_scheme':mode,'exact_objective':obj,'heuristic_objective':hobj,'heuristic_gap_pct':gap,'exact_served_tasks':len(TASKS)-len(un),'heuristic_served_tasks':len(TASKS)-len(hun),'exact_unserved_priority':sum(op[TASKS.index(t)] for t in un),'solver_seconds':secs,'solver_status':res.message,'route_patterns':len(pats),'mip_gap_reported':getattr(res,'mip_gap',np.nan)})
            if service==30 and mode=='balanced':
                for r in routes: route_rows.append({'solution':'exact',**r})
                for k,pidx,p in hchosen: route_rows.append({'solution':'heuristic','team':k+1,**p})
                for t,l,tm in labs: lab_rows.append({'solution':'exact','task':t,'lab':l,'transfer_min':tm})
                for t,l,tm in hlabs: lab_rows.append({'solution':'heuristic','task':t,'lab':l,'transfer_min':tm})
    return pd.DataFrame(rows),pd.DataFrame(route_rows),pd.DataFrame(lab_rows)


# -----------------------------------------------------------------------------
# Multi-instance exact benchmark on calibrated road-time proxy. Purpose: avoid
# claiming one OSRM day proves heuristic quality generally.
# -----------------------------------------------------------------------------
ROAD_MIN_PER_HAV=v8.CAL_MIN_PER_HAV_KM
FIELD_REG=pd.read_csv(OUT/'41_two_echelon_hub_registry_v85.csv')
FIELD_REG=FIELD_REG[FIELD_REG.echelon.str.contains('field')].copy()
DIAG_REG=pd.read_csv(OUT/'41_two_echelon_hub_registry_v85.csv')
DIAG_REG=DIAG_REG[(DIAG_REG.echelon=='diagnostic') & (DIAG_REG.enabled_default==True)].copy()

def hav(lat1,lon1,lat2,lon2): return v8.hav_km(lat1,lon1,lat2,lon2)

def proxy_instance(date,n_tasks=8):
    ev=EVENTS[EVENTS.disc.dt.normalize()==pd.Timestamp(date)].groupby('location_key').size().sort_values(ascending=False).head(n_tasks)
    tasks=list(ev.index)
    coords=D.set_index('location_key').loc[tasks]
    # use 4 nearest jurisdiction anchors to weighted task centroid
    lat=np.average(coords.latitude,weights=ev.to_numpy()); lon=np.average(coords.longitude,weights=ev.to_numpy())
    fr=FIELD_REG.copy(); fr['d']=fr.apply(lambda r:hav(lat,lon,r.latitude,r.longitude),axis=1); fr=fr.nsmallest(4,'d')
    dr=DIAG_REG.copy()
    labels=tasks+['F_'+x for x in fr.hub_id]+['L_'+x for x in dr.hub_id]
    allcoords=[(coords.loc[t].latitude,coords.loc[t].longitude) for t in tasks]+list(zip(fr.latitude,fr.longitude))+list(zip(dr.latitude,dr.longitude))
    n=len(labels); dur=np.zeros((n,n))
    for i,(la,lo) in enumerate(allcoords):
        for j,(lb,lob) in enumerate(allcoords): dur[i,j]=hav(la,lo,lb,lob)*ROAD_MIN_PER_HAV
    work=ev.to_numpy(float); bp=np.array([pri_map.get(t,0) for t in tasks]); w=.65*minmax(bp)+.35*minmax(np.log1p(work)); w=.2+.8*w
    return tasks,labels,dur,w,work,len(fr),len(dr)

def solve_generic_pattern(tasks,labels,dur,weights,n_field,n_lab,service_min=30,teams=3,max_stops=4):
    nT=len(tasks); field_labels=labels[nT:nT+n_field]; lab_labels=labels[nT+n_field:]
    idx={x:i for i,x in enumerate(labels)}
    pats=[]
    for hub in field_labels:
        for r in range(1,max_stops+1):
            for seq in permutations(tasks,r):
                cur=idx[hub]; travel=elapsed=warr=0.
                for t in seq:
                    leg=dur[cur,idx[t]]; travel+=leg; elapsed+=leg; warr+=weights[tasks.index(t)]*elapsed; elapsed+=service_min; cur=idx[t]
                if elapsed<=540: pats.append({'hub':hub,'seq':tuple(seq),'travel_min':travel,'work_min':elapsed,'overtime_min':max(0,elapsed-480),'weighted_response_num':warr})
    nP=len(pats); nL=n_lab; nR=teams*nP; offu=nR; offz=offu+nT; nv=offz+nT*nL; c=np.zeros(nv); sp=weights.sum(); dref=np.median([dur[idx[t],idx[l]] for t in tasks for l in lab_labels]); W=OBJ_W
    for k in range(teams):
        for p,pv in enumerate(pats): c[k*nP+p]=W['field_travel']*pv['travel_min']/(480*teams)+W['weighted_response']*pv['weighted_response_num']/(sp*480)+W['overtime']*pv['overtime_min']/(60*teams)
    for i in range(nT): c[offu+i]=W['unserved_priority']*weights[i]/sp
    for i,t in enumerate(tasks):
        for l,lab in enumerate(lab_labels): c[offz+i*nL+l]=W['diagnostic_transfer']*weights[i]*dur[idx[t],idx[lab]]/(sp*dref)
    rr=[];lb=[];ub=[]
    for k in range(teams): rr.append({k*nP+p:1 for p in range(nP)});lb.append(-np.inf);ub.append(1)
    tp=[[] for _ in range(nT)]
    for p,pv in enumerate(pats):
        for t in pv['seq']: tp[tasks.index(t)].append(p)
    for i in range(nT):
        d={offu+i:1};
        for k in range(teams):
            for p in tp[i]: d[k*nP+p]=1
        rr.append(d);lb.append(1);ub.append(1)
    for i in range(nT): rr.append({offu+i:1,**{offz+i*nL+l:1 for l in range(nL)}});lb.append(1);ub.append(1)
    # equal scenario cap; not empirical
    caps=[math.ceil(nT/nL)]*nL
    for l in range(nL): rr.append({offz+i*nL+l:1 for i in range(nT)});lb.append(-np.inf);ub.append(caps[l])
    A=lil_matrix((len(rr),nv))
    for r,d in enumerate(rr):
        for j,val in d.items(): A[r,j]=val
    res=milp(c,integrality=np.ones(nv),bounds=Bounds(np.zeros(nv),np.ones(nv)),constraints=LinearConstraint(csr_matrix(A),lb,ub),options={'time_limit':45,'mip_rel_gap':0})
    if res.x is None: return np.nan,np.nan,np.nan,len(pats)
    exact=float(res.fun)
    # restricted-column beam heuristic for a fair scalable-vs-exact comparison
    ucost={tasks[i]:c[offu+i] for i in range(nT)}; bestdiag={tasks[i]:min(c[offz+i*nL+l] for l in range(nL)) for i in range(nT)}
    rank=[]
    for p,pv in enumerate(pats):
        ss=set(pv['seq']); saving=sum(ucost[t]-bestdiag[t] for t in ss)-c[p]
        if saving>0: rank.append((saving,p))
    shortlist=[p for _,p in sorted(rank,reverse=True)[:min(600,len(rank))]]
    beam=[(sum(ucost.values()),[],frozenset())]; width=200
    for k in range(teams):
        cand=[]
        for _,chosen,cov in beam:
            basecost=sum(c[kk*nP+pp] for kk,pp in chosen)+sum(bestdiag[t] for t in cov)+sum(ucost[t] for t in tasks if t not in cov)
            cand.append((basecost,list(chosen),cov))
            for p in shortlist:
                ss=set(pats[p]['seq'])
                if ss & set(cov): continue
                ch=list(chosen)+[(k,p)]; cv=frozenset(set(cov)|ss)
                ac=sum(c[kk*nP+pp] for kk,pp in ch)+sum(bestdiag[t] for t in cv)+sum(ucost[t] for t in tasks if t not in cv)
                cand.append((ac,ch,cv))
        cand.sort(key=lambda z:z[0]); beam=cand[:width]
    hbest=None
    for _,chosen,cov in beam:
        served=list(cov); bestlab=None
        for bits in range(2**len(served)) if nL==2 else [0]:
            counts=[0]*nL; lc=0.;ok=True
            for q,t in enumerate(served):
                l=(bits>>q)&1 if nL==2 else 0; counts[l]+=1
                if counts[l]>caps[l]:ok=False;break
                i=tasks.index(t); lc+=c[offz+i*nL+l]
            if ok and (bestlab is None or lc<bestlab):bestlab=lc
        if bestlab is None: continue
        hv=sum(c[k*nP+p] for k,p in chosen)+sum(ucost[t] for t in tasks if t not in cov)+bestlab
        if hbest is None or hv<hbest: hbest=hv
    h=hbest if hbest is not None else sum(ucost.values())
    return exact,h,100*(h-exact)/(abs(exact)+1e-12),len(pats)


def multi_exact_benchmark():
    dates=['2024-11-10','2024-11-20','2024-11-04','2024-11-11','2024-10-31']
    rows=[]
    for dt in dates:
        tasks,labels,dur,w,work,nf,nl=proxy_instance(dt,8)
        t0=time.time(); ex,he,gap,npats=solve_generic_pattern(tasks,labels,dur,w,nf,nl,30,3,4); sec=time.time()-t0
        rows.append({'date':dt,'tasks':len(tasks),'exact_objective':ex,'heuristic_objective':he,'heuristic_gap_pct':gap,'route_patterns':npats,'solver_and_build_seconds':sec,'travel_matrix':'OSRM-calibrated Haversine proxy'})
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Full-scale rolling heuristic — actual 2024 discovery dates, district-day batch
# planning abstraction. Hard 8-hour route limit + service time per district stop.
# This is deliberately NOT an event-level field-capacity claim.
# -----------------------------------------------------------------------------
FIELD_ALL=FIELD_REG.copy().reset_index(drop=True)
LAB_ACTIVE=DIAG_REG.copy().reset_index(drop=True)
DIST_KEY={k:i for i,k in enumerate(D.location_key)}
# proxy minutes: calibrated Haversine, because national all-pairs OSRM is not embedded
NODE_MIN=v8.DIST*v8.CAL_MIN_PER_HAV_KM
FH=np.empty((len(FIELD_ALL),len(D)))
for h,r in FIELD_ALL.iterrows(): FH[h]=[hav(r.latitude,r.longitude,la,lo)*v8.CAL_MIN_PER_HAV_KM for la,lo in zip(D.latitude,D.longitude)]
DL=np.empty((len(D),len(LAB_ACTIVE)))
for i,r in D.iterrows():
    for l,q in LAB_ACTIVE.iterrows(): DL[i,l]=hav(r.latitude,r.longitude,q.latitude,q.longitude)*v8.CAL_MIN_PER_HAV_KM


def large_rolling(policy='proposed',year=2024,teams=4,service_min=30,workday=480):
    from collections import deque
    ev=EVENTS[EVENTS.disc.dt.year==year].copy(); pri=v8.trained_priority(EVENTS,year-1,'full'); pn=minmax(pri)
    daily=ev.groupby([ev.disc.dt.normalize(),'location_key']).size().rename('events').reset_index()
    dates=pd.date_range(f'{year}-01-01',ev.disc.max().normalize(),freq='D')
    bydate={d:g for d,g in daily.groupby('disc')}
    queues=[deque() for _ in range(len(D))]; backlog_units=np.zeros(len(D)); rows=[]
    tot_diag=max(1.,v8.capacity_proxy(EVENTS,year-1)['P50']); lab_caps=np.repeat(tot_diag/max(1,len(LAB_ACTIVE)),len(LAB_ACTIVE)); labq=np.zeros(len(LAB_ACTIVE),float)
    for date in dates:
        g=bydate.get(date); new_batches=0; new_units=0.
        if g is not None:
            for r in g.itertuples():
                node=DIST_KEY.get(r.location_key)
                if node is None: continue
                queues[node].append((date,float(r.events))); backlog_units[node]+=float(r.events); new_batches+=1; new_units+=float(r.events)
        route_time=0.; served=[]
        for k in range(teams):
            active=np.array([i for i,q in enumerate(queues) if q],dtype=int)
            if len(active)==0: break
            ages=np.array([(date-queues[i][0][0]).days for i in active],float)
            units=backlog_units[active]
            if policy=='priority_first': target=int(active[np.argmax(pn[active]*(1+.08*ages))])
            elif policy=='nearest': target=int(active[np.argmin(FH[:,active].min(axis=0))])
            else:
                u_norm=units/(units.max()+1e-12); a_norm=np.minimum(ages/14,1); scores=.60*pn[active]+.25*u_norm+.15*a_norm; target=int(active[np.argmax(scores)])
            hub=int(np.argmin(FH[:,target])); cur=None; elapsed=0.; stops=0
            while stops<6:
                active=np.array([i for i,q in enumerate(queues) if q],dtype=int)
                if len(active)==0: break
                ages=np.array([(date-queues[i][0][0]).days for i in active],float); units=backlog_units[active]
                legs=FH[hub,active] if cur is None else NODE_MIN[cur,active]
                need=legs+service_min; feas=np.where(elapsed+need<=workday+1e-9)[0]
                if len(feas)==0: break
                aa=active[feas]; lleg=legs[feas]; aage=ages[feas]; u=units[feas]
                if policy=='nearest': pick=int(feas[np.argmin(lleg)])
                elif policy=='priority_first': pick=int(feas[np.argmax(pn[aa]*(1+.08*aage))])
                else:
                    benefit=.55*pn[aa]+.25*np.minimum(1,np.log1p(u)/4)+.20*np.minimum(aage/14,1)
                    score=benefit/(lleg+service_min+.10*DL[aa].min(axis=1)+1e-9); pick=int(feas[np.argmax(score)])
                node=int(active[pick]); leg=float(legs[pick]); arr,units_batch=queues[node].popleft(); backlog_units[node]-=units_batch
                elapsed+=leg+service_min; route_time+=leg; cur=node; stops+=1; served.append({'node':node,'arrival':arr,'units':units_batch})
        diag_transfer=0.
        for q in served:
            l=int(np.argmin(DL[q['node']])); labq[l]+=q['units']; diag_transfer+=DL[q['node'],l]*q['units']
        processed=0.
        for l in range(len(labq)):
            x=min(labq[l],lab_caps[l]); labq[l]-=x; processed+=x
        active=np.array([i for i,q in enumerate(queues) if q],dtype=int)
        field_batches=sum(len(queues[i]) for i in active); field_units=float(backlog_units.sum()); penalty=0.
        for i in active:
            for arr,u in queues[i]: penalty+=(.2+.8*pn[i])*(1+(date-arr).days/7)*u
        rows.append({'date':date,'policy':policy,'new_batches':new_batches,'new_workload_events':new_units,'served_batches':len(served),'served_workload_events':sum(q['units'] for q in served),'field_backlog_batches':field_batches,'field_backlog_workload_events':field_units,'priority_age_backlog_penalty':penalty,'diagnostic_queue_events_proxy':labq.sum(),'diagnostic_processed_events_proxy':processed,'field_route_time_min':route_time,'service_time_min_per_stop':service_min,'workday_min':workday,'teams':teams,'diagnostic_transfer_weighted_min':diag_transfer,'planning_unit':'district-day response batch'})
    return pd.DataFrame(rows)

def build_large_results():
    frames=[large_rolling(p,2024,4,30,480) for p in ['nearest','priority_first','proposed']]
    d=pd.concat(frames,ignore_index=True)
    rows=[]
    for p,g in d.groupby('policy'):
        rows.append({'policy':p,'days':len(g),'total_new_batches':g.new_batches.sum(),'total_served_batches':g.served_batches.sum(),'final_field_backlog_batches':g.field_backlog_batches.iloc[-1],'mean_field_backlog_batches':g.field_backlog_batches.mean(),'mean_priority_age_backlog_penalty':g.priority_age_backlog_penalty.mean(),'total_field_route_hours':g.field_route_time_min.sum()/60,'final_diagnostic_queue_events_proxy':g.diagnostic_queue_events_proxy.iloc[-1],'service_time_min':30,'hard_workday_min':480})
    s=pd.DataFrame(rows)
    prop=s[s.policy=='proposed'].iloc[0]
    s['proposed_penalty_reduction_vs_policy_pct']=s.apply(lambda r:0 if r.policy=='proposed' else 100*(1-prop.mean_priority_age_backlog_penalty/(r.mean_priority_age_backlog_penalty+1e-12)),axis=1)
    s['proposed_backlog_reduction_vs_policy_pct']=s.apply(lambda r:0 if r.policy=='proposed' else 100*(1-prop.mean_field_backlog_batches/(r.mean_field_backlog_batches+1e-12)),axis=1)
    return d,s


def epsilon_frontier(service=30):
    # first, minimum travel among solutions serving >=5 tasks; then response-oriented objective under travel budgets
    pats=generate_patterns(service_min=service,max_stops=4)
    # custom objective: field travel + strong unserved, no response; reuse build then override c not easy -> derive travel floor by repeated exact with travel scheme and min_served=5
    base, c, meta = build_model(pats,teams=3,lab_caps=(4,6),service_min=service,objective_mode='travel',min_served=5)
    routes,un,labs,obj=decode_solution(base,pats,meta,c)
    travel0=sum(r['travel_min'] for r in routes)
    out=[]
    for eps in [0,.05,.10,.20]:
        lim=travel0*(1+eps)+1e-6
        res,c2,m2=build_model(pats,teams=3,lab_caps=(4,6),service_min=service,objective_mode='response',eps_travel_limit=lim,min_served=5)
        routes2,un2,labs2,obj2=decode_solution(res,pats,m2,c2)
        out.append({'epsilon_pct':eps*100,'travel_limit_min':lim,'field_travel_min':sum(r['travel_min'] for r in routes2),'weighted_response_num':sum(r['weighted_response_num'] for r in routes2),'served_tasks':len(TASKS)-len(un2),'unserved_priority':sum(op[TASKS.index(t)] for t in un2),'objective_response_scheme':obj2})
    return pd.DataFrame(out)

# Run
exact,route_detail,lab_detail=solve_exact_sensitivity()
exact.to_csv(OUT/'50_v9_exact_milp_vs_heuristic.csv',index=False,encoding='utf-8-sig')
route_detail.to_csv(OUT/'50b_v9_exact_route_detail.csv',index=False,encoding='utf-8-sig')
lab_detail.to_csv(OUT/'50c_v9_exact_lab_assignment.csv',index=False,encoding='utf-8-sig')
multi=multi_exact_benchmark(); multi.to_csv(OUT/'51_v9_multi_instance_exact_gap.csv',index=False,encoding='utf-8-sig')
eps=epsilon_frontier(30); eps.to_csv(OUT/'52_v9_epsilon_constraint_frontier.csv',index=False,encoding='utf-8-sig')
large_daily,large_summary=build_large_results(); large_daily.to_csv(OUT/'53_v9_large_rolling_heuristic_daily.csv',index=False,encoding='utf-8-sig'); large_summary.to_csv(OUT/'53b_v9_large_rolling_heuristic_summary.csv',index=False,encoding='utf-8-sig')

# Small exact model specification table
spec=pd.DataFrame([
('planning_unit','district-day response batch','Exact benchmark uses 8 high-workload district batches from 2024-11-10; not individual carcass jobs.'),
('field_travel','actual OSRM road minutes','Captured table matrix for benchmark only.'),
('field_service_time','30/60/90 min sensitivity','Scenario, not measured Korean mean.'),
('workday','480 min + max 60 min overtime','Scenario hard limit plus penalized overtime.'),
('field_hub_choice','4 candidate jurisdiction anchors','Route-pattern selection chooses the start anchor; only F01 has directly verified 2026 ASF search-team recruitment in V8.5 evidence.'),
('diagnostic_hubs','NIWDC + FarmVet','Conservative V8.5 date-versioned active candidates.'),
('diagnostic_capacity','4 and 6 batch tasks/day','Scenario capacity for exact benchmark only, not measured lab throughput.'),
('unserved','allowed with priority penalty','Represents carryover/backlog in one-day exact benchmark.'),
('large_scale','2024 actual-date rolling heuristic','Uses calibrated national travel proxy and district-day batches; no full-national exact claim.'),
],columns=['component','v9_implementation','claim_boundary'])
spec.to_csv(OUT/'54_v9_model_specification.csv',index=False,encoding='utf-8-sig')

# Figures
plt.figure(figsize=(8,4.7)); g=exact[exact.objective_scheme=='balanced']; plt.plot(g.service_time_min,g.heuristic_gap_pct,marker='o'); plt.axhline(0,linewidth=1); plt.xlabel('Service time scenario (min/stop)'); plt.ylabel('Heuristic optimality gap (%)'); plt.title('V9 exact MILP benchmark — actual OSRM instance'); plt.tight_layout(); plt.savefig(FIG/'v9_exact_gap_service.png',dpi=180); plt.close()
plt.figure(figsize=(8,4.7)); plt.bar(multi.date,multi.heuristic_gap_pct); plt.ylabel('Heuristic optimality gap (%)'); plt.title('V9 multi-instance exact benchmark'); plt.xticks(rotation=25); plt.tight_layout(); plt.savefig(FIG/'v9_multi_exact_gap.png',dpi=180); plt.close()
plt.figure(figsize=(8,4.7)); plt.plot(eps.field_travel_min,eps.weighted_response_num,marker='o');
for _,r in eps.iterrows(): plt.text(r.field_travel_min,r.weighted_response_num,f" ε={r.epsilon_pct:.0f}%",fontsize=8)
plt.xlabel('Field travel minutes'); plt.ylabel('Priority-weighted response numerator'); plt.title('V9 ε-constraint trade-off'); plt.tight_layout(); plt.savefig(FIG/'v9_epsilon_frontier.png',dpi=180); plt.close()
plt.figure(figsize=(9,5));
for p,g in large_daily.groupby('policy'): plt.plot(pd.to_datetime(g.date),g.field_backlog_batches,label=p,linewidth=1.1)
plt.ylabel('Field backlog (district-day batches)'); plt.title('V9 2024 rolling heuristic — hard 8h + 30min service'); plt.legend(); plt.tight_layout(); plt.savefig(FIG/'v9_large_rolling_backlog.png',dpi=180); plt.close()
for f in ['v9_exact_gap_service.png','v9_multi_exact_gap.png','v9_epsilon_frontier.png','v9_large_rolling_backlog.png']: shutil.copy2(FIG/f,ASSET/f)

# Reports
best=exact[(exact.service_time_min==30)&(exact.objective_scheme=='balanced')].iloc[0]
multigap=multi.heuristic_gap_pct
ls=large_summary.set_index('policy')
rep=f'''# ASF DSS V9 — Integrated Optimization Validation Report

## V9 design principle
V9 deliberately avoids a full-national exact MILP. It uses a **small exact integrated route-pattern MILP** to establish solution quality, and a **large rolling heuristic** for the actual 2024 daily workload stream. This prevents computational overclaiming while keeping the optimization academically auditable.

## Small exact benchmark
- Actual date: **2024-11-10**.
- Exact tasks: 8 high-workload district-day response batches from the observed unique-service-event stream.
- Travel matrix: **actual OSRM road-network duration/distance matrix** captured for 10 observed districts, 4 field jurisdiction anchors and 2 diagnostic hubs.
- Teams: 3; field service-time sensitivity: 30/60/90 min per district stop; hard workday 480 min with at most 60 min penalized overtime in route-pattern generation.
- Diagnostic assignment: NIWDC and FarmVet conservative V8.5 active candidates; batch capacities 4/6 are **scenario values**, not measured laboratory capacity.
- Integrated decisions: start field anchor, route/order, served-vs-backlog, diagnostic-facility assignment and overtime.
- Balanced 30-min case: exact objective **{best.exact_objective:.4f}**, heuristic objective **{best.heuristic_objective:.4f}**, optimality gap **{best.heuristic_gap_pct:.2f}%**.

## Multi-instance exact benchmark
Five high-load 2024 dates were solved with the same exact formulation using the V8 OSRM-calibrated national travel proxy. Heuristic gap: median **{multigap.median():.2f}%**, max **{multigap.max():.2f}%**. This is a stronger check than relying on one convenient day, but it is still a benchmark set, not a proof for every future instance.

## ε-constraint analysis
A minimum-service requirement is combined with a travel budget and response-oriented objective. The frontier shows how much priority-weighted response can improve when limited additional field travel is allowed. This is easier to explain operationally than claiming one arbitrary weighted sum is uniquely correct.

## Large 2024 rolling heuristic
- Actual 2024 discovery dates are replayed.
- Planning unit is a **district-day response batch**, not an individual carcass job.
- Four teams, 480-min hard workday and 30-min field-service scenario per district stop.
- National travel uses the OSRM-calibrated Haversine proxy; full 204-node OSRM all-pairs is not claimed.
- Diagnostic layer uses prior-year receipt throughput only as a **system-throughput scenario**, not physical lab capacity.
- Proposed mean priority-age backlog penalty vs nearest: **{100*(1-ls.loc['proposed','mean_priority_age_backlog_penalty']/ls.loc['nearest','mean_priority_age_backlog_penalty']):.1f}% reduction**.
- Proposed mean priority-age backlog penalty vs priority-first: **{100*(1-ls.loc['proposed','mean_priority_age_backlog_penalty']/ls.loc['priority_first','mean_priority_age_backlog_penalty']):.1f}% reduction**.

## What V9 does NOT claim
1. 30/60/90 minutes are measured Korean service times.
2. The seven regional environmental-office anchors are verified ASF team bases. Only the evidence status in the V8.5 registry may be stated.
3. Diagnostic 4/6 exact capacities are measured lab capacities.
4. District-day batches are equivalent to individual carcass jobs.
5. The large national replay is exact or globally optimal.

## Why the model is stronger than V8.5
V8.5 established that service time, work hours and two-echelon operations are necessary. V9 converts those requirements into an auditable optimization architecture and directly measures the scalable heuristic against exact small-instance solutions.
'''
(REP/'V9_RESEARCH_VALIDATION_REPORT.md').write_text(rep,encoding='utf-8')

model='''# V9 Optimization Model Specification

## Two-level solution architecture
### Level A — small exact integrated route-pattern MILP
Binary route-pattern variables choose, for each team, a candidate field start anchor and an ordered feasible route. Binary unserved variables allow operational carryover. Binary diagnostic-assignment variables send served tasks to a diagnostic facility subject to a scenario capacity.

Objective (normalized linear combination):
`0.18 field travel + 0.22 priority-weighted response + 0.38 unserved-priority + 0.12 overtime + 0.10 diagnostic transfer`.

This coefficient set is a transparent **scenario**, not an agency preference. Travel-first and response-first alternatives are solved as sensitivity checks.

Key constraints:
- at most one route pattern per team;
- each task served once or carried over;
- diagnostic assignment iff served;
- diagnostic scenario capacity;
- at most two teams per candidate field anchor;
- route pattern itself enforces service time and work-hour feasibility.

### Level B — large rolling heuristic
Actual 2024 dates are replayed using district-day response batches. Each team has a hard 480-minute field workday and each visited district consumes a service-time scenario. Unserved batches remain in backlog; processed field batches feed a diagnostic throughput queue scenario.

## Exact-vs-scalable principle
V9 does **not** claim the full 204-node dynamic problem is solved exactly. Exact optimization is used where it is computationally credible; the national replay uses a scalable policy whose gap is benchmarked on small instances.
'''
(REP/'V9_MODEL_SPEC.md').write_text(model,encoding='utf-8')

limits='''# V9 Reality / Claim Boundaries

- `delay_days` remains an observed end-to-end discovery-to-receipt lead time, not road travel time.
- Exact benchmark road times are OSRM/OSM estimates, not official agency dispatch logs.
- Field service time is scenario-based until an expert/agency supplies a measured range.
- Regional environmental offices are planning jurisdiction anchors unless the V8.5 evidence registry explicitly verifies an ASF search-team function.
- Diagnostic registry is date-versioned; do not use cancelled institutions as active candidates.
- Diagnostic capacities in the exact benchmark and national rolling replay are scenarios/proxies.
- FCFS/nearest/priority-first are benchmark policies, not claims about current Korean dispatch rules.
- Large replay results are counterfactual simulation results, not measured savings from a deployed system.
'''
(REP/'V9_REALITY_AND_CLAIM_BOUNDARIES.md').write_text(limits,encoding='utf-8')

pres='''# V9 Presentation Guide

Recommended 15-page story:
1. Real ASF response workload and why discovery→receipt lead time matters.
2. What is observed vs latent in the workflow.
3. Two-echelon field-response / diagnostic architecture.
4. V8.5 finding: service time makes unconstrained routing infeasible.
5. V9 decision problem and objective/constraints.
6. Actual OSRM exact benchmark instance.
7. Exact MILP vs heuristic optimality gap.
8. Service-time sensitivity.
9. ε-constraint travel/response frontier.
10. Multi-instance exact-gap results.
11. 2024 actual-date rolling heuristic.
12. Baseline comparison and backlog trade-offs.
13. DSS interface.
14. Limitations / claim boundaries.
15. Deployment roadmap: measured service time, real team bases/capacity, live positive-event feed.

Key phrase: **small problems are solved exactly; large historical operations are solved scalably and checked against the exact benchmark.**
'''
(REP/'V9_PRESENTATION_GUIDE.md').write_text(pres,encoding='utf-8')

qa='''# V9 Expected Q&A

**Why not solve all 204 districts exactly?**  The dynamic routing/location/scheduling problem grows combinatorially. V9 deliberately separates an exact benchmark from the national rolling heuristic and reports the heuristic gap instead of hiding scalability.

**Are the service times real?**  No. 30/60/90 minutes are sensitivity scenarios because a verified Korean average was not found. The model is built so an agency value can replace them directly.

**Are environmental offices actual ASF team depots?**  Not generally claimed. They are jurisdiction anchors; only evidence specifically verified in the V8.5 registry may be described as an ASF search-team function.

**Why call this MILP if routes are pre-generated?**  It is a route-based set-partitioning MILP: each feasible ordered route pattern is a binary column, and the MILP jointly selects routes, backlog decisions and diagnostic assignments. This is a standard exact decomposition style for small routing instances.

**Is diagnostic capacity measured?**  No. The small exact 4/6 capacity and large replay throughput are scenario/proxy values. V9 exposes this rather than treating them as field facts.
'''
(REP/'V9_EXPECTED_QA.md').write_text(qa,encoding='utf-8')

summary={'version':'V9','build_date':'2026-09-19','architecture':'small exact route-pattern MILP + full-year rolling heuristic','exact_instance_date':'2024-11-10','exact_tasks':len(TASKS),'exact_travel':'actual OSRM table matrix','exact_service_sensitivity':[30,60,90],'large_replay_year':2024,'large_planning_unit':'district-day response batch','large_travel':'OSRM-calibrated Haversine proxy','claim_policy':'scenario/proxy parameters explicitly separated from measured facts','balanced_30min_gap_pct':float(best.heuristic_gap_pct),'multi_instance_gap_median_pct':float(multigap.median()),'multi_instance_gap_max_pct':float(multigap.max())}
(OUT/'55_v9_research_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
print('\nEXACT\n',exact.to_string(index=False))
print('\nMULTI\n',multi.to_string(index=False))
print('\nLARGE\n',large_summary.to_string(index=False))

