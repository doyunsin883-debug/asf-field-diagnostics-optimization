"""Apply the predeclared QAAD gate and plot only recorded experiment CSVs."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE=Path(__file__).resolve().parent
PLAN=json.loads((HERE/'analysis_plan.json').read_text(encoding='utf-8'))
df=pd.read_csv(HERE/'all_policies_comparison.csv')
validation=json.loads((HERE/'experiment_validation.json').read_text(encoding='utf-8'))
assert validation['all_scenarios']==33
assert all(v for checks in validation['checks'].values() for v in checks.values() if isinstance(v,bool))
assert all(x['numeric_equal'] and x['exact_decision_hash_equal'] for x in validation['lambda_zero_checks'])
assert all(x['all_source_numeric_metrics_match'] and x['exact_decisions_and_order_and_nearest_lab_match'] for x in validation['source_proofs'])
base=df[df.service_time_min==30].copy()
old=base[base.policy=='proposed'].iloc[0]
near=base[base.policy=='nearest'].iloc[0]
q=base[base.policy=='qaad'].sort_values('lambda_value').copy()
g=PLAN['main_gate']
q['retention_pass']=q.retained_original_penalty_improvement_pct >= 100*g['penalty_improvement_retention_min']
q['queue_pass']=q.diagnostic_queue_reduction_vs_proposed_pct >= 100*g['mean_end_of_day_diagnostic_queue_reduction_vs_proposed_min']
q['travel_pass']=q.total_field_route_hours < near.total_field_route_hours
q['numerical_pass']=q.retention_pass & q.queue_pass & q.travel_pass
positive=q[q.lambda_value>0].reset_index(drop=True)
qualifying=[]
for i in range(len(positive)-1):
    if bool(positive.iloc[i].numerical_pass) and bool(positive.iloc[i+1].numerical_pass):
        qualifying.append([float(positive.iloc[i].lambda_value),float(positive.iloc[i+1].lambda_value)])
selected=qualifying[0][0] if qualifying else None
repro_path=HERE/'selected_reproduction.json'
reproduced=False
if selected is not None and repro_path.exists():
    rp=json.loads(repro_path.read_text(encoding='utf-8'))
    reproduced=bool(rp['all_csv_bytes_identical'] and rp['decision_hash_equal'] and rp['scenario']['service']==30 and rp['scenario']['lam']==selected)
q.to_csv(HERE/'success_gate_by_lambda.csv',index=False,encoding='utf-8-sig')
result={'numerical_gate_passed':bool(qualifying),'representative_lambda':selected,'adjacent_passing_pairs':qualifying,
        'representative_rule':PLAN['representative_rule'],'reproduction_verified':reproduced,
        'eligible_for_ppt':bool(qualifying) and reproduced,'criteria':g,
        'scope':'30-minute main scenario; no reselection at 60 or 90 minutes',
        'all_results_csv_sha256':hashlib.sha256((HERE/'all_policies_comparison.csv').read_bytes()).hexdigest()}
if selected is not None:
    chosen=q[q.lambda_value==selected].iloc[0]
    result['main_result']=chosen.replace({np.nan:None}).to_dict()
    result['served_event_retention_vs_original_pct']=100*chosen.total_served_workload_events/old.total_served_workload_events
    result['same_lambda_service_results']=df[(df.policy=='qaad') & (df.lambda_value==selected)].replace({np.nan:None}).to_dict('records')
    comparison=pd.concat([base[base.policy!='qaad'],base[(base.policy=='qaad')&(base.lambda_value==selected)]])
    comparison.to_csv(HERE/'representative_policy_comparison.csv',index=False,encoding='utf-8-sig')
(HERE/'success_gate.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')

font=Path('C:/Windows/Fonts/malgun.ttf')
if font.exists():
    font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']='Malgun Gothic'
else:
    available={f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams['font.family']=next((x for x in ['Noto Sans CJK KR','NanumGothic','AppleGothic'] if x in available),'DejaVu Sans')
plt.rcParams.update({'axes.unicode_minus':False,'font.size':12,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.labelcolor':'#152f3e','text.color':'#152f3e','axes.titleweight':'bold','figure.facecolor':'white'})
figs=HERE/'figures';figs.mkdir(exist_ok=True)
teal='#087f79';blue='#527c92';amber='#b75f23'
def save(fig,name):
    fig.savefig(figs/name,dpi=190,bbox_inches='tight');plt.close(fig)
def setup(ax):
    ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True)
    ax.set_xticks(PLAN['lambda_grid']);ax.tick_params(axis='x',labelsize=10)
def mainline(metric,ylabel,title,filename,threshold=None):
    fig,ax=plt.subplots(figsize=(9,5.4));setup(ax)
    ax.plot(q.lambda_value,q[metric],'-o',color=teal,lw=2,ms=6,label='QAAD 후보')
    if threshold is not None:ax.axhline(threshold,color=amber,ls='--',lw=1.5,label='사전 성공 기준')
    if selected is not None:
        row=q[q.lambda_value==selected].iloc[0]
        ax.scatter([selected],[row[metric]],s=110,color=amber,zorder=5,label=f'대표 λ={selected:g}')
    ax.set(xlabel='혼잡 반영 계수 λ',ylabel=ylabel,title=title)
    ax.legend(frameon=False,fontsize=10,loc='best')
    fig.text(.02,.01,'2024년 동일 수요 · 4팀 · 서비스 30분 · 기관당 61 이벤트/일의 대리 가정',fontsize=10)
    fig.tight_layout(rect=[0,.035,1,1]);save(fig,filename)
mainline('penalty_reduction_vs_nearest_pct','최근접 대비 페널티 감소율 (%)','λ에 따른 현장 우선처리 성과','A_lambda_penalty.png',float(old.penalty_reduction_vs_nearest_pct*.8))
mainline('mean_diagnostic_queue_events_proxy','진단 일말 대기 물량 평균 (이벤트)','λ에 따른 후단 진단 대기 물량','B_lambda_queue.png',float(old.mean_diagnostic_queue_events_proxy*.75))
fig,ax=plt.subplots(figsize=(9.5,6));ax.grid(alpha=.2);ax.set_axisbelow(True)
positive=q[q.lambda_value>0]
ax.scatter(positive.mean_priority_age_backlog_penalty/10000,positive.mean_diagnostic_queue_events_proxy,c=blue,s=65,label='QAAD 후보')
ax.scatter([old.mean_priority_age_backlog_penalty/10000],[old.mean_diagnostic_queue_events_proxy],c=amber,marker='X',s=120,label='기존 제안정책 = λ0')
front=q[q.pareto_nondominated_on_tested_lambda_grid.astype(str).str.lower().eq('true')].sort_values('mean_priority_age_backlog_penalty')
ax.plot(front.mean_priority_age_backlog_penalty/10000,front.mean_diagnostic_queue_events_proxy,color=teal,ls='--',lw=1,label='실행 후보 중 비지배해')
offsets={.05:(-10,12),.10:(-34,10),.20:(15,0),.30:(15,0),.50:(-12,13),.75:(-35,-13),1.0:(-7,15)}
for k,(_,r) in enumerate(positive.iterrows()):
    ax.annotate(f"λ{r.lambda_value:g}",(r.mean_priority_age_backlog_penalty/10000,r.mean_diagnostic_queue_events_proxy),xytext=offsets[float(r.lambda_value)],textcoords='offset points',fontsize=10,arrowprops=dict(arrowstyle='-',color='#617480',lw=.6))
if selected is not None:
    row=q[q.lambda_value==selected].iloc[0]
    ax.scatter([row.mean_priority_age_backlog_penalty/10000],[row.mean_diagnostic_queue_events_proxy],c=teal,s=130,marker='D',label=f'대표 λ={selected:g}')
ax.set(xlabel='중요도·대기 누적 페널티 평균 (만 점, 낮을수록 좋음)',ylabel='진단 일말 대기 물량 평균 (이벤트, 낮을수록 좋음)',title='현장 부담과 후단 대기의 Pareto 비교')
ax.legend(frameon=False,fontsize=10,loc='best')
fig.text(.02,.01,'유한한 λ 후보의 비교이며 전역 최적해가 아님 · 진단 이송 부담은 별도 CSV에 함께 보고',fontsize=10)
fig.tight_layout(rect=[0,.035,1,1]);save(fig,'C_pareto_tradeoff.png')
fig,axes=plt.subplots(1,2,figsize=(12,4.8))
for service,color in [(30,teal),(60,blue),(90,amber)]:
    h=df[(df.policy=='qaad')&(df.service_time_min==service)].sort_values('lambda_value')
    axes[0].plot(h.lambda_value,h.penalty_reduction_vs_nearest_pct,'-o',color=color,label=f'{service}분/배치',ms=4)
    axes[1].plot(h.lambda_value,h.mean_diagnostic_queue_events_proxy,'-o',color=color,label=f'{service}분/배치',ms=4)
for ax in axes:
    setup(ax);ax.set_xlabel('혼잡 반영 계수 λ');ax.legend(frameon=False,fontsize=10)
    ax.tick_params(axis='x',labelsize=9,labelrotation=45)
axes[0].set_ylabel('최근접 대비 페널티 감소율 (%)');axes[1].set_ylabel('진단 일말 대기 물량 평균 (이벤트)')
fig.suptitle('서비스시간별 λ 민감도');fig.tight_layout();save(fig,'D_service_sensitivity.png')
print(json.dumps({'eligible_for_ppt':result['eligible_for_ppt'],'numerical_gate_passed':bool(qualifying),'representative_lambda':selected,'adjacent_passing_pairs':qualifying},ensure_ascii=False))

