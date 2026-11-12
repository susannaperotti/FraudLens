"""FraudLens Phase 13: local, hypothesis-only FastAPI Strategy Lab.

Install once in the FraudLens project root:
    uv add fastapi uvicorn
Run:
    uv run python scripts/13_strategy_app.py
Then open:
    http://127.0.0.1:8000

Uses the exact analytical functions from scripts/12_strategy_simulator.py.
No model, claims data, labels, predictions or frozen test files are accessed.
This is a local demonstrator for hypothetical economics, NOT model deployment.
"""
from __future__ import annotations

import importlib.util
import sys
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
PHASE12 = ROOT / "scripts" / "12_strategy_simulator.py"
if not PHASE12.is_file():
    raise FileNotFoundError(
        "Phase 12 is missing. Put 12_strategy_simulator.py in the same scripts folder."
    )

# Reuse the original Phase 12 formulas so the API cannot quietly drift away
# from the approved scenario-only assumptions.
spec = importlib.util.spec_from_file_location("fraudlens_phase12", PHASE12)
assert spec is not None and spec.loader is not None
sim = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = sim
spec.loader.exec_module(sim)

app = FastAPI(
    title="FraudLens — Scenario-only Strategy Lab",
    version="0.13.0",
    description=(
        "Educational hypothetical economic scenarios. No trained fraud model, "
        "real claims, or frozen test outcomes are used."
    ),
)


class ScenarioInput(BaseModel):
    model_config = {"extra": "forbid"}

    claims: int = Field(default=1000, ge=1, le=1000000)
    max_review_fraction: float = Field(default=0.05, ge=0, le=1)
    budget_eur: float = Field(default=5000, ge=0, le=100000000)
    cost_per_review_eur: float = Field(default=100, gt=0, le=10000000)
    prevalence: float = Field(default=0.06, ge=0, le=1)
    manual_hit_rate: float = Field(default=0.09, ge=0, le=1)
    hypothetical_hit_rate: float = Field(default=0.15, ge=0, le=1)
    confirmation_probability: float = Field(default=0.80, ge=0, le=1)
    recovery_probability: float = Field(default=0.60, ge=0, le=1)
    recoverable_eur_per_confirmed_fraud: float = Field(default=2000, ge=0, le=100000000)


def calculate(payload: ScenarioInput) -> dict:
    """Pure scenario calculation. Never reads any file or trained model."""
    assumptions = sim.Assumptions(**payload.model_dump())
    count = sim.review_count(assumptions)
    if count < 1:
        raise ValueError(
            "No investigations are affordable under the current budget and review cap."
        )
    scenarios = [
        sim.evaluate(assumptions, "Random selection (theoretical)", assumptions.prevalence, count),
        sim.evaluate(assumptions, "Manual triage (hypothetical)", assumptions.manual_hit_rate, count),
        sim.evaluate(assumptions, "Prioritization (hypothetical, NOT SVM)", assumptions.hypothetical_hit_rate, count),
    ]
    effective_return = (
        assumptions.confirmation_probability
        * assumptions.recovery_probability
        * assumptions.recoverable_eur_per_confirmed_fraud
    )
    threshold = (
        assumptions.cost_per_review_eur / effective_return if effective_return > 0 else None
    )
    return {
        "evidence_status": "HYPOTHETICAL_ONLY_NOT_VALIDATED",
        "disclosure": "No model or real-world prediction was used; no fraud score is produced.",
        "inputs": payload.model_dump(),
        "review_count": count,
        "break_even_hit_rate": threshold,
        "break_even_feasible": threshold is not None and threshold <= 1,
        "scenario_results": [asdict(x) for x in scenarios],
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "phase": 13, "model_scoring_enabled": False}


@app.get("/api/defaults")
def defaults() -> dict:
    return ScenarioInput().model_dump()


@app.post("/api/simulate")
def simulate(payload: ScenarioInput) -> dict:
    try:
        return calculate(payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


PAGE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FraudLens · Strategy Lab</title>
<style>
:root{--bg:#0d1221;--card:#171f34;--border:#2b3956;--ink:#f2f6ff;--muted:#acbbd4;--teal:#5ce2cb;--violet:#a39aff;--amber:#ffcd83;--red:#ff9a9a}
*{box-sizing:border-box}body{margin:0;background:linear-gradient(160deg,#0c162e,var(--bg) 65%);font:16px/1.45 Inter,system-ui,-apple-system,sans-serif;color:var(--ink)}
main{max-width:1220px;margin:auto;padding:26px 22px 70px}.top{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:15px}
.brand{font-size:24px;font-weight:800;letter-spacing:-.05em}.brand span{color:var(--teal)}.status{border:1px solid #745a40;color:var(--amber);background:#3b2b22;padding:8px 13px;border-radius:50px;font-size:12px;font-weight:750;letter-spacing:.06em}
h1{font-size:clamp(36px,5vw,65px);max-width:850px;line-height:1.05;letter-spacing:-.06em;margin:36px 0 12px}.subtitle{color:var(--muted);font-size:17px;max-width:850px}
.grid{display:grid;grid-template-columns:minmax(280px,400px) minmax(300px,1fr);gap:18px;margin-top:28px}.panel{background:var(--card);border:1px solid var(--border);border-radius:17px;padding:23px}
h2{font-size:18px;margin:0 0 18px}label{display:block;color:#ced8ea;font-size:13px;font-weight:700;margin:15px 0 7px}input{width:100%;background:#10182b;color:var(--ink);border:1px solid #3a4965;border-radius:9px;padding:11px 12px;font:inherit}input:focus{outline:2px solid var(--teal);outline-offset:2px}
.twocol{display:grid;grid-template-columns:1fr 1fr;gap:0 13px}.section-label{color:var(--teal);font-size:12px;letter-spacing:.12em;text-transform:uppercase;font-weight:800;margin:20px 0 2px}
.buttons{display:flex;gap:10px;margin-top:22px;flex-wrap:wrap}button{border:0;background:var(--teal);color:#071924;font-weight:800;padding:12px 15px;border-radius:9px;cursor:pointer}button.secondary{background:#293653;color:var(--ink)}button:hover{filter:brightness(1.08)}
.metric-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.metric{background:#111a2f;border:1px solid var(--border);padding:16px;border-radius:13px}.metric small{display:block;color:var(--muted);font-size:12px}.metric strong{display:block;font-size:clamp(20px,2.6vw,31px);letter-spacing:-.04em;margin-top:5px}
.scenario{border-top:1px solid var(--border);padding:16px 0}.scenario:first-of-type{border-top:0}.s-head{display:flex;justify-content:space-between;gap:12px;align-items:center}.s-head b{font-size:15px}.net{font-size:20px;font-weight:800;white-space:nowrap}.negative{color:var(--red)}.positive{color:var(--teal)}.track{height:8px;background:#0d1529;border-radius:20px;overflow:hidden;margin:11px 0 7px}.fill{height:100%;background:var(--violet);width:0%;transition:width .2s}.small{font-size:12px;color:var(--muted)}.notice{font-size:13px;background:#2e2631;border:1px solid #735971;color:#ffd3d7;border-radius:12px;padding:13px 16px;margin-top:16px}#errors{display:none;background:#42252a;color:#ffc7cc;padding:12px;border-radius:10px;margin:12px 0}#errors.show{display:block}.foot{color:var(--muted);font-size:13px;line-height:1.55;margin-top:22px}
@media(max-width:850px){.grid{grid-template-columns:1fr}.metric-grid{grid-template-columns:repeat(2,1fr)}}@media(max-width:420px){.metric-grid,.twocol{grid-template-columns:1fr}}
</style>
</head>
<body><main>
<div class="top"><div class="brand">FRAUD<span>LENS</span> <span style="color:#91a6c5;font-size:14px;font-weight:500;letter-spacing:0">/ STRATEGY LAB</span></div><span class="status">RESEARCH ONLY · NO LIVE MODEL</span></div>
<h1>Turn investigation budgets into <span style="color:var(--teal)">decision scenarios.</span></h1>
<p class="subtitle">Explore how assumed fraud hit rates, review capacity, and recovery economics change projected outcomes. No claims are classified; every result is hypothetical.</p>
<div class="grid">
<section class="panel"><h2>Scenario assumptions</h2>
<div class="section-label">Operational constraints</div>
<div class="twocol">
<div><label for="claims">Claims in portfolio</label><input id="claims" type="number" min="1" max="1000000" step="1" value="1000"></div>
<div><label for="max_review_fraction">Review capacity (%)</label><input id="max_review_fraction" type="number" min="0" max="100" step="1" value="5"></div>
<div><label for="budget_eur">Investigation budget (€)</label><input id="budget_eur" type="number" min="0" step="500" value="5000"></div>
<div><label for="cost_per_review_eur">Cost per review (€)</label><input id="cost_per_review_eur" type="number" min="0.01" step="10" value="100"></div>
</div>
<div class="section-label">Hypothetical detection rates</div>
<div class="twocol">
<div><label for="prevalence">Fraud prevalence (%)</label><input id="prevalence" type="number" min="0" max="100" step="0.5" value="6"></div>
<div><label for="manual_hit_rate">Manual triage hit rate (%)</label><input id="manual_hit_rate" type="number" min="0" max="100" step="0.5" value="9"></div>
<div><label for="hypothetical_hit_rate">Hypothetical optimized hit rate (%)</label><input id="hypothetical_hit_rate" type="number" min="0" max="100" step="0.5" value="15"></div>
</div>
<div class="section-label">Investigation economics</div>
<div class="twocol">
<div><label for="confirmation_probability">Confirmation rate (%)</label><input id="confirmation_probability" type="number" min="0" max="100" step="5" value="80"></div>
<div><label for="recovery_probability">Recovery probability (%)</label><input id="recovery_probability" type="number" min="0" max="100" step="5" value="60"></div>
<div><label for="recoverable_eur_per_confirmed_fraud">Recoverable per confirmed fraud (€)</label><input id="recoverable_eur_per_confirmed_fraud" type="number" min="0" step="100" value="2000"></div>
</div>
<div class="buttons"><button id="run" type="button">Calculate scenarios</button><button id="reset" type="button" class="secondary">Reset assumptions</button></div>
</section>
<section class="panel">
<h2>Business impact simulation</h2><div id="errors" role="alert"></div>
<div class="metric-grid">
<div class="metric"><small>Affordable reviews</small><strong id="review-count">—</strong></div>
<div class="metric"><small>Break-even hit rate</small><strong id="break-even">—</strong></div>
<div class="metric"><small>Selected-fraud yield</small><strong id="best-yield">—</strong></div>
</div>
<div style="margin-top:24px" id="scenarios" aria-live="polite"><span class="small">Loading hypothetical scenarios…</span></div>
<div class="notice"><strong>Safety & evidence boundary.</strong> The previously tested SVM found 0 frauds in the top 5% of 1996 cases. The optimized scenario displayed here is NOT that model and must never be described as measured accuracy or estimated deployment savings.</div>
<div class="foot">Expected net = (reviews × assumed hit rate × confirmation probability × recovery probability × assumed recoverable value) − (reviews × cost per review). No fixed costs or confidence intervals are included. These are analytical expectations, not insurance forecasts or financial advice.</div>
</section></div>
<p class="foot">FraudLens · Applied ML research prototype · Strategy Lab, Phase 13 · Localhost only. No raw claim records, labels, stored models or frozen test outputs are accessed by this app.</p>
</main>
<script>
const defaults={claims:1000,max_review_fraction:5,budget_eur:5000,cost_per_review_eur:100,prevalence:6,manual_hit_rate:9,hypothetical_hit_rate:15,confirmation_probability:80,recovery_probability:60,recoverable_eur_per_confirmed_fraud:2000};
const percent=new Set(['max_review_fraction','prevalence','manual_hit_rate','hypothetical_hit_rate','confirmation_probability','recovery_probability']);
const euro=n=>new Intl.NumberFormat('en-IE',{style:'currency',currency:'EUR',maximumFractionDigits:0}).format(n);
const num=n=>new Intl.NumberFormat('en-IE',{maximumFractionDigits:0}).format(n);
function formData(){const data={};for(const key of Object.keys(defaults)){const v=Number(document.getElementById(key).value);if(!Number.isFinite(v))throw new Error('Enter a valid number for '+key);data[key]=percent.has(key)?v/100:v;}return data;}
function reset(){for(const [key,value] of Object.entries(defaults)){document.getElementById(key).value=value;}calculate();}
let counter=0;
async function calculate(){const requestId=++counter;const errors=document.getElementById('errors');errors.classList.remove('show');errors.textContent='';try{const res=await fetch('/api/simulate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(formData())});const data=await res.json();if(requestId!==counter)return;if(!res.ok){const detail=data.detail;throw new Error(typeof detail==='string'?detail:JSON.stringify(detail));}render(data);}catch(err){if(requestId!==counter)return;errors.textContent=String(err.message||err);errors.classList.add('show');}}
function render(data){document.getElementById('review-count').textContent=num(data.review_count);const b=data.break_even_hit_rate;document.getElementById('break-even').textContent=b===null?'N/A':(100*b).toFixed(2)+'%';const optimized=data.scenario_results[2];document.getElementById('best-yield').textContent=(100*optimized.selected_fraud_rate_assumed).toFixed(1)+'%';const baseline=Math.max(...data.scenario_results.map(x=>x.expected_recoveries_eur),1);const host=document.getElementById('scenarios');host.replaceChildren();data.scenario_results.forEach(row=>{const wrap=document.createElement('div');wrap.className='scenario';const head=document.createElement('div');head.className='s-head';const title=document.createElement('b');title.textContent=row.strategy;const amount=document.createElement('span');amount.className='net '+(row.expected_net_value_eur>=0?'positive':'negative');amount.textContent=euro(row.expected_net_value_eur);head.append(title,amount);const track=document.createElement('div');track.className='track';const bar=document.createElement('div');bar.className='fill';bar.style.width=(100*row.expected_recoveries_eur/baseline)+'%';track.append(bar);const info=document.createElement('div');info.className='small';info.textContent=`${num(row.reviews)} reviews · ${row.expected_fraud_cases_confirmed.toFixed(2)} expected confirmed · ${euro(row.expected_recoveries_eur)} hypothetical recoveries`;wrap.append(head,track,info);host.append(wrap);});}
document.getElementById('run').addEventListener('click',calculate);document.getElementById('reset').addEventListener('click',reset);
let pending;document.querySelectorAll('input').forEach(input=>input.addEventListener('input',()=>{clearTimeout(pending);pending=setTimeout(calculate,250);}));calculate();
</script>
</body></html>'''


@app.get("/", response_class=HTMLResponse)
def homepage() -> str:
    return PAGE


if __name__ == "__main__":
    import uvicorn

    print("FRAUDLENS PHASE 13 | HYPOTHETICAL STRATEGY LAB")
    print("Open in your browser: http://127.0.0.1:8000")
    print("No raw claims, predictions, models, or frozen 1996 results are accessed.")
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)
