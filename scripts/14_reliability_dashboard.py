"""FraudLens Phase 14 — Local Model Reliability & Strategy Dashboard.

Place this file in FraudLens_Starter/scripts/ alongside Phases 12 and 13.

Commands (from project root):
    uv run python scripts/14_reliability_dashboard.py --check
    uv run python scripts/14_reliability_dashboard.py

Open http://127.0.0.1:8001 while the server is running.
Stop with Control+C (the server is SUPPOSED to stay open).

SAFETY: This script reads ONLY aggregate research reports and frozen status
metadata. It does NOT open raw claims, row-level predictions, model files,
or 1996 test rows; does not train, score, tune, or rewrite any model. Its
business simulator reuses Phase 13's approved hypothetical-only calculation.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
DOCS = ROOT / "docs"
PHASE13 = ROOT / "scripts" / "13_strategy_app.py"

# Only pre-existing AGGREGATE files are on this allowlist.
SOURCES = {
    "cv": REPORTS / "07_all_models_train_cv_comparison.csv",
    "validation": REPORTS / "08_forward_validation_summary.csv",
    "overfit": REPORTS / "07_overfit_diagnostics.csv",
    "test": REPORTS / "10_locked_final_test_metrics.csv",
    "freeze": DOCS / "08_model_selection_freeze.json",
    "complete": DOCS / "10_final_test_complete.json",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def as_number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        v = float(value)
    except (ValueError, TypeError):
        return None
    return v if math.isfinite(v) else None


def as_int(value: Any) -> int | None:
    n = as_number(value)
    return int(n) if n is not None else None


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_reliability() -> dict[str, Any]:
    missing = [str(p.relative_to(ROOT)) for p in SOURCES.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing prior reports: " + ", ".join(missing)
            + ". Restore the previous output files; NEVER re-run the locked 1996 test."
        )
    cv = read_csv(SOURCES["cv"])
    validation = read_csv(SOURCES["validation"])
    overfit = read_csv(SOURCES["overfit"])
    test_rows = read_csv(SOURCES["test"])
    freeze = read_json(SOURCES["freeze"])
    complete = read_json(SOURCES["complete"])

    require(len(test_rows) == 1, "Expected exactly one frozen final-test summary.")
    require(complete.get("state") == "FINAL_TEST_COMPLETE__NO_TUNING_OR_RERUN",
            "Frozen 1996 test state not confirmed.")
    chosen = freeze.get("model_name")
    require(isinstance(chosen, str) and chosen, "No frozen model name in Phase 8 metadata.")
    test = test_rows[0]
    require(test.get("model") == chosen, "Frozen 1996 result does not match selected model.")
    require(str(test.get("test_year")) == "1996", "Unexpected test period.")
    require(str(test.get("trained_on")) == "1994", "Frozen model was not fitted on 1994.")
    require(str(test.get("selected_on")) == "1995", "Frozen selection was not on 1995.")

    by_cv = {r["model"]: r for r in cv}
    by_val = {r["model"]: r for r in validation}
    by_gap = {r["model"]: r for r in overfit}
    require(len(by_cv) == len(cv) == 6, "Unexpected model count in 1994 CV summary.")
    require(set(by_cv) == set(by_val), "1994 and 1995 model lists differ.")
    selected_validation = [r for r in validation if r.get("selected", "").lower() == "true"]
    require(len(selected_validation) == 1 and selected_validation[0]["model"] == chosen,
            "1995 winner differs from frozen metadata.")

    models = []
    for name in by_cv:
        c, v, g = by_cv[name], by_val[name], by_gap.get(name, {})
        models.append({
            "name": name,
            "is_selected": name == chosen,
            "cv_1994": {
                "ap": as_number(c.get("average_precision")),
                "roc_auc": as_number(c.get("roc_auc")),
                "top5_frauds": as_int(c.get("frauds_top5pct")),
                "brier": as_number(c.get("brier_score")),
            },
            "validation_1995": {
                "ap": as_number(v.get("average_precision")),
                "roc_auc": as_number(v.get("roc_auc")),
                "top5_frauds": as_int(v.get("frauds_top5pct")),
                "top5_precision": as_number(v.get("precision_top5pct")),
                "brier": as_number(v.get("brier_score")),
            },
            "cv_overfit_gap": {
                "ap": as_number(g.get("ap_generalization_gap")),
                "roc_auc": as_number(g.get("roc_auc_generalization_gap")),
            },
        })

    chosen_row = next(m for m in models if m["is_selected"])
    test_result = {
        "year": 1996,
        "claims": as_int(test.get("n_test")),
        "fraud_labels": as_int(test.get("frauds_test")),
        "prevalence": as_number(test.get("prevalence_test")),
        "reviews": as_int(test.get("review_n")),
        "frauds_found": as_int(test.get("frauds_top5pct")),
        "precision": as_number(test.get("precision_top5pct")),
        "recall": as_number(test.get("recall_top5pct")),
        "average_precision": as_number(test.get("average_precision")),
        "roc_auc": as_number(test.get("roc_auc")),
        "brier": as_number(test.get("brier_score")),
    }
    # This is an INTEGRITY ASSERTION, not a result to optimize against.
    require(test_result["frauds_found"] == 0 and test_result["reviews"] == 205,
            "Frozen result differs from Phase 10. Stop and inspect the original files.")
    return {
        "project": "FraudLens",
        "evidence_status": "RESEARCH_ONLY_NOT_DEPLOYABLE",
        "model_scoring_enabled": False,
        "frozen_selected_model": chosen,
        "data_protocol": {
            "train": 1994, "validation": 1995, "test": 1996,
            "train_rows": 6142, "validation_rows": 5195,
            "test_rows": test_result["claims"],
            "review_fraction": 0.05,
            "feature_count": 15,
            "feature_status": "PROVISIONAL_NOT_TIME_CERTIFIED",
        },
        "models": models,
        "selected_history": [
            {"period": "1994 · CV", "ap": chosen_row["cv_1994"]["ap"],
             "auc": chosen_row["cv_1994"]["roc_auc"],
             "found": chosen_row["cv_1994"]["top5_frauds"], "reviews": 308},
            {"period": "1995 · Validation", "ap": chosen_row["validation_1995"]["ap"],
             "auc": chosen_row["validation_1995"]["roc_auc"],
             "found": chosen_row["validation_1995"]["top5_frauds"], "reviews": 260},
            {"period": "1996 · Final test", "ap": test_result["average_precision"],
             "auc": test_result["roc_auc"], "found": test_result["frauds_found"],
             "reviews": test_result["reviews"]},
        ],
        "test_1996": test_result,
        "governance": {
            "deployment_recommendation": "DO_NOT_DEPLOY",
            "timing_approval": "0 of 15 features have certified point-in-time availability",
            "possible_leakage": "8 higher-risk features quarantined; remaining 15 still provisional",
            "explainability": "SHAP explanations NOT computed yet; not claimed in this dashboard",
            "calibration": "Brier scores are descriptive, not deployment certification",
            "dataset_warning": "1996 aggregate fraud frequency was seen in Phase 1; no 1996 labels used for fit or selection",
            "evaluation_boundary": "No post-test tuning, rescoring, or new model selection",
        },
        "sources": [str(path.relative_to(ROOT)) for path in SOURCES.values()],
    }


# Reuse the already-tested Phase 13 simulation endpoint/formulas unchanged.
if not PHASE13.is_file():
    raise FileNotFoundError("Place 13_strategy_app.py beside this file in scripts/.")
spec = importlib.util.spec_from_file_location("fraudlens_phase13", PHASE13)
assert spec and spec.loader
phase13 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = phase13
spec.loader.exec_module(phase13)

app = FastAPI(
    title="FraudLens — Model Reliability & Strategy Lab",
    version="0.14.0",
    description="Read-only evidence from aggregate reports; separate scenario-only economics.",
)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "phase": 14, "model_scoring_enabled": False}


@app.get("/api/reliability")
def reliability() -> JSONResponse:
    try:
        data = load_reliability()
        return JSONResponse(data, headers={"Cache-Control": "no-store"})
    except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/defaults")
def defaults() -> dict[str, Any]:
    return phase13.ScenarioInput().model_dump()


@app.post("/api/simulate")
def simulate(payload: phase13.ScenarioInput) -> dict[str, Any]:
    try:
        return phase13.calculate(payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>FraudLens · Reliability Lab</title>
<style>
:root{--bg:#0a1020;--panel:#121d32;--edge:#263652;--muted:#a7b7d2;--white:#f2f5fc;--mint:#5ce4ce;--blue:#86aaff;--amber:#ffc47a;--red:#ff929d;--shade:#0d172b}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 80% -10%,#203557 0,transparent 40%),var(--bg);color:var(--white);font:15px/1.5 -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif}
button,input{font:inherit}button{cursor:pointer}main{max-width:1290px;margin:0 auto;padding:0 26px 70px}
header{min-height:84px;border-bottom:1px solid var(--edge);display:flex;align-items:center;justify-content:space-between;gap:20px;flex-wrap:wrap}
.brand{font-size:25px;font-weight:850;letter-spacing:-.06em}.brand span{color:var(--mint)}.brand small{display:block;font-size:11px;letter-spacing:.18em;text-transform:uppercase;font-weight:600;color:var(--muted)}
.status{color:var(--red);background:#362431;border:1px solid #684052;padding:7px 12px;border-radius:99px;font-size:11px;letter-spacing:.06em;font-weight:800}
nav{display:flex;gap:7px;margin:28px 0;flex-wrap:wrap}nav button{padding:10px 17px;background:transparent;border:1px solid var(--edge);color:var(--muted);border-radius:9px;font-weight:650}nav button.active{background:#263952;border-color:#5b7aa1;color:var(--white)}
h1{font-size:clamp(32px,4.4vw,55px);line-height:1.06;letter-spacing:-.055em;margin:0 0 15px}h2{font-size:20px;letter-spacing:-.02em;margin:0 0 18px}h3{font-size:15px;margin:0 0 10px}.intro{max-width:840px;color:var(--muted);font-size:17px;margin:0 0 27px}
.tab{display:none}.tab.active{display:block}.cards{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px}.card,.panel{border:1px solid var(--edge);border-radius:15px;background:linear-gradient(160deg,#18243b,var(--panel));padding:20px}.card small{color:var(--muted);font-size:12px;display:block}.card strong{display:block;font-size:clamp(25px,3vw,38px);letter-spacing:-.05em;margin:6px 0}.card span{color:var(--muted);font-size:12px}.danger{color:var(--red)!important}.mint{color:var(--mint)!important}.amber{color:var(--amber)!important}
.grid2{display:grid;grid-template-columns:1.05fr .95fr;gap:15px;margin-top:16px}.grid2.equal{grid-template-columns:1fr 1fr}.callout{border-left:4px solid var(--red);background:#2a202d;padding:17px 20px;border-radius:4px 12px 12px 4px;color:#ffd5d9;margin:18px 0 22px}.small{font-size:12px;color:var(--muted)}
.barRow{margin:15px 0}.barTop{display:flex;justify-content:space-between;gap:8px;font-size:13px;margin-bottom:7px}.track{height:11px;background:#0b1426;border-radius:99px;overflow:hidden}.fill{height:100%;border-radius:99px;background:var(--blue);min-width:0}.fill.final{background:var(--red)}.fill.selected{background:var(--mint)}
.scroll{overflow-x:auto}table{border-collapse:collapse;min-width:720px;width:100%;font-variant-numeric:tabular-nums}th,td{padding:12px 13px;text-align:left;border-bottom:1px solid var(--edge);white-space:nowrap;font-size:13px}th{color:var(--muted);font-size:11px;letter-spacing:.06em;text-transform:uppercase;font-weight:700}tr.sel{background:#213747}td b{color:var(--mint)}
.tag{color:var(--mint);font-weight:750;font-size:11px;letter-spacing:.04em}.diag{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}.step{padding:17px 12px;background:var(--shade);border:1px solid var(--edge);border-radius:10px}.step strong{display:block;font-size:21px}.step span{font-size:12px;color:var(--muted)}
.actions{display:flex;gap:10px;flex-wrap:wrap;margin-top:16px}.btn{border:0;border-radius:9px;background:var(--mint);color:#09232c;padding:11px 18px;font-weight:800}.btn.ghost{background:#283c5b;color:white}
.fields{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:13px}.fields label{font-size:12px;color:var(--muted);font-weight:700}.fields input{display:block;width:100%;background:#0b1527;border:1px solid #405575;color:var(--white);border-radius:8px;padding:10px;margin-top:5px}.fields input:focus{outline:2px solid var(--mint)}
.scenario{padding:14px 0;border-top:1px solid var(--edge)}.scenario:first-child{border:0}.scenario header{min-height:unset;border:0}.scenario strong{font-size:18px}.meta{font-size:12px;color:var(--muted)}.pill{display:inline-block;color:var(--amber);border:1px solid #7c6345;padding:5px 9px;border-radius:99px;font-size:11px;font-weight:750}
footer{margin-top:38px;padding-top:22px;border-top:1px solid var(--edge);font-size:12px;color:var(--muted)}#err{display:none;background:#481e2a;color:#ffe2e2;border:1px solid #a65c6d;padding:14px 17px;border-radius:10px;margin:10px 0 20px}#err.show{display:block}.list{padding-left:18px;color:var(--muted)}.list li{margin:9px 0}code{background:#0b1527;color:var(--mint);padding:2px 5px;border-radius:4px}
@media(max-width:850px){.cards{grid-template-columns:repeat(2,1fr)}.grid2,.grid2.equal{grid-template-columns:1fr}}@media(max-width:520px){main{padding:0 15px 40px}.cards,.fields,.diag{grid-template-columns:1fr}.panel{padding:16px}}
</style></head><body><main>
<header><div class="brand">FRAUD<span>LENS</span><small>Model Reliability & Decision Intelligence</small></div><span class="status">NOT DEPLOYABLE · FROZEN TEST</span></header>
<nav aria-label="Dashboard sections"><button class="active" data-tab="overview">Overview</button><button data-tab="models">Model Lab</button><button data-tab="strategy">Strategy Lab</button><button data-tab="governance">Governance</button></nav>
<div id="err" role="alert"></div>
<section class="tab active" id="overview">
<h1>Know when a model<br><span class="mint">cannot be trusted.</span></h1><p class="intro">One independent final test. Transparent failure reporting. Decision scenarios kept strictly separate from measured predictive performance.</p>
<div class="cards" id="metrics"><div class="card">Loading verified aggregate reports…</div></div>
<div class="callout"><strong>Deployment gate: FAILED.</strong> The selected SVM found 0 recorded frauds among 205 highest-risk 1996 claims. No rescoring, tuning, or new model selection is performed here.</div>
<div class="grid2"><div class="panel"><h2>Generalization timeline</h2><div id="timeline"></div><p class="small">1994 = out-of-fold cross-validation; 1995 = forward validation; 1996 = one locked final test. The top-5% budgets differ by year.</p></div>
<div class="panel"><h2>How the experiment was separated</h2><div class="diag"><div class="step"><strong>1994</strong><span>Train + cross-validation<br>6,142 claims</span></div><div class="step"><strong>1995</strong><span>One model selection<br>5,195 claims</span></div><div class="step"><strong>1996</strong><span>Locked final test<br>4,083 claims</span></div></div><p class="small" style="margin-top:20px">Only the SVM was assessed on the frozen 1996 test. Scores for other models in 1996 do not exist in this dashboard.</p><div class="actions"><button class="btn ghost" data-go="models">Inspect model comparison</button></div></div></div>
</section>
<section class="tab" id="models"><h1>Model performance,<br><span class="mint">without cherry-picking.</span></h1><p class="intro">Six models were compared on 1994 CV and one 1995 validation. The final test belongs only to the previously selected SVM.</p>
<div class="panel"><h2>Compare models · AP and frauds in top 5%</h2><div class="scroll"><table><thead><tr><th>Model</th><th>1994 AP</th><th>1995 AP</th><th>1994 top 5%</th><th>1995 top 5%</th><th>CV AP train−val gap</th></tr></thead><tbody id="modelRows"></tbody></table></div><p class="small">Averages and gaps have different definitions: 1994 AP is pooled out-of-fold; overfit gap is mean per-fold train AP minus per-fold validation AP. Dummy top-5% is undefined (no meaningful ranking).</p></div>
<div class="grid2 equal"><div class="panel"><h2>1995 Average Precision</h2><div id="apBars"></div></div><div class="panel"><h2>Overfitting diagnostics · 1994 CV</h2><div id="gapBars"></div><p class="small">Larger gaps can signal overfitting but are not proof. The out-of-time 1995/1996 results tell us that temporal reliability is the main concern.</p></div></div></section>
<section class="tab" id="strategy"><h1>Explore the economics.<br><span class="amber">Not model claims.</span></h1><p class="intro">This calculator uses assumed hit rates and operational costs. It does NOT use the frozen SVM, or any actual fraud predictions.</p>
<div class="grid2"><div class="panel"><h2>Scenario assumptions</h2><div class="fields" id="fields"></div><div class="actions"><button id="calc" class="btn">Recalculate scenarios</button><button id="reset" class="btn ghost">Reset assumptions</button></div></div><div class="panel"><h2>Expected strategy outcomes <span class="pill">HYPOTHETICAL</span></h2><div class="cards" style="grid-template-columns:repeat(2,minmax(0,1fr));margin-bottom:14px" id="scenStats"></div><div id="scenarioRows"></div><p class="small">Positive simulated net value is NOT evidence that FraudLens performs better than manual triage or random selection.</p></div></div></section>
<section class="tab" id="governance"><h1>Research integrity<br><span class="mint">is a product feature.</span></h1><p class="intro">What is supported by the existing evidence—and what is not.</p>
<div class="grid2 equal"><div class="panel"><h2>Evidence & model governance</h2><ul class="list" id="governanceRows"></ul></div><div class="panel"><h2>Explainability status</h2><p class="amber"><strong>SHAP NOT YET COMPUTED</strong></p><p>We can show association tests from train-only EDA, but those would not be individual model explanations. We will only add SHAP after selecting an appropriate background dataset and a training-only explanation protocol.</p><h3>Planned Phase 15</h3><ul class="list"><li>Compute research-only explanations from 1994 data, without rerunning the 1996 test</li><li>Keep explanation claims distinct from causal claims</li><li>Document feature provenance, fairness limitations, and uncertainty</li><li>Display explanations only if the method genuinely supports the chosen estimator</li></ul></div></div>
<div class="panel" style="margin-top:16px"><h2>Verified local aggregate sources</h2><ul class="list" id="sources"></ul><p class="small">No raw data, row-level predictions, serialized model, or individual test outcomes are read by the dashboard API.</p></div></section>
<footer>FraudLens · Educational prototype · Historical dataset (1994–1996) · Local-only dashboard · No production scoring or fraud accusations.</footer>
</main><script>
'use strict';
let research=null,defaults=null;
const $=id=>document.getElementById(id), fmtN=(x,d=3)=>x===null||x===undefined?'—':Number(x).toFixed(d), pct=x=>x===null||x===undefined?'—':(100*x).toFixed(1)+'%', euro=x=>'€'+Number(x).toLocaleString('en-IE',{maximumFractionDigits:0});
const html=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function showError(e){$('err').className='show';$('err').textContent=String(e)}
function tab(name){for(const s of document.querySelectorAll('.tab'))s.classList.toggle('active',s.id===name);for(const b of document.querySelectorAll('nav button'))b.classList.toggle('active',b.dataset.tab===name)}
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>tab(b.dataset.tab)); document.querySelectorAll('[data-go]').forEach(b=>b.onclick=()=>tab(b.dataset.go));
function bar(label,value,max=1,text=null,klass=''){let width=value===null?0:Math.max(0,Math.min(100,100*value/max));return `<div class="barRow"><div class="barTop"><span>${html(label)}</span><strong>${text===null?fmtN(value):html(text)}</strong></div><div class="track"><div class="fill ${klass}" style="width:${width}%"></div></div></div>`}
function render(r){research=r;const t=r.test_1996,m=r.models;
$('metrics').innerHTML=`<div class="card"><small>Recorded frauds in top 5% · 1996</small><strong class="danger">${t.frauds_found} / ${t.fraud_labels}</strong><span>${t.reviews} investigations</span></div><div class="card"><small>Final ROC-AUC</small><strong class="danger">${fmtN(t.roc_auc,3)}</strong><span>Below 0.5 reference</span></div><div class="card"><small>Final Average Precision</small><strong>${fmtN(t.average_precision,4)}</strong><span>1996 positive-label prevalence ${pct(t.prevalence)}</span></div><div class="card"><small>Final recall at 5%</small><strong class="danger">${pct(t.recall)}</strong><span>Not suitable for operational deployment</span></div>`;
$('timeline').innerHTML=r.selected_history.map((s,i)=>bar(s.period,s.found,s.reviews,`${s.found} / ${s.reviews} investigations`,i===2?'final':'selected')).join('')+`<h3 style="margin-top:23px">Selected SVM · Average Precision by period</h3>`+r.selected_history.map((s,i)=>bar(s.period,s.ap,0.14,fmtN(s.ap,4),i===2?'final':'')).join('');
$('modelRows').innerHTML=m.map(x=>`<tr class="${x.is_selected?'sel':''}"><td>${html(x.name)}${x.is_selected?' <span class="tag">· FROZEN WINNER</span>':''}</td><td>${fmtN(x.cv_1994.ap,3)}</td><td>${fmtN(x.validation_1995.ap,3)}</td><td>${x.cv_1994.top5_frauds??'—'}</td><td>${x.validation_1995.top5_frauds??'—'}</td><td>${fmtN(x.cv_overfit_gap.ap,3)}</td></tr>`).join('');
$('apBars').innerHTML=m.filter(x=>x.name!=='dummy_prior').map(x=>bar(x.name,x.validation_1995.ap,0.20,fmtN(x.validation_1995.ap,3),x.is_selected?'selected':'')).join('');
$('gapBars').innerHTML=m.filter(x=>x.cv_overfit_gap.ap!==null).map(x=>bar(x.name,x.cv_overfit_gap.ap,0.12,fmtN(x.cv_overfit_gap.ap,3))).join('');
$('governanceRows').innerHTML=Object.entries(r.governance).map(([k,v])=>`<li><strong>${html(k.replaceAll('_',' '))}:</strong> ${html(v)}</li>`).join('');
$('sources').innerHTML=r.sources.map(s=>`<li><code>${html(s)}</code></li>`).join('');
}
const fields=[['claims','Claims in portfolio','1'],['max_review_fraction','Review capacity (%)','1'],['budget_eur','Investigation budget (€)','100'],['cost_per_review_eur','Cost per review (€)','10'],['prevalence','Assumed fraud prevalence (%)','0.5'],['manual_hit_rate','Assumed manual hit rate (%)','0.5'],['hypothetical_hit_rate','Assumed optimized hit rate (%)','0.5'],['confirmation_probability','Assumed confirmation rate (%)','1'],['recovery_probability','Assumed recovery probability (%)','1'],['recoverable_eur_per_confirmed_fraud','Recoverable per confirmed fraud (€)','100']];
const percentages=new Set(['max_review_fraction','prevalence','manual_hit_rate','hypothetical_hit_rate','confirmation_probability','recovery_probability']);
function populate(x){$('fields').innerHTML=fields.map(([key,label,step])=>`<label for="${key}">${html(label)}<input id="${key}" type="number" step="${step}" min="0" value="${percentages.has(key)?100*x[key]:x[key]}"></label>`).join('')}
function inputs(){let x={};for(const [key] of fields){let raw=$(key).value; if(raw==='') throw Error('Complete the field '+key);let v=Number(raw);if(!Number.isFinite(v)) throw Error('Invalid value for '+key);x[key]=percentages.has(key)?v/100:v}return x}
async function simulate(){try{const res=await fetch('/api/simulate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(inputs())});const obj=await res.json();if(!res.ok)throw Error(obj.detail||'Scenario failed');$('err').className='';
$('scenStats').innerHTML=`<div class="card"><small>Affordable investigations</small><strong>${obj.review_count}</strong></div><div class="card"><small>Break-even assumed hit rate</small><strong>${obj.break_even_hit_rate===null?'N/A':pct(obj.break_even_hit_rate)}</strong></div>`;
$('scenarioRows').innerHTML=obj.scenario_results.map(s=>`<div class="scenario"><div class="barTop"><b>${html(s.strategy)}</b><strong class="${s.expected_net_value_eur>=0?'mint':'danger'}">${euro(s.expected_net_value_eur)}</strong></div><div class="meta">Expected selected frauds: ${fmtN(s.expected_fraud_cases_selected,2)} · Investigations: ${s.reviews} · Assumed hit rate: ${pct(s.selected_fraud_rate_assumed)}</div></div>`).join('');
}catch(e){showError(e.message)}}
$('calc').onclick=simulate;$('reset').onclick=()=>{populate(defaults);simulate()};
(async function(){try{const [a,b]=await Promise.all([fetch('/api/reliability',{cache:'no-store'}),fetch('/api/defaults')]);const r=await a.json(),d=await b.json();if(!a.ok)throw Error(r.detail||'Aggregate research files unavailable');if(!b.ok)throw Error('Strategy defaults unavailable');render(r);defaults=d;populate(d);await simulate()}catch(e){showError(e.message)}})();
</script></body></html>'''


@app.get("/", response_class=HTMLResponse)
def dashboard() -> HTMLResponse:
    return HTMLResponse(PAGE, headers={"Cache-Control": "no-store"})


def main() -> None:
    parser = argparse.ArgumentParser(description="Local read-only reliability dashboard + hypothetical Strategy Lab")
    parser.add_argument("--check", action="store_true", help="Verify research reports; exit without starting server")
    parser.add_argument("--port", type=int, default=8001, help="localhost port (default: 8001)")
    args = parser.parse_args()
    try:
        record = load_reliability()
    except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError) as exc:
        raise SystemExit("FRAUDLENS DATA CHECK FAILED: " + str(exc)) from exc

    print("FRAUDLENS | PHASE 14 — MODEL RELIABILITY LAB", flush=True)
    print("Aggregate source files verified:", len(record["sources"]), flush=True)
    print("Frozen model:", record["frozen_selected_model"], flush=True)
    print("1996 top-5% hits:", record["test_1996"]["frauds_found"], "(NOT DEPLOYABLE)", flush=True)
    print("No raw claims, model artifact or row-level scores accessed.", flush=True)
    if args.check:
        print("CHECK PASSED. No server was started. No model was trained or scored.", flush=True)
        return
    import uvicorn
    print(f"Open http://127.0.0.1:{args.port} — press Control+C to stop.", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, reload=False, log_level="info")


if __name__ == "__main__":
    main()
