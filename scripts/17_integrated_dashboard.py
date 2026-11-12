"""FraudLens Phase 17 — Integrated Reliability + SHAP + MLflow dashboard.

Place alongside scripts/13_strategy_app.py and 14_reliability_dashboard.py.

From the FraudLens project root:
    uv run python scripts/17_integrated_dashboard.py --check
    uv run python scripts/17_integrated_dashboard.py

Browser: http://127.0.0.1:8002 . Stop the server with Control+C.

THIS IS A READ-ONLY EDUCATIONAL DASHBOARD. It reads only aggregate report CSVs
and frozen JSON metadata from earlier phases. It DOES NOT import SHAP or MLflow,
open mlflow.db, inspect individual predictions/claim records, load a joblib
model, train/tune/score anything, or re-run the locked 1996 test. Scenario
outputs remain hypothetical, never claims of empirical model effectiveness.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
DOCS = ROOT / 'docs'
REPORTS = ROOT / 'reports'
PHASE14 = SCRIPTS / '14_reliability_dashboard.py'

SHAP_CSV = REPORTS / '15_train_only_shap_importance.csv'
SHAP_META = DOCS / '15_explainability_metadata.json'
MLFLOW_RECEIPT = DOCS / '16_mlflow_logging_receipt.json'
SIGNOFF = DOCS / '09_pretest_integrity.json'
FREEZE = DOCS / '08_model_selection_freeze.json'


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding='utf-8'))
    require(isinstance(data, dict), f'Expected an object in {path.name}')
    return data


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def number(value: Any) -> float:
    x = float(value)
    require(math.isfinite(x), 'Non-finite numeric value in an aggregate report')
    return x


def load_extension() -> dict[str, Any]:
    missing = [str(p.relative_to(ROOT)) for p in (SHAP_CSV, SHAP_META,
                 MLFLOW_RECEIPT, SIGNOFF, FREEZE) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            'Missing Phase 15/16 reports: ' + ', '.join(missing)
            + '. Do not rerun the 1996 final test.')

    shap_meta, receipt = read_json(SHAP_META), read_json(MLFLOW_RECEIPT)
    signoff, freeze = read_json(SIGNOFF), read_json(FREEZE)
    shap_rows = read_csv(SHAP_CSV)

    require(shap_meta.get('status') == 'EXPLORATORY_SHAP_ON_FROZEN_MODEL_TRAIN_1994_ONLY',
            'Unexpected SHAP experiment status')
    require(shap_meta.get('train_year') == 1994, 'SHAP was not computed on 1994')
    require(shap_meta.get('explained_n') == 16 and shap_meta.get('background_n') == 25,
            'Unexpected explanation sample sizes')
    require(shap_meta.get('test_1996_used') is False and
            shap_meta.get('model_retrained') is False and
            shap_meta.get('deployment_approved') is False,
            'SHAP metadata indicates unexpected training/test/deployment activity')
    require(shap_meta.get('model_sha256') == signoff.get('frozen_model_file_sha256'),
            'SHAP model identity does not match frozen sign-off')
    require(shap_meta.get('feature_count') == 15,
            'Unexpected count in SHAP metadata')

    feature_names = freeze.get('features')
    require(isinstance(feature_names, list) and len(feature_names) == 15,
            'Unexpected frozen model feature list')
    require(len(shap_rows) == 15 and
            {r.get('feature') for r in shap_rows} == set(feature_names),
            'SHAP aggregate feature names do not match frozen model')
    shap_features = []
    for r in shap_rows:
        mean_abs = number(r['mean_abs_shap_probability'])
        mean_signed = number(r['mean_signed_shap_probability'])
        require(mean_abs >= 0, 'Negative absolute SHAP magnitude')
        shap_features.append({
            'name': r['feature'],
            'mean_abs': mean_abs,
            'mean_signed': mean_signed,
        })
    shap_features.sort(key=lambda row: row['mean_abs'], reverse=True)
    require(number(shap_meta.get('approximation_error_max', 'NaN')) <= 0.02,
            'SHAP reconstruction error exceeds earlier tolerance')

    require(receipt.get('status') == 'RETROSPECTIVE_LOGGING_COMPLETE',
            'MLflow logging receipt is not complete')
    require(receipt.get('selected_model') == freeze.get('model_name')
            == 'svm_linear_calibrated', 'Selected model mismatch in MLflow receipt')
    require(receipt.get('retraining_performed') is False and
            receipt.get('test_recomputed') is False and
            receipt.get('remote_upload_performed') is False,
            'MLflow receipt records unexpected actions')
    run_ids = receipt.get('run_ids')
    expected_names = {
        'dummy_prior', 'logreg_standard', 'logreg_balanced',
        'svm_linear_calibrated', 'xgboost_regularized',
        'stacking_lr_svm_xgb', 'evidence_and_governance',
    }
    require(isinstance(run_ids, dict) and set(run_ids) == expected_names,
            'Expected six models plus a governance run in local MLflow')
    require(all(isinstance(v, str) and v for v in run_ids.values()),
            'MLflow receipt includes invalid run identifiers')
    sources = receipt.get('source_sha256', {})
    require(isinstance(sources, dict), 'MLflow receipt missing source fingerprints')
    # If Phase 16 logged our frozen final-test aggregate, make sure it has not
    # subsequently been overwritten. This is a file integrity test, not scoring.
    test_report = REPORTS / '10_locked_final_test_metrics.csv'
    key = 'reports/10_locked_final_test_metrics.csv'
    require(key in sources and test_report.is_file() and
            sources[key] == sha256_file(test_report),
            'Final-test aggregate has changed since MLflow registration')

    return {
        'read_only': True,
        'deployment_approved': False,
        'explainability': {
            'method': 'Approximate model-agnostic Kernel SHAP',
            'training_year': 1994,
            'explained_cases': shap_meta['explained_n'],
            'background_cases': shap_meta['background_n'],
            'prediction_target': shap_meta.get('prediction_target', 'fraud probability'),
            'reconstruction_error_max': number(shap_meta['approximation_error_max']),
            'features': shap_features,
            'caveat': ('Small illustrative sample of 1994 training cases; '
                       'not a causal explanation or a diagnosis of 1996 failure.'),
        },
        'mlflow': {
            'experiment': receipt.get('experiment', 'FraudLens frozen evidence'),
            'logged_runs': len(run_ids),
            'model_runs': len(run_ids) - 1,
            'mode': 'Retrospective import of historical aggregate metrics',
            'local_ui': 'http://127.0.0.1:5000',
            'requires_separate_server': True,
            'caveat': ('MLflow was not used to track the original training in real time. '
                       'No fresh 1996 evaluation was performed.'),
        },
        'source_files': [str(p.relative_to(ROOT)) for p in
                         (SHAP_CSV, SHAP_META, MLFLOW_RECEIPT)],
    }


def load_phase14():
    if not PHASE14.is_file():
        raise FileNotFoundError('Missing scripts/14_reliability_dashboard.py')
    spec = importlib.util.spec_from_file_location('fraudlens_phase14_for_17', PHASE14)
    if spec is None or spec.loader is None:
        raise RuntimeError('Cannot import Phase 14 dashboard')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


p14 = load_phase14()
app = FastAPI(title='FraudLens | Integrated Reliability Lab', version='0.17.0')


@app.get('/health')
def health() -> dict[str, Any]:
    return {'status': 'ok', 'phase': 17, 'deployment_approved': False,
            'scoring_enabled': False}


@app.get('/api/reliability')
def reliability() -> JSONResponse:
    try:
        data = p14.load_reliability()
        # The original Phase-14 dashboard predated SHAP; correct the stale
        # explainability status rather than displaying a false statement.
        load_extension()
        data['governance']['explainability'] = (
            'Research-only SHAP completed for 16 training cases from 1994; '
            'small-sample and non-causal; no 1996 SHAP analysis.')
        return JSONResponse(data, headers={'Cache-Control': 'no-store'})
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get('/api/evidence')
def evidence() -> JSONResponse:
    try:
        p14.load_reliability()  # verify frozen 1996 result before displaying
        return JSONResponse(load_extension(), headers={'Cache-Control': 'no-store'})
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get('/api/defaults')
def defaults() -> dict[str, Any]:
    return p14.defaults()


@app.post('/api/simulate')
def simulate(payload: p14.phase13.ScenarioInput) -> dict[str, Any]:
    return p14.simulate(payload)


# Extend the verified Phase-14 HTML without editing its original source file.
EXTRA_TAB = '<button data-tab="evidence">Explainability &amp; MLflow</button>'
EXTRA_PANEL = r'''
<section class="tab" id="evidence">
<h1>Explain the model.<br><span class="mint">Audit the evidence.</span></h1>
<p class="intro">Research-only SHAP interpretations on training cases and retrospective MLflow tracking. The failed final test remains unchanged.</p>
<div class="callout"><strong>Research-only. Do not deploy.</strong> SHAP on a tiny 1994 sample does not explain or repair the failure observed in the 1996 final test.</div>
<div class="cards" id="extStats"><div class="card">Loading frozen evidence…</div></div>
<div class="grid2 equal">
  <div class="panel">
    <h2>Model input importance · Kernel SHAP</h2>
    <p class="small">Average absolute contribution to predicted fraud probability, across 16 training cases. Values are in probability units, not percentages of real-world fraud.</p>
    <div id="shapBars"></div>
    <p class="small" id="shapNote"></p>
  </div>
  <div class="panel">
    <h2>Experiment tracking · MLflow</h2>
    <div id="mlflowInfo"></div>
    <div class="actions"><a class="btn ghost" href="http://127.0.0.1:5000" target="_blank" rel="noopener noreferrer" style="text-decoration:none">Open local MLflow UI</a></div>
    <p class="small">MLflow opens only if you also start its server separately in another terminal. No server is started here automatically.</p>
  </div>
</div>
<div class="panel" style="margin-top:16px"><h2>Evidence provenance</h2><ul class="list" id="extensionSources"></ul></div>
</section>
'''

EXTRA_JS = r'''
function extBar(label,value,max){let width=Math.max(0,Math.min(100,100*value/max));return `<div class="barRow"><div class="barTop"><span>${html(label)}</span><strong>${Number(value).toFixed(5)}</strong></div><div class="track"><div class="fill" style="width:${width}%"></div></div></div>`}
async function loadAdditionalEvidence(){
  try{
    const response=await fetch('/api/evidence',{cache:'no-store'}), item=await response.json();
    if(!response.ok)throw Error(item.detail||'Evidence unavailable');
    const e=item.explainability, m=item.mlflow;
    $('extStats').innerHTML=`<div class="card"><small>Frozen SVM status</small><strong class="danger">NOT DEPLOYABLE</strong><span>0 frauds / 205 investigations in 1996</span></div><div class="card"><small>Explained 1994 claims</small><strong>${e.explained_cases}</strong><span>Training-only SHAP</span></div><div class="card"><small>Reference 1994 claims</small><strong>${e.background_cases}</strong><span>Approximate Kernel SHAP</span></div><div class="card"><small>MLflow historical runs</small><strong>${m.logged_runs}</strong><span>6 model runs + governance index</span></div>`;
    const top=e.features.slice(0,10), max=Math.max(...top.map(x=>x.mean_abs),1e-9);
    $('shapBars').innerHTML=top.map(x=>extBar(x.name,x.mean_abs,max)).join('');
    $('shapNote').textContent=e.caveat;
    $('mlflowInfo').innerHTML=`<div class="scenario"><h3>Tracking mode</h3><p>${html(m.mode)}</p></div><div class="scenario"><h3>Recorded runs</h3><p>${m.model_runs} models and 1 governance evidence index</p></div><div class="scenario"><h3>Limitations</h3><p class="small">${html(m.caveat)}</p></div>`;
    $('extensionSources').innerHTML=item.source_files.map(s=>`<li><code>${html(s)}</code></li>`).join('');
  }catch(e){showError(e.message)}
}
loadAdditionalEvidence();
'''


def build_page() -> str:
    page = p14.PAGE
    nav_mark = '</nav>'
    governance_mark = '<section class="tab" id="governance">'
    footer_mark = '<footer>FraudLens'
    stale_mark = '<p class="amber"><strong>SHAP NOT YET COMPUTED</strong></p>'
    expected = [nav_mark, governance_mark, footer_mark, stale_mark, '</script>']
    for mark in expected:
        require(mark in page, f'Phase 14 HTML changed; missing marker {mark}')
    page = page.replace(nav_mark, EXTRA_TAB + '</nav>', 1)
    page = page.replace(footer_mark, EXTRA_PANEL + footer_mark, 1)
    page = page.replace(stale_mark,
                        '<p class="mint"><strong>SHAP COMPLETE · RESEARCH ONLY</strong></p>', 1)
    page = page.replace(
        '<h3>Planned Phase 15</h3>', '<h3>Phase 15 evidence safeguards</h3>', 1)
    page = page.replace(
        'We can show association tests from train-only EDA, but those would not be individual model explanations. We will only add SHAP after selecting an appropriate background dataset and a training-only explanation protocol.',
        'Training-only SHAP values have now been calculated for 16 illustrative cases, using 25 reference cases from 1994. Open Explainability &amp; MLflow to inspect the aggregate attributions. This is not a causal explanation or a solution to the 1996 failure.', 1)
    page = page.replace(
        '<li>Compute research-only explanations from 1994 data, without rerunning the 1996 test</li>',
        '<li>SHAP was computed on 1994 only, without rerunning the 1996 test</li>', 1)
    page = page.replace('</script>', EXTRA_JS + '\n</script>', 1)
    return page

PAGE = build_page()


@app.get('/', response_class=HTMLResponse)
def dashboard() -> HTMLResponse:
    return HTMLResponse(PAGE, headers={'Cache-Control': 'no-store'})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true',
                        help='Validate aggregate evidence without starting server')
    parser.add_argument('--port', type=int, default=8002,
                        help='Local dashboard port (default 8002)')
    args = parser.parse_args()
    try:
        reliability_data = p14.load_reliability()
        extension_data = load_extension()
        require(reliability_data['test_1996']['frauds_found'] == 0,
                'Locked test does not match documented outcome')
        require(extension_data['mlflow']['logged_runs'] == 7,
                'MLflow receipt has an unexpected run count')
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise SystemExit('FRAUDLENS PHASE 17 CHECK FAILED: ' + str(exc)) from exc
    print('\nFRAUDLENS | PHASE 17 — INTEGRATED RELIABILITY DASHBOARD', flush=True)
    print('Frozen test 1996: 0 frauds found in top 205; NOT DEPLOYABLE', flush=True)
    print('SHAP: 16 training-only explanations; MLflow: 7 retrospective runs', flush=True)
    print('No model loaded/trained/scored; no row-level test data accessed.', flush=True)
    if args.check:
        print('CHECK PASSED. No server started and no files changed.', flush=True)
        return
    import uvicorn
    print(f'Open http://127.0.0.1:{args.port} (Control+C to stop).', flush=True)
    uvicorn.run(app, host='127.0.0.1', port=args.port, reload=False, log_level='info')


if __name__ == '__main__':
    main()
