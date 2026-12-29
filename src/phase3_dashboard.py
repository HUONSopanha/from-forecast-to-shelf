"""Build the self-contained offline Phase 3 per-item inventory dashboard.

Writes dashboard/dashboard_data.json (exact mirror of reports/tables/phase3_*.csv)
and dashboard/index.html (pure HTML/CSS/vanilla JS + inline SVG, no CDN, no
external network calls, no new packages). Optionally serves on 127.0.0.1 via
stdlib http.server with --serve.

EXPLICIT DISCLOSURE: M5 contains NO real inventory on-hand levels, NO supplier
lead times, NO open purchase orders, and NO cost accounting data. All stock,
lead-time, and cost parameters are explicit synthetic fixed defaults
(L=3, R=1, h=$0.05, b=$1.50, K=$5.00, lost sales).
"""

from __future__ import annotations

import argparse
import functools
import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

from src.phase3_inventory import (
    B,
    CONFIG,
    DASHBOARD_DIR,
    DISCLAIMER,
    H,
    K,
    L,
    LGBM_TEST_CSV,
    CLASSICAL_TEST_CSV,
    MODEL_COMPARISON_CSV,
    POLICIES,
    R,
    TABLES_DIR,
)


def _records(frame: pd.DataFrame) -> list[dict]:
    return json.loads(frame.to_json(orient="records"))


def build_dashboard_data(tables_dir: Path = TABLES_DIR) -> dict:
    """Assemble dashboard_data.json from Phase 3 outputs and Phase 2 provenance."""
    assumptions = json.loads((tables_dir / "phase3_assumptions.json").read_text(encoding="utf-8"))
    policy_summary = pd.read_csv(tables_dir / "phase3_policy_summary.csv")
    item_summary = pd.read_csv(tables_dir / "phase3_item_summary.csv")
    daily = pd.read_csv(tables_dir / "phase3_daily_simulation.csv")

    lgbm = pd.read_csv(LGBM_TEST_CSV)
    classical = pd.read_csv(CLASSICAL_TEST_CSV)
    comparison = pd.read_csv(MODEL_COMPARISON_CSV)

    items = (
        item_summary[["item_id", "dept_id", "starting_stock", "hist_mean_daily_sales", "sell_price_ref"]]
        .drop_duplicates("item_id")
        .sort_values("item_id")
        .reset_index(drop=True)
    )

    return {
        "disclaimer": DISCLAIMER,
        "synthetic_assumptions": True,
        "assumptions": assumptions,
        "config": CONFIG,
        "fixed_defaults": {
            "L": L,
            "R": R,
            "h": H,
            "b": B,
            "K": K,
            "starting_stock_rule": "ceil(L * trailing 28-day val mean sales, d_1886..d_1913)",
            "unmet_demand_handling": "lost_sales",
        },
        "policies": list(POLICIES),
        "items": _records(items),
        "portfolio_summary": _records(policy_summary),
        "item_summaries": _records(item_summary),
        "daily_series": _records(daily),
        "phase2_inputs": {
            "lightgbm_tweedie_n250": {
                "path": "reports/tables/phase2_lightgbm_test_forecasts.csv",
                "rows": int(len(lgbm)),
                "columns": list(lgbm.columns),
            },
            "classical_best_per_item": {
                "path": "reports/tables/phase2_classical_test_forecasts.csv",
                "rows": int(len(classical)),
                "columns": list(classical.columns),
            },
            "model_comparison_rows": int(len(comparison)),
        },
    }


def render_index_html(data: dict) -> str:
    """Return a fully offline self-contained HTML document with embedded data."""
    payload = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    return HTML_TEMPLATE.replace("__DASHBOARD_DATA__", payload)


def build_dashboard(tables_dir: Path = TABLES_DIR, dashboard_dir: Path = DASHBOARD_DIR) -> dict:
    """Write dashboard_data.json and index.html; return their paths."""
    dashboard_dir.mkdir(parents=True, exist_ok=True)
    data = build_dashboard_data(tables_dir)
    (dashboard_dir / "dashboard_data.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8"
    )
    (dashboard_dir / "index.html").write_text(render_index_html(data), encoding="utf-8")
    return {
        "data": str(dashboard_dir / "dashboard_data.json"),
        "html": str(dashboard_dir / "index.html"),
    }


def serve(dashboard_dir: Path = DASHBOARD_DIR, port: int = 8000) -> None:
    """Serve dashboard/index.html on 127.0.0.1 using only the Python stdlib."""
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(dashboard_dir))
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    print(f"Serving {dashboard_dir / 'index.html'} at http://127.0.0.1:{port}/index.html")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>M5 Phase 3 Inventory &amp; Per-Item Dashboard (Synthetic Assumptions)</title>
<style>
  :root { --bg:#0f172a; --panel:#1e293b; --border:#334155; --text:#e2e8f0;
          --muted:#94a3b8; --accent:#38bdf8; --warn:#fbbf24; --ok:#4ade80; --bad:#f87171; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--text);
         font-family:system-ui,-apple-system,Segoe UI,Consolas,monospace; font-size:13px; }
  h1,h2,h3 { margin:0 0 8px 0; font-weight:650; }
  h1 { font-size:19px; } h2 { font-size:15px; color:var(--accent); }
  .wrap { max-width:1280px; margin:0 auto; padding:16px; }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:8px;
          padding:14px; margin-bottom:14px; }
  .banner { border-left:5px solid var(--warn); }
  .disclaimer { color:var(--warn); font-weight:650; line-height:1.5; }
  .kv { display:flex; flex-wrap:wrap; gap:8px 18px; margin-top:8px; }
  .kv span { background:#0b1220; border:1px solid var(--border); border-radius:5px;
             padding:4px 8px; }
  .formula { color:var(--muted); line-height:1.7; margin-top:8px; font-size:12px; }
  table { border-collapse:collapse; width:100%; font-size:12px; }
  th,td { border:1px solid var(--border); padding:5px 7px; text-align:right; }
  th { background:#0b1220; color:var(--accent); position:sticky; top:0; }
  th:first-child,td:first-child,th:nth-child(2),td:nth-child(2) { text-align:left; }
  .scroll { max-height:340px; overflow:auto; border:1px solid var(--border); border-radius:6px; }
  .kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; }
  .kpi { background:#0b1220; border:1px solid var(--border); border-radius:6px; padding:9px 11px; }
  .kpi .lbl { color:var(--muted); font-size:11px; text-transform:uppercase; }
  .kpi .val { font-size:19px; font-weight:700; margin-top:3px; }
  .controls { display:flex; flex-wrap:wrap; gap:12px; align-items:end; }
  .controls label { display:flex; flex-direction:column; gap:4px; color:var(--muted); font-size:11px; }
  select { background:#0b1220; color:var(--text); border:1px solid var(--border);
           border-radius:5px; padding:6px 9px; font:inherit; min-width:170px; }
  .grid2 { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
  svg { width:100%; height:auto; background:#0b1220; border:1px solid var(--border); border-radius:6px; }
  .legend { display:flex; flex-wrap:wrap; gap:12px; color:var(--muted); font-size:11px; margin-top:6px; }
  .swatch { display:inline-block; width:12px; height:3px; vertical-align:middle; margin-right:4px; }
  .note { color:var(--muted); font-size:11px; margin-top:6px; }
  @media(max-width:900px){ .grid2{grid-template-columns:1fr;} }
</style>
</head>
<body>
<div class="wrap">
  <h1>M5 Forecast to Shelf — Phase 3 Inventory &amp; Local Per-Item Dashboard</h1>
  <div class="card banner">
    <h2>Assumptions &amp; Cost Model (Synthetic, Explicit)</h2>
    <div class="disclaimer" id="disclaimer"></div>
    <div class="note"><b>Fixed synthetic defaults:</b> L=3 days, R=1 day,
      starting stock = ceil(3 &times; pre-test val trailing 28-day mean sales),
      lost sales (no backorders), h=$0.05/unit/day, b=$1.50/unit lost, K=$5.00/order.</div>
    <div class="kv" id="banner-kv"></div>
    <div class="formula">
      Horizon-safe lookup: <code>utilde = u if u &lt;= 27 else 21 + (u % 7)</code> (final week of already-issued 28-day Phase 2 forecast).<br>
      Safety stock (no double-counting of p90 / z_0.90): <code>SS_i,L(t) = sqrt(sum_{u=t}^{t+L-1} max(0, p90(utilde) - p50(utilde))^2)</code><br>
      Reorder point: <code>ROP_i(t) = sum p50(utilde) over L + SS_i,L(t)</code> &nbsp;|&nbsp;
      Order-up-to: <code>S_i(t) = sum p50(utilde) over L+R + SS_i,L(t)</code><br>
      Order qty: <code>IP = on_hand + on_order; Q = max(0, ceil(S - IP)) if IP &lt;= ROP else 0</code>.
      Leak-free: decision never receives <code>y_true</code>; demand realized only after decision.
    </div>
  </div>

  <div class="card">
    <h2>Portfolio Comparison (28-Day Leak-Free Replay, 50 Items x 28 Days = 1,400 Item-Days Each)</h2>
    <div class="kpis" id="portfolio-kpis"></div>
    <div class="scroll" style="margin-top:12px;"><table id="portfolio-table"></table></div>
  </div>

  <div class="card">
    <h2>Per-Item Explorer</h2>
    <div class="controls">
      <label>Department (filter)<select id="dept"></select></label>
      <label>Item ID<select id="item"></select></label>
      <label>Policy<select id="policy"></select></label>
    </div>
    <div class="kpis" id="item-kpis" style="margin-top:12px;"></div>
  </div>

  <div class="grid2">
    <div class="card">
      <h2>Chart 1 — Forecast &amp; 80% Interval vs Realized Demand</h2>
      <div id="chart-forecast"></div>
      <div class="legend">
        <span><i class="swatch" style="background:#38bdf8"></i>p50</span>
        <span><i class="swatch" style="background:#fbbf24"></i>y_pred</span>
        <span><i class="swatch" style="background:#4ade80"></i>y_true</span>
        <span><i class="swatch" style="background:#475569;height:10px"></i>p10-p90 band</span>
      </div>
    </div>
    <div class="card">
      <h2>Chart 2 — On-Hand Trajectory, ROP / S &amp; Recommended Orders</h2>
      <div id="chart-inventory"></div>
      <div class="legend">
        <span><i class="swatch" style="background:#38bdf8"></i>end_on_hand</span>
        <span><i class="swatch" style="background:#f87171"></i>ROP</span>
        <span><i class="swatch" style="background:#c084fc"></i>S (order-up-to)</span>
        <span><i class="swatch" style="background:#4ade80;height:10px"></i>order_qty (right axis)</span>
      </div>
    </div>
  </div>

  <div class="card">
    <h2>Daily Decision Table (28 Days)</h2>
    <div class="scroll"><table id="daily-table"></table></div>
    <div class="note">All stock, lead-time, and cost values are simulated synthetic defaults, not real Walmart operational data.</div>
  </div>
</div>

<script id="dashboard-data" type="application/json">__DASHBOARD_DATA__</script>
<script>
(function(){
  const DATA = JSON.parse(document.getElementById('dashboard-data').textContent);
  const fmt = (v,d=2)=> (v===null||v===undefined||isNaN(v))?'-':Number(v).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d});
  const esc = s=> String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

  function kpiHtml(cards){
    return cards.map(c=>`<div class="kpi"><div class="lbl">${esc(c.lbl)}</div><div class="val">${esc(c.val)}</div></div>`).join('');
  }
  function tableHtml(cols, rows){
    const head='<thead><tr>'+cols.map(c=>`<th>${esc(c.lbl)}</th>`).join('')+'</tr></thead>';
    const body='<tbody>'+rows.map(r=>'<tr>'+cols.map(c=>`<td>${esc(c.fmt?c.fmt(r[c.key]):r[c.key])}</td>`).join('')+'</tr>').join('')+'</tbody>';
    return head+body;
  }

  document.getElementById('disclaimer').textContent = DATA.disclaimer;
  const fd = DATA.fixed_defaults;
  document.getElementById('banner-kv').innerHTML = [
    ['Lead time L', fd.L+' days'], ['Review period R', fd.R+' day'],
    ['Starting stock', fd.starting_stock_rule], ['Unmet demand', fd.unmet_demand_handling],
    ['Holding h', '$'+fd.h.toFixed(2)+'/unit/day'], ['Stockout b', '$'+fd.b.toFixed(2)+'/unit lost'],
    ['Fixed order K', '$'+fd.K.toFixed(2)+'/order']
  ].map(([k,v])=>`<span><b>${esc(k)}:</b> ${esc(v)}</span>`).join('');

  document.getElementById('portfolio-kpis').innerHTML = kpiHtml(
    DATA.portfolio_summary.map(p=>({lbl:p.policy+' | total cost',val:'$'+fmt(p.total_cost,2)})));
  const portCols = [
    {key:'policy',lbl:'Policy'},
    {key:'stockout_rate',lbl:'Stockout Rate',fmt:v=>fmt(v,4)},
    {key:'fill_rate',lbl:'Fill Rate',fmt:v=>fmt(v,4)},
    {key:'ending_on_hand',lbl:'Ending On-Hand',fmt:v=>fmt(v,0)},
    {key:'ending_on_order',lbl:'Ending On-Order',fmt:v=>fmt(v,0)},
    {key:'avg_daily_on_hand',lbl:'Avg Daily On-Hand',fmt:v=>fmt(v,2)},
    {key:'holding_cost',lbl:'Holding $',fmt:v=>fmt(v,2)},
    {key:'stockout_cost',lbl:'Stockout $',fmt:v=>fmt(v,2)},
    {key:'order_cost',lbl:'Order $',fmt:v=>fmt(v,2)},
    {key:'total_cost',lbl:'Total $',fmt:v=>fmt(v,2)}
  ];
  document.getElementById('portfolio-table').innerHTML = tableHtml(portCols, DATA.portfolio_summary);

  const deptSel=document.getElementById('dept');
  const itemSel=document.getElementById('item');
  const policySel=document.getElementById('policy');
  const depts=['All'].concat([...new Set(DATA.items.map(i=>i.dept_id))].sort());
  deptSel.innerHTML=depts.map(d=>`<option value="${esc(d)}">${esc(d)}</option>`).join('');
  policySel.innerHTML=DATA.policies.map(p=>`<option value="${esc(p)}">${esc(p)}</option>`).join('');

  function populateItems(){
    const dept=deptSel.value;
    const list=DATA.items.filter(i=>dept==='All'||i.dept_id===dept);
    itemSel.innerHTML=list.map(i=>`<option value="${esc(i.item_id)}">${esc(i.item_id)} (${esc(i.dept_id)})</option>`).join('');
    render();
  }
  deptSel.addEventListener('change',populateItems);
  itemSel.addEventListener('change',render);
  policySel.addEventListener('change',render);

  function svgEl(w,h){ return `<svg viewBox="0 0 ${w} ${h}">`; }

  function renderForecast(rows){
    const W=600,H=300,ml=44,mr=12,mt=14,mb=30,iw=W-ml-mr,ih=H-mt-mb;
    const vals=[]; rows.forEach(r=>[r.p10,r.p50,r.p90,r.forecast_y_pred,r.actual_demand].forEach(v=>vals.push(v)));
    const lo=Math.min(...vals,0), hi=Math.max(...vals,1)*1.05;
    const X=t=>ml+(t/27)*iw, Y=v=>mt+ih-((v-lo)/(hi-lo||1))*ih;
    let s=svgEl(W,H);
    for(let g=0;g<=4;g++){ const v=lo+(hi-lo)*g/4, y=Y(v);
      s+=`<line x1="${ml}" y1="${y}" x2="${W-mr}" y2="${y}" stroke="#334155" stroke-width="1"/>`+
         `<text x="${ml-6}" y="${y+4}" fill="#94a3b8" font-size="10" text-anchor="end">${fmt(v,0)}</text>`; }
    for(let t=0;t<28;t+=7){ s+=`<text x="${X(t)}" y="${H-10}" fill="#94a3b8" font-size="10" text-anchor="middle">d_${1914+t}</text>`; }
    const upper=rows.map((r,i)=>`${X(i)},${Y(r.p90)}`).join(' ');
    const lower=rows.slice().reverse().map((r,ri)=>`${X(27-ri)},${Y(r.p10)}`).join(' ');
    s+=`<polygon points="${upper} ${lower}" fill="#475569" opacity="0.35"/>`;
    const line=(key,color,dash)=>`<polyline fill="none" stroke="${color}" stroke-width="2" ${dash?'stroke-dasharray="5,3"':''} points="${rows.map((r,i)=>`${X(i)},${Y(r[key])}`).join(' ')}"/>`;
    s+=line('p50','#38bdf8','')+line('forecast_y_pred','#fbbf24','1')+line('actual_demand','#4ade80','');
    s+='</svg>';
    return s;
  }

  function renderInventory(rows){
    const W=600,H=300,ml=44,mr=42,mt=14,mb=30,iw=W-ml-mr,ih=H-mt-mb;
    const vals=[]; rows.forEach(r=>[r.end_on_hand,r.rop,r.order_up_to].forEach(v=>vals.push(v)));
    const lo=0, hi=Math.max(...vals,1)*1.08;
    const maxQ=Math.max(...rows.map(r=>r.order_qty),1);
    const X=t=>ml+(t/27)*iw, Y=v=>mt+ih-((v-lo)/(hi-lo||1))*ih, YQ=q=>mt+ih-(q/maxQ)*(ih*0.55);
    let s=svgEl(W,H);
    for(let g=0;g<=4;g++){ const v=lo+(hi-lo)*g/4, y=Y(v);
      s+=`<line x1="${ml}" y1="${y}" x2="${W-mr}" y2="${y}" stroke="#334155" stroke-width="1"/>`+
         `<text x="${ml-6}" y="${y+4}" fill="#94a3b8" font-size="10" text-anchor="end">${fmt(v,0)}</text>`; }
    for(let t=0;t<28;t+=7){ s+=`<text x="${X(t)}" y="${H-10}" fill="#94a3b8" font-size="10" text-anchor="middle">d_${1914+t}</text>`; }
    const bw=iw/28*0.6;
    rows.forEach((r,i)=>{ if(r.order_qty>0){ const y=YQ(r.order_qty);
      s+=`<rect x="${X(i)-bw/2}" y="${y}" width="${bw}" height="${mt+ih-y}" fill="#4ade80" opacity="0.45"/>`; }});
    const line=(key,color,dash)=>`<polyline fill="none" stroke="${color}" stroke-width="2" ${dash?'stroke-dasharray="5,3"':''} points="${rows.map((r,i)=>`${X(i)},${Y(r[key])}`).join(' ')}"/>`;
    s+=line('rop','#f87171','1')+line('order_up_to','#c084fc','1')+line('end_on_hand','#38bdf8','');
    s+=`<text x="${W-mr+4}" y="${mt+10}" fill="#4ade80" font-size="10">Q max ${fmt(maxQ,0)}</text>`;
    s+='</svg>';
    return s;
  }

  const dailyCols=[
    {key:'date',lbl:'Date'},{key:'d',lbl:'d'},{key:'p50',lbl:'p50',fmt:v=>fmt(v,2)},
    {key:'p90',lbl:'p90',fmt:v=>fmt(v,2)},{key:'safety_stock',lbl:'SS',fmt:v=>fmt(v,2)},
    {key:'rop',lbl:'ROP',fmt:v=>fmt(v,2)},{key:'order_up_to',lbl:'S',fmt:v=>fmt(v,2)},
    {key:'start_on_hand',lbl:'Start OH',fmt:v=>fmt(v,0)},{key:'on_order_start',lbl:'On Order',fmt:v=>fmt(v,0)},
    {key:'order_qty',lbl:'Order Q',fmt:v=>fmt(v,0)},{key:'actual_demand',lbl:'Demand',fmt:v=>fmt(v,0)},
    {key:'end_on_hand',lbl:'End OH',fmt:v=>fmt(v,0)},{key:'lost_sales',lbl:'Lost',fmt:v=>fmt(v,0)},
    {key:'total_cost',lbl:'Cost $',fmt:v=>fmt(v,2)}
  ];

  function render(){
    const item=itemSel.value, policy=policySel.value;
    const itemMeta=DATA.items.find(i=>i.item_id===item);
    const sum=DATA.item_summaries.find(s=>s.policy===policy&&s.item_id===item);
    const rows=DATA.daily_series.filter(r=>r.policy===policy&&r.item_id===item).sort((a,b)=>a.t-b.t);
    const cards=[
      {lbl:'Starting Stock',val:fmt(itemMeta.starting_stock,0)},
      {lbl:'Fill Rate',val:fmt(sum.fill_rate,4)},
      {lbl:'Stockout Days',val:fmt(sum.stockout_rate*28,0)+' / 28'},
      {lbl:'Ending On-Hand',val:fmt(sum.ending_on_hand,0)},
      {lbl:'Orders Placed',val:fmt(sum.total_orders_placed,0)},
      {lbl:'Total Cost',val:'$'+fmt(sum.total_cost,2)},
      {lbl:'Sell Price @ d_1913 (ref)',val:'$'+fmt(itemMeta.sell_price_ref,2)}
    ];
    document.getElementById('item-kpis').innerHTML=kpiHtml(cards);
    document.getElementById('chart-forecast').innerHTML=renderForecast(rows);
    document.getElementById('chart-inventory').innerHTML=renderInventory(rows);
    document.getElementById('daily-table').innerHTML=tableHtml(dailyCols,rows);
  }

  populateItems();
})();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", action="store_true", help="Serve dashboard on 127.0.0.1")
    parser.add_argument("--port", type=int, default=8000, help="Local port for --serve")
    args = parser.parse_args()
    paths = build_dashboard()
    print(paths["data"])
    print(paths["html"])
    if args.serve:
        serve(port=args.port)


if __name__ == "__main__":
    main()
