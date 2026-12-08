import { useState } from "react";
import data from "./results.json";
import Assess from "./Assess.jsx";
import { BarChart, LineChart } from "./charts.jsx";

const REPO = "https://github.com/Dinesh-0707/credit-risk-platform";
const BLUE = "var(--series-1)";
const ORANGE = "var(--series-2)";
const AQUA = "var(--series-3)";
const RED = "var(--raise)";

const pct = (v, d = 1) => `${(v * 100).toFixed(d)}%`;
const money = (v) => `${Math.round(v / 1e6).toLocaleString("en-GB")}m`;
const num = (v, d = 3) => (v === null || v === undefined ? "–" : v.toFixed(d));

function Table({ head, rows }) {
  return (
    <div className="scroll">
      <table>
        <thead>
          <tr>{head.map((h) => <th key={h}>{h}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r[0]}>{r.map((c, i) => <td key={i}>{c}</td>)}</tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Slider({ label, value, min, max, step, format, onChange }) {
  return (
    <label className="slider">
      <span>{label}</span>
      <strong>{format(value)}</strong>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
    </label>
  );
}

function economics(row, lgd, ead, margin) {
  const loss = lgd * ead * row.amountPd;
  return {
    loss,
    expected: margin * (row.amount - row.amountPd) - loss,
    backtest: margin * (row.amount - row.amountDefault) - lgd * ead * row.amountDefault,
  };
}

function Simulator() {
  const s = data.summary;
  const [t, setT] = useState(Math.round(s.threshold * 100) / 100);
  const [lgd, setLgd] = useState(s.lgd);
  const [ead, setEad] = useState(s.ead);
  const [margin, setMargin] = useState(s.margin);

  const curve = data.policy.filter((r) => r.t <= 1);
  const row = curve.find((r) => Math.abs(r.t - t) < 1e-9);
  const now = economics(row, lgd, ead, margin);
  const all = economics(data.policy[data.policy.length - 1], lgd, ead, margin);
  const points = curve.map((r) => economics(r, lgd, ead, margin));
  const best = curve[points.reduce((b, p, i) => (p.expected > points[b].expected ? i : b), 0)].t;

  return (
    <section>
      <h2>What happens if the approval threshold moves?</h2>
      <p>An applicant is approved when the estimated probability of default is below the threshold. Loss, exposure and margin are <strong>assumptions</strong>: the dataset does not contain them.</p>
      <div className="controls">
        <Slider label="Approve when default risk is below" value={t} min={0.01} max={0.4} step={0.01} format={(v) => pct(v, 0)} onChange={setT} />
        <Slider label="Loss given default (assumed)" value={lgd} min={0.05} max={1} step={0.05} format={(v) => pct(v, 0)} onChange={setLgd} />
        <Slider label="Exposure at default (assumed)" value={ead} min={0.05} max={1.5} step={0.05} format={(v) => pct(v, 0)} onChange={setEad} />
        <Slider label="Net margin (assumed)" value={margin} min={0.01} max={0.3} step={0.01} format={(v) => pct(v, 0)} onChange={setMargin} />
      </div>
      <div className="tiles">
        <div><span>Approval rate</span><strong>{pct(row.approved / data.summary.testRows)}</strong></div>
        <div><span>Default rate of approved</span><strong>{pct(row.defaults / row.approved)}</strong></div>
        <div><span>Expected loss</span><strong>{money(now.loss)}</strong></div>
        <div><span>Backtest profit</span><strong>{money(now.backtest)}</strong><small>{money(now.backtest - all.backtest)} vs approving all</small></div>
      </div>
      <LineChart
        label="Profit and loss by approval threshold"
        x={curve.map((r) => r.t)}
        series={[
          { name: "Expected profit", color: BLUE, values: points.map((p) => p.expected) },
          { name: "Backtest profit", color: ORANGE, values: points.map((p) => p.backtest) },
          { name: "Expected loss", color: AQUA, values: points.map((p) => p.loss) },
        ]}
        marker={t}
        xLabel="Threshold"
        xFormat={(v) => pct(v, 0)}
        yFormat={money}
      />
      <p className="note">Highest expected profit on this grid: threshold {pct(best, 0)}. It moves when the assumptions move. Money is in the dataset's unstated currency, over {data.summary.testRows.toLocaleString("en-GB")} test applications, all of which had been granted credit.</p>
    </section>
  );
}

function Applicants() {
  const [i, setI] = useState(0);
  const a = data.examples[i];
  return (
    <section>
      <h2>Why did one applicant get this score?</h2>
      <p className="synthetic"><strong>Synthetic examples.</strong> These records and the small model scoring them are randomly generated to show the explanation screen. They are not real applicants and say nothing about real performance.</p>
      <label className="select">
        Example
        <select value={i} onChange={(e) => setI(Number(e.target.value))}>
          {data.examples.map((e, n) => <option key={e.name} value={n}>{e.name}: {pct(e.pd)} risk</option>)}
        </select>
      </label>
      <div className="tiles">
        <div><span>Estimated probability of default</span><strong>{pct(a.pd)}</strong></div>
        <div><span>Decision at {pct(data.summary.threshold, 0)}</span><strong>{a.pd < data.summary.threshold ? "Approve" : "Decline"}</strong></div>
      </div>
      <p className="legend-text"><span className="swatch" style={{ background: RED }} />raises risk <span className="swatch" style={{ background: BLUE }} />lowers risk (SHAP, log-odds)</p>
      <BarChart
        label="Contribution of each feature"
        rows={[...a.contributions].sort((x, y) => y.logOdds - x.logOdds).map((c) => ({
          label: c.feature,
          value: c.logOdds,
          note: `value ${typeof c.value === "number" ? Number(c.value.toFixed(3)) : c.value ?? "missing"}`,
        }))}
        format={(v) => `${v > 0 ? "+" : ""}${v.toFixed(2)}`}
        color={(r) => (r.value > 0 ? RED : BLUE)}
      />
      <p className="note">SHAP values describe how the model reached its score. They are not causes of default and not advice to an applicant.</p>
    </section>
  );
}

function Performance() {
  return (
    <section>
      <h2>How good is the model?</h2>
      <p>Test set of {data.summary.testRows.toLocaleString("en-GB")} applications. Champion: {data.summary.champion}; ROC-AUC 95% interval {num(data.summary.aucCi[0])} to {num(data.summary.aucCi[1])}.</p>
      <Table
        head={["Model", "ROC-AUC", "PR-AUC", "Brier", "Log loss", "KS"]}
        rows={data.models.map((m) => [m.model, num(m.roc_auc), num(m.pr_auc), num(m.brier, 4), num(m.log_loss, 4), num(m.ks)])}
      />
      <h3>Do the probabilities match reality?</h3>
      <p>Each point is a tenth of applicants. The dashed line is perfect agreement.</p>
      <LineChart
        label="Calibration curve"
        diagonal
        x={data.calibration.map((c) => c.mean_pd)}
        series={[{ name: "Observed default rate", color: BLUE, values: data.calibration.map((c) => c.observed) }]}
        xLabel="Predicted"
        xFormat={(v) => pct(v, 0)}
        yFormat={(v) => pct(v, 0)}
      />
      <h3>By amount of credit history</h3>
      <Table
        head={["History", "Applications", "ROC-AUC", "Predicted", "Observed"]}
        rows={data.segments.map((g) => [g.history, g.n.toLocaleString("en-GB"), num(g.roc_auc), pct(g.mean_pd), pct(g.default_rate)])}
      />
      <p className="note">The group with no history is small, so its figure is very uncertain. There is no out-of-time test: the data has no application date.</p>
      <h3>What drives the score overall?</h3>
      <BarChart
        label="Mean absolute SHAP value by feature"
        rows={data.importance.map((f) => ({ label: f.feature, value: f.mean_abs_shap }))}
        format={(v) => v.toFixed(2)}
        color={() => BLUE}
      />
    </section>
  );
}

function Fairness() {
  const [t, setT] = useState(Math.round(data.summary.threshold * 100) / 100);
  const index = Math.round(t * 100) - 1;
  const chart = (groups, label) => (
    <BarChart
      label={label}
      labelWidth={90}
      rows={groups.map((g) => ({ label: g.group, value: g.repaidDeclined[index], note: `approval ${pct(g.approval[index])}` }))}
      format={(v) => pct(v)}
      color={() => BLUE}
    />
  );
  return (
    <section>
      <h2>Who gets wrongly declined?</h2>
      <p>Share of applicants who <strong>repaid</strong> but would have been declined. Age and gender are not model inputs.</p>
      <div className="controls">
        <Slider label="Approve when default risk is below" value={t} min={0.01} max={0.4} step={0.01} format={(v) => pct(v, 0)} onChange={setT} />
      </div>
      <h3>By age</h3>
      {chart(data.groups.age_band, "Repaid but declined, by age")}
      <h3>By gender</h3>
      {chart(data.groups.gender, "Repaid but declined, by gender")}
      <p className="note">Leaving these attributes out does not hide them. The other inputs recover them: {data.proxy.map((p) => `${p.attribute} AUC ${num(p.auc_from_model_inputs, 2)}`).join(", ")}.</p>
      {data.mitigation.length > 0 && (
        <>
          <h3>Fixes that were tried, at the chosen threshold</h3>
          <Table
            head={["Option", "Under 30", "60+", "Approval", "Profit change"]}
            rows={data.mitigation.map((m) => [m.option, pct(m["declined_repayers_<30"]), pct(m["declined_repayers_60+"]), pct(m.approval_rate), money(m.profit_change)])}
          />
          <p className="note">A threshold per age band treats people differently by age and may be unlawful. These options were compared on test data and need confirming on fresh data.</p>
        </>
      )}
    </section>
  );
}

const TABS = [
  ["Assess an application", Assess],
  ["Threshold simulator", Simulator],
  ["Model performance", Performance],
  ["Fairness", Fairness],
  ["Applicant examples", Applicants],
];

export default function App() {
  const [tab, setTab] = useState(0);
  const Page = TABS[tab][1];
  return (
    <main>
      <header>
        <h1>Lending Decision Lab</h1>
        <p className="warning">Research and educational prototype. <strong>Not a real lending approval system.</strong> Do not use it to make decisions about any person.</p>
      </header>
      <nav>
        {TABS.map(([name], i) => (
          <button key={name} aria-current={i === tab ? "page" : undefined} onClick={() => setTab(i)}>{name}</button>
        ))}
      </nav>
      <Page />
      <footer>
        Aggregate results from the Kaggle Home Credit Default Risk data. <a href={REPO}>Code</a> · <a href={`${REPO}/blob/main/docs/technical_report.md`}>Technical report</a> · <a href={`${REPO}/blob/main/docs/model_card.md`}>Model card</a>
      </footer>
    </main>
  );
}
