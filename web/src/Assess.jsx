import { useState } from "react";
import data from "./results.json";
import { BarChart } from "./charts.jsx";
import { score } from "./score.js";

const form = data.form;
const DECLINE = data.summary.threshold;
const REVIEW = DECLINE / 2;
const pct = (v, d = 1) => `${(v * 100).toFixed(d)}%`;

const BANDS = {
  approve: { title: "APPROVE", icon: "✓", level: "LOW", text: "Lower risk under the illustrative policy" },
  review: { title: "REVIEW", icon: "!", level: "MEDIUM", text: "Moderate risk: manual review" },
  decline: { title: "DECLINE", icon: "✕", level: "HIGH", text: "At or above the break-even risk" },
};
const band = (pd) => (pd >= DECLINE ? "decline" : pd >= REVIEW ? "review" : "approve");

/* Related fields share one effect, so they are shown together. */
const FACTORS = {
  "Loan size and affordability": ["credit_amount", "credit_to_income", "annuity_to_income", "annuity_to_credit"],
  "External score": ["external_score"],
  "Employment": ["years_employed", "not_employed_flag"],
  "Late instalments": ["inst_late_share"],
  "Past refusals": ["prev_refused_share"],
  "Card utilisation": ["cc_avg_utilisation"],
  "Debt to credit": ["bureau_debt_ratio"],
  "Open credits": ["bureau_active_count"],
  "Credit enquiries": ["bureau_enquiries_year"],
  "Education": ["education"],
  "Loan type": ["contract_type"],
  "Home ownership": ["owns_realty"],
  "Car ownership": ["owns_car"],
};

const START = {
  income: Math.round(form.defaults.income),
  amount: Math.round(form.defaults.credit_amount),
  annuity: Math.round(form.defaults.annuity),
  contract: "Cash loans",
  home: "1",
  car: "0",
  education: "Secondary / secondary special",
  employed: "5",
  notEmployed: false,
  external: "0.50",
  active: "1",
  debt: "25",
  utilisation: "",
  late: "0",
  refused: "0",
  enquiries: "1",
};

const optional = (text, scale = 1) => (text === "" ? null : Number(text) / scale);

function toModel(f) {
  return {
    credit_amount: Number(f.amount),
    credit_to_income: f.amount / f.income,
    annuity_to_income: f.annuity / f.income,
    annuity_to_credit: f.annuity / f.amount,
    years_employed: f.notEmployed ? null : optional(f.employed),
    external_score: optional(f.external),
    bureau_active_count: optional(f.active),
    bureau_debt_ratio: optional(f.debt, 100),
    cc_avg_utilisation: optional(f.utilisation, 100),
    inst_late_share: optional(f.late, 100),
    prev_refused_share: optional(f.refused, 100),
    bureau_enquiries_year: optional(f.enquiries),
    contract_type: f.contract,
    education: f.education,
    owns_realty: f.home,
    owns_car: f.car,
    not_employed_flag: f.notEmployed ? "1" : "0",
  };
}

function Gauge({ pd }) {
  const arc = (from, to) => {
    const point = (v) => [110 - 90 * Math.cos(Math.PI * v), 110 - 90 * Math.sin(Math.PI * v)];
    const [x1, y1] = point(from);
    const [x2, y2] = point(to);
    return `M ${x1} ${y1} A 90 90 0 0 1 ${x2} ${y2}`;
  };
  return (
    <svg className="gauge" viewBox="0 0 220 135" role="img" aria-label={`Default probability ${pct(pd)}`}>
      <path d={arc(0, 1)} className="gauge-track" />
      <path d={arc(0, Math.max(pd, 0.005))} className={`gauge-fill ${band(pd)}`} />
      <text x="110" y="105" textAnchor="middle" className="gauge-value">{pct(pd)}</text>
      <text x="110" y="127" textAnchor="middle" className="tick">DEFAULT PROBABILITY</text>
    </svg>
  );
}

export default function Assess() {
  const [f, setF] = useState(START);
  const [result, setResult] = useState(() => score(form, toModel(START)));
  const [stale, setStale] = useState(false);
  const [tab, setTab] = useState("risk");

  const set = (key) => (e) => {
    setF({ ...f, [key]: e.target.type === "checkbox" ? e.target.checked : e.target.value });
    setStale(true);
  };
  const submit = (e) => {
    e.preventDefault();
    setResult(score(form, toModel(f)));
    setStale(false);
  };
  const number = (key, label, props = {}) => (
    <label>
      {label}
      <input type="number" step="any" min="0" value={f[key]} onChange={set(key)} {...props} />
    </label>
  );
  const select = (key, label, options) => (
    <label>
      {label}
      <select value={f[key]} onChange={set(key)}>
        {options.map(([value, text]) => <option key={value} value={value}>{text}</option>)}
      </select>
    </label>
  );
  const yesNo = [["1", "Yes"], ["0", "No"]];
  const b = BANDS[band(result.pd)];
  const factors = Object.entries(FACTORS)
    .map(([label, names]) => ({ label, value: names.reduce((sum, n) => sum + (result.contributions[n] || 0), 0) }))
    .sort((x, y) => Math.abs(y.value) - Math.abs(x.value))
    .slice(0, 8)
    .sort((x, y) => y.value - x.value);

  return (
    <div className="assess">
      <form className="card" onSubmit={submit}>
        <h2>Loan application</h2>
        <p className="note">Pre-filled with typical values. Amounts are in the dataset's unstated currency. Do not enter anyone's real details.</p>
        <fieldset>
          <legend>Loan details</legend>
          {number("income", "Annual income", { required: true, min: 1 })}
          {number("amount", "Loan amount", { required: true, min: 1 })}
          {number("annuity", "Repayment annuity", { required: true, min: 1 })}
          {select("contract", "Loan type", form.categorical.contract_type.map((v) => [v, v]))}
          {select("home", "Owns property", yesNo)}
          {select("car", "Owns a car", yesNo)}
        </fieldset>
        <fieldset>
          <legend>Profile</legend>
          {select("education", "Education", form.categorical.education.map((v) => [v, v]))}
          {number("employed", "Years in current job", { disabled: f.notEmployed, max: 60 })}
          {number("external", "External score (0 to 1, higher is safer)", { max: 1 })}
          <label className="check">
            <input type="checkbox" checked={f.notEmployed} onChange={set("notEmployed")} />
            Not currently employed
          </label>
        </fieldset>
        <fieldset>
          <legend>Credit history (leave blank if none)</legend>
          {number("active", "Open credits elsewhere")}
          {number("debt", "Debt as % of credit", { max: 100 })}
          {number("utilisation", "Card utilisation %", { max: 100 })}
          {number("late", "Instalments paid late %", { max: 100 })}
          {number("refused", "Past applications refused %", { max: 100 })}
          {number("enquiries", "Credit enquiries last year")}
        </fieldset>
        <button type="submit" className="primary">Assess credit risk</button>
      </form>

      <div className="card">
        <div className="subtabs">
          <button type="button" aria-current={tab === "risk" ? "page" : undefined} onClick={() => setTab("risk")}>Risk assessment</button>
          <button type="button" aria-current={tab === "why" ? "page" : undefined} onClick={() => setTab("why")}>Why this score</button>
        </div>
        {stale && <p className="synthetic">The form changed. Press “Assess credit risk” to update.</p>}
        {tab === "risk" ? (
          <>
            <Gauge pd={result.pd} />
            <div className={`decision ${band(result.pd)}`} aria-live="polite">
              <h3><span aria-hidden="true">{b.icon}</span> {b.title}</h3>
              <p>{b.text}</p>
              <dl>
                <dt>Risk level</dt>
                <dd>{b.level}</dd>
                <dt>Policy</dt>
                <dd>Approve below {pct(REVIEW, 0)}, review to {pct(DECLINE, 0)}, decline from {pct(DECLINE, 0)}</dd>
              </dl>
            </div>
          </>
        ) : (
          <>
            <p className="legend-text"><span className="swatch" style={{ background: "var(--raise)" }} />raises risk <span className="swatch" style={{ background: "var(--series-1)" }} />lowers risk, compared with the average applicant</p>
            <BarChart
              label="What moved this score"
              labelWidth={230}
              rows={factors}
              format={(v) => `${v > 0 ? "+" : ""}${v.toFixed(2)}`}
              color={(r) => (r.value > 0 ? "var(--raise)" : "var(--series-1)")}
            />
            <p className="note">Exact contributions in log-odds for this simple model. They describe the model, not causes of default.</p>
          </>
        )}
        <p className="note">
          Simplified model for this form: ROC-AUC {form.performance.rocAuc.toFixed(3)} on test data, against {data.models.find((m) => m.model === data.summary.champion).roc_auc.toFixed(3)} for the full model.
          It leans on the external score, and declines {pct(form.performance.repaidDeclined["<30"])} of repaying applicants under 30 against {pct(form.performance.repaidDeclined["60+"])} aged 60 and over.
        </p>
      </div>
    </div>
  );
}
