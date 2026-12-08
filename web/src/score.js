/* The same arithmetic as src/creditrisk/form_model.py. web/check.mjs proves they agree. */
export function score(form, inputs) {
  const values = [];
  const owners = [];
  for (const [name, s] of Object.entries(form.numeric)) {
    const raw = inputs[name];
    const missing = raw === null || raw === undefined || Number.isNaN(raw);
    const value = Math.min(Math.max(missing ? s.median : raw, s.low), s.high);
    values.push((value - s.mean) / s.sd, missing ? 1 : 0);
    owners.push(name, name);
  }
  for (const [name, levels] of Object.entries(form.categorical)) {
    for (const level of levels) {
      values.push(inputs[name] === level ? 1 : 0);
      owners.push(name);
    }
  }
  let z = form.intercept;
  const contributions = {};
  values.forEach((v, i) => {
    z += form.weights[i] * v;
    contributions[owners[i]] = (contributions[owners[i]] || 0) + form.weights[i] * (v - form.background[i]);
  });
  return { pd: 1 / (1 + Math.exp(-z)), contributions };
}
