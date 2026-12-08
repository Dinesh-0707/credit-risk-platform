// Fails the build if the browser scoring code and the Python model disagree.
import { readFileSync } from "node:fs";
import { score } from "./src/score.js";

const { form } = JSON.parse(readFileSync(new URL("./src/results.json", import.meta.url)));
const got = score(form, form.check.inputs).pd;
if (Math.abs(got - form.check.pd) > 1e-9) {
  console.error(`Scoring mismatch: browser ${got}, Python ${form.check.pd}`);
  process.exit(1);
}
console.log(`Scoring matches Python: ${got.toFixed(6)}`);
