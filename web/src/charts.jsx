import { useState } from "react";

const W = 720;

function ticks(min, max, count = 5) {
  const raw = (max - min) / count || 1;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].find((m) => m * power >= raw) * power;
  const out = [];
  for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-9; v += step) out.push(v);
  return out;
}

export function Legend({ series }) {
  return (
    <ul className="legend">
      {series.map((s) => (
        <li key={s.name}>
          <span className="swatch" style={{ background: s.color }} />
          {s.name}
        </li>
      ))}
    </ul>
  );
}

/* Line chart with one y axis, a crosshair and a tooltip listing every series. */
export function LineChart({ x, series, xFormat, yFormat, marker, diagonal, xLabel, label }) {
  const [hover, setHover] = useState(null);
  const H = 300;
  const pad = { l: 64, r: 16, t: 12, b: 40 };
  const xMin = diagonal ? 0 : x[0];
  const values = series.flatMap((s) => s.values);
  const yMin = Math.min(0, ...values);
  const yMax = (diagonal ? Math.max(...values, ...x) : Math.max(...values)) * 1.08;
  const xMax = diagonal ? yMax : x[x.length - 1];
  const sx = (v) => pad.l + ((v - xMin) / (xMax - xMin)) * (W - pad.l - pad.r);
  const sy = (v) => H - pad.b - ((v - yMin) / (yMax - yMin)) * (H - pad.t - pad.b);

  function move(event) {
    const box = event.currentTarget.getBoundingClientRect();
    const at = ((event.clientX - box.left) / box.width) * W;
    let best = 0;
    x.forEach((v, i) => {
      if (Math.abs(sx(v) - at) < Math.abs(sx(x[best]) - at)) best = i;
    });
    setHover(best);
  }

  return (
    <figure>
      {series.length > 1 && <Legend series={series} />}
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label} onPointerMove={move} onPointerLeave={() => setHover(null)}>
        {ticks(yMin, yMax).map((t) => (
          <g key={t}>
            <line className="grid" x1={pad.l} x2={W - pad.r} y1={sy(t)} y2={sy(t)} />
            <text className="tick" x={pad.l - 8} y={sy(t) + 4} textAnchor="end">{yFormat(t)}</text>
          </g>
        ))}
        {ticks(xMin, xMax, 8).map((t) => (
          <text key={t} className="tick" x={sx(t)} y={H - 20} textAnchor="middle">{xFormat(t)}</text>
        ))}
        <text className="tick" x={(W + pad.l) / 2} y={H - 2} textAnchor="middle">{xLabel}</text>
        {diagonal && <line className="reference" x1={sx(0)} y1={sy(0)} x2={sx(yMax)} y2={sy(yMax)} />}
        {marker !== undefined && <line className="reference" x1={sx(marker)} x2={sx(marker)} y1={pad.t} y2={H - pad.b} />}
        {series.map((s) => (
          <polyline key={s.name} fill="none" stroke={s.color} strokeWidth="2" strokeLinejoin="round"
            points={s.values.map((v, i) => `${sx(x[i])},${sy(v)}`).join(" ")} />
        ))}
        {hover !== null && (
          <g>
            <line className="crosshair" x1={sx(x[hover])} x2={sx(x[hover])} y1={pad.t} y2={H - pad.b} />
            {series.map((s) => (
              <circle key={s.name} cx={sx(x[hover])} cy={sy(s.values[hover])} r="4.5" fill={s.color} className="dot" />
            ))}
          </g>
        )}
      </svg>
      <figcaption className="readout" aria-live="polite">
        {hover === null ? "Hover the chart for values." : (
          <>
            <strong>{xLabel} {xFormat(x[hover])}</strong>
            {series.map((s) => (
              <span key={s.name}>
                <span className="swatch" style={{ background: s.color }} />
                {s.name}: {yFormat(s.values[hover])}
              </span>
            ))}
          </>
        )}
      </figcaption>
    </figure>
  );
}

/* Horizontal bars from a zero baseline. Negative values extend left. */
export function BarChart({ rows, format, color, label, labelWidth = 200 }) {
  const row = 26;
  const H = rows.length * row + 4;
  const min = Math.min(0, ...rows.map((r) => r.value));
  const max = Math.max(0, ...rows.map((r) => r.value));
  const left = labelWidth + (min < 0 ? 52 : 0);
  const sx = (v) => left + ((v - min) / (max - min || 1)) * (W - left - 60);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label}>
      {rows.map((r, i) => {
        const y = i * row + 4;
        const end = sx(r.value);
        const width = Math.max(Math.abs(end - sx(0)), 1);
        return (
          <g key={r.label} className="bar">
            <title>{`${r.label}: ${format(r.value)}${r.note ? ` (${r.note})` : ""}`}</title>
            <rect x="0" y={y - 3} width={W} height={row} fill="transparent" />
            <text className="tick" x={labelWidth - 10} y={y + 13} textAnchor="end">{r.label}</text>
            <rect x={Math.min(end, sx(0))} y={y + 1} width={width} height="16" rx="3" fill={color(r)} />
            <text className="value" x={r.value < 0 ? end - 6 : end + 6} y={y + 13} textAnchor={r.value < 0 ? "end" : "start"}>
              {format(r.value)}
            </text>
          </g>
        );
      })}
      <line className="axis" x1={sx(0)} x2={sx(0)} y1="0" y2={H} />
    </svg>
  );
}
