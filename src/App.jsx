import { useState, useRef, useMemo, useCallback, memo } from "react";
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, ReferenceLine
} from "recharts";

const GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions";
const GROQ_KEY = "";
const RISK_THRESHOLD = 5000;

// ─── Helpers ────────────────────────────────────────────────────────────────
const MONTHS = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];

function getWeekLabel(i) {
  const d = new Date();
  d.setDate(d.getDate() + i * 7);
  return `W${i + 1} ${MONTHS[d.getMonth()]}`;
}

function formatINR(val) {
  if (val === null || val === undefined || isNaN(val)) return "₹0";
  if (Math.abs(val) >= 100000) return `₹${(val / 100000).toFixed(1)}L`;
  if (Math.abs(val) >= 1000) return `₹${(val / 1000).toFixed(1)}K`;
  return `₹${Math.round(val)}`;
}

// Frequency-aware forecast — each entry has: type, amount, frequency, weekOffset
function buildForecast(entries, openingBalance, multiplier = 1.0) {
  const weeks = Array.from({ length: 12 }, () => ({ income: 0, expense: 0 }));

  entries.forEach(e => {
    const amt = Number(e.amount || 0);
    if (!amt) return;
    const isIncome = e.type === "income";
    const adjusted = isIncome ? amt * multiplier : amt;

    switch (e.frequency) {
      case "weekly":
        weeks.forEach(w => isIncome ? (w.income += adjusted) : (w.expense += adjusted));
        break;
      case "one-time": {
        const idx = Math.min(Number(e.weekOffset || 0), 11);
        isIncome ? (weeks[idx].income += adjusted) : (weeks[idx].expense += adjusted);
        break;
      }
      default: // monthly — spread income evenly, expense hits on weekOffset
        if (isIncome) {
          weeks.forEach(w => w.income += adjusted / 4);
        } else {
          const hitWeek = Math.min(Number(e.weekOffset || 0), 11);
          weeks[hitWeek].expense += adjusted;
        }
    }
  });

  let balance = Number(openingBalance || 0);
  return weeks.map((w, i) => {
    // Small realistic noise (±6%)
    const noise = (Math.random() - 0.5) * (w.income || 1) * 0.12;
    balance += (w.income - w.expense) + noise;
    const rounded = Math.round(balance);
    return { week: getWeekLabel(i), balance: rounded, risk: rounded < RISK_THRESHOLD };
  });
}

// Variance + anomaly analysis for smarter AI prompt
function analyzeForecasts(base) {
  const drops = base
    .map((d, i) => i > 0 ? { week: d.week, drop: base[i - 1].balance - d.balance } : null)
    .filter(Boolean)
    .filter(d => d.drop > 10000)
    .map(d => `${d.week} (₹${Math.round(d.drop).toLocaleString("en-IN")} drop)`);

  const avgVariance = base.reduce((acc, d, i) => {
    if (i === 0) return acc;
    return acc + Math.abs(d.balance - base[i - 1].balance);
  }, 0) / (base.length - 1);

  return { drops, avgVariance: Math.round(avgVariance) };
}

// ─── Styles ─────────────────────────────────────────────────────────────────
const styles = `
  @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&display=swap');
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: #0a0a0f; color: #e8e6f0; font-family: 'DM Mono', monospace; }

  .app { min-height: 100vh; background: #0a0a0f; position: relative; overflow: hidden; }
  .app::before {
    content:''; position:fixed; top:-40%; left:-20%; width:70%; height:80%;
    background:radial-gradient(ellipse,rgba(99,60,255,.08) 0%,transparent 70%); pointer-events:none;
  }
  .app::after {
    content:''; position:fixed; bottom:-30%; right:-10%; width:60%; height:70%;
    background:radial-gradient(ellipse,rgba(0,210,180,.06) 0%,transparent 70%); pointer-events:none;
  }

  .header {
    padding:20px 36px; border-bottom:1px solid rgba(255,255,255,.06);
    display:flex; align-items:center; justify-content:space-between;
  }
  .logo { font-family:'Syne',sans-serif; font-weight:800; font-size:21px; letter-spacing:-.5px; color:#fff; }
  .logo span { color:#00d4b4; }
  .header-right { display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
  .badge {
    font-size:9px; letter-spacing:1.5px; text-transform:uppercase;
    color:rgba(255,255,255,.3); background:rgba(255,255,255,.05);
    border:1px solid rgba(255,255,255,.08); padding:4px 9px; border-radius:20px;
  }
  .btn-sm {
    font-size:11px; font-family:'DM Mono',monospace; cursor:pointer;
    padding:5px 11px; border-radius:20px; transition:all .2s;
  }
  .btn-teal { color:#00d4b4; background:rgba(0,212,180,.08); border:1px solid rgba(0,212,180,.25); }
  .btn-teal:hover { background:rgba(0,212,180,.18); }
  .btn-purple { color:#9b7eff; background:rgba(99,60,255,.1); border:1px solid rgba(99,60,255,.25); }
  .btn-purple:hover { background:rgba(99,60,255,.2); }

  .main { display:grid; grid-template-columns:400px 1fr; min-height:calc(100vh - 65px); }

  .sidebar {
    border-right:1px solid rgba(255,255,255,.06);
    padding:24px 22px; overflow-y:auto; max-height:calc(100vh - 65px);
  }
  .content { padding:24px 28px; overflow-y:auto; max-height:calc(100vh - 65px); }

  .section-label {
    font-size:9px; letter-spacing:2.5px; text-transform:uppercase;
    color:rgba(255,255,255,.28); margin-bottom:12px;
  }

  /* CSV import button */
  .csv-import-label {
    display:block; text-align:center; cursor:pointer;
    font-size:11px; color:#9b7eff;
    border:1px dashed rgba(99,60,255,.3); border-radius:8px;
    padding:8px 12px; margin-bottom:12px; transition:all .2s;
  }
  .csv-import-label:hover { background:rgba(99,60,255,.08); border-color:rgba(99,60,255,.5); }

  /* Entry rows */
  .entry-row { display:flex; gap:6px; margin-bottom:8px; align-items:center; }
  .entry-row input, .entry-row select {
    background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.08);
    border-radius:7px; color:#e8e6f0; font-family:'DM Mono',monospace;
    font-size:11px; padding:7px 9px; outline:none; transition:border-color .2s;
  }
  .entry-row input:focus, .entry-row select:focus { border-color:rgba(99,60,255,.5); }
  .entry-row input::placeholder { color:rgba(255,255,255,.2); }
  .entry-row select option { background:#1a1a2e; }
  .input-desc { flex:1.6; } .input-amount { flex:.9; } .input-type { flex:.9; }
  .input-freq { flex:1; font-size:10px; }

  /* Second row for frequency + UPI */
  .entry-sub-row { display:flex; gap:6px; margin-top:-4px; margin-bottom:10px; padding-left:2px; align-items:center; }
  .entry-sub-row select { background:rgba(255,255,255,.03); border:1px solid rgba(255,255,255,.06); border-radius:6px; color:rgba(255,255,255,.5); font-family:'DM Mono',monospace; font-size:10px; padding:5px 8px; outline:none; }
  .upi-link { font-size:10px; color:#00d4b4; background:rgba(0,212,180,.08); border:1px solid rgba(0,212,180,.2); border-radius:20px; padding:3px 9px; text-decoration:none; white-space:nowrap; transition:all .2s; }
  .upi-link:hover { background:rgba(0,212,180,.18); }
  .week-offset-input { width:52px; background:rgba(255,255,255,.03); border:1px solid rgba(255,255,255,.06); border-radius:6px; color:rgba(255,255,255,.5); font-family:'DM Mono',monospace; font-size:10px; padding:5px 8px; outline:none; }

  .btn-add {
    width:26px; height:26px; border-radius:6px;
    background:rgba(99,60,255,.15); border:1px solid rgba(99,60,255,.3);
    color:#9b7eff; font-size:17px; cursor:pointer;
    display:flex; align-items:center; justify-content:center; flex-shrink:0; transition:all .2s; line-height:1;
  }
  .btn-add:hover { background:rgba(99,60,255,.3); }
  .btn-remove {
    width:24px; height:24px; border-radius:5px;
    background:rgba(255,80,80,.08); border:1px solid rgba(255,80,80,.15);
    color:rgba(255,100,100,.6); font-size:13px; cursor:pointer;
    display:flex; align-items:center; justify-content:center; flex-shrink:0; transition:all .2s;
  }
  .btn-remove:hover { background:rgba(255,80,80,.2); color:#ff6464; }

  .divider { border:none; border-top:1px solid rgba(255,255,255,.06); margin:18px 0; }

  .ob-row { display:flex; align-items:center; gap:8px; margin-bottom:18px; }
  .ob-row label { font-size:11px; color:rgba(255,255,255,.4); }
  .ob-row input {
    flex:1; background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.08);
    border-radius:8px; color:#e8e6f0; font-family:'DM Mono',monospace; font-size:12px; padding:8px 11px; outline:none;
  }

  /* UPI ID field */
  .upi-id-row { display:flex; align-items:center; gap:8px; margin-bottom:18px; }
  .upi-id-row label { font-size:10px; color:rgba(0,212,180,.6); white-space:nowrap; }
  .upi-id-row input {
    flex:1; background:rgba(0,212,180,.04); border:1px solid rgba(0,212,180,.15);
    border-radius:8px; color:#e8e6f0; font-family:'DM Mono',monospace; font-size:11px; padding:7px 10px; outline:none;
  }
  .upi-id-row input::placeholder { color:rgba(0,212,180,.3); }

  /* Scenario sliders */
  .scenario-row { display:flex; align-items:center; gap:8px; margin-bottom:9px; }
  .scenario-label { font-size:10px; width:76px; flex-shrink:0; text-transform:capitalize; }
  .scenario-label.base { color:#9b7eff; } .scenario-label.optimistic { color:#00d4b4; } .scenario-label.pessimistic { color:#ff6464; }
  .scenario-row input[type=range] {
    flex:1; -webkit-appearance:none; height:3px; border-radius:2px;
    background:rgba(255,255,255,.1); outline:none; cursor:pointer; border:none; padding:0;
  }
  .scenario-row input[type=range].base::-webkit-slider-thumb { -webkit-appearance:none; width:12px; height:12px; border-radius:50%; background:#9b7eff; cursor:pointer; }
  .scenario-row input[type=range].optimistic::-webkit-slider-thumb { -webkit-appearance:none; width:12px; height:12px; border-radius:50%; background:#00d4b4; cursor:pointer; }
  .scenario-row input[type=range].pessimistic::-webkit-slider-thumb { -webkit-appearance:none; width:12px; height:12px; border-radius:50%; background:#ff6464; cursor:pointer; }
  .scenario-pct { font-size:10px; width:30px; text-align:right; flex-shrink:0; }
  .scenario-pct.base { color:#9b7eff; } .scenario-pct.optimistic { color:#00d4b4; } .scenario-pct.pessimistic { color:#ff6464; }

  .btn-forecast {
    width:100%; padding:12px;
    background:linear-gradient(135deg,#633cff,#00d4b4);
    border:none; border-radius:10px; color:#fff;
    font-family:'Syne',sans-serif; font-weight:700; font-size:13px;
    letter-spacing:.5px; cursor:pointer; margin-top:4px;
    transition:opacity .2s,transform .1s; position:relative; overflow:hidden;
  }
  .btn-forecast:hover { opacity:.9; } .btn-forecast:active { transform:scale(.99); }
  .btn-forecast:disabled { opacity:.5; cursor:not-allowed; }
  .btn-forecast .shimmer {
    position:absolute; top:0; left:-100%; width:60%; height:100%;
    background:linear-gradient(90deg,transparent,rgba(255,255,255,.15),transparent);
    animation:shimmer 2s infinite;
  }
  @keyframes shimmer { 0%{left:-100%} 100%{left:200%} }

  /* Stats */
  .stat-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin-bottom:20px; }
  .stat-card {
    background:rgba(255,255,255,.03); border:1px solid rgba(255,255,255,.07);
    border-radius:11px; padding:13px; position:relative; overflow:hidden;
  }
  .stat-card::before { content:''; position:absolute; top:0; left:0; right:0; height:2px; }
  .stat-card.income::before { background:#00d4b4; }
  .stat-card.expense::before { background:#ff6464; }
  .stat-card.balance::before { background:#633cff; }
  .stat-card.danger::before { background:#ff6464; }
  .stat-card.safe-card::before { background:#00d4b4; }
  .stat-label { font-size:9px; letter-spacing:2px; text-transform:uppercase; color:rgba(255,255,255,.28); margin-bottom:7px; }
  .stat-value { font-family:'Syne',sans-serif; font-size:17px; font-weight:700; }
  .stat-value.income { color:#00d4b4; } .stat-value.expense { color:#ff6464; }
  .stat-value.balance { color:#9b7eff; } .stat-value.danger { color:#ff6464; } .stat-value.safe { color:#00d4b4; }

  /* Chart */
  .chart-container {
    background:rgba(255,255,255,.02); border:1px solid rgba(255,255,255,.06);
    border-radius:14px; padding:20px; margin-bottom:18px;
  }
  .chart-header { display:flex; justify-content:space-between; align-items:center; margin-bottom:16px; }
  .chart-title { font-family:'Syne',sans-serif; font-size:12px; font-weight:700; color:rgba(255,255,255,.65); }
  .chart-legend { display:flex; gap:12px; }
  .legend-item { display:flex; align-items:center; gap:5px; font-size:9px; color:rgba(255,255,255,.3); }
  .legend-dot { width:8px; height:2px; border-radius:1px; }
  .risk-summary { display:flex; flex-wrap:wrap; gap:6px; margin-top:10px; }
  .risk-tag { font-size:9px; padding:3px 8px; border-radius:20px; }
  .risk-tag.safe { background:rgba(0,212,180,.08); color:#00d4b4; border:1px solid rgba(0,212,180,.2); }
  .risk-tag.risk { background:rgba(255,100,100,.08); color:#ff6464; border:1px solid rgba(255,100,100,.2); }

  /* AI box */
  .ai-box {
    background:rgba(99,60,255,.05); border:1px solid rgba(99,60,255,.18);
    border-radius:14px; padding:20px; position:relative; overflow:hidden;
  }
  .ai-box::before {
    content:''; position:absolute; top:0; left:0; right:0; height:2px;
    background:linear-gradient(90deg,#633cff,#00d4b4);
  }
  .ai-header { display:flex; align-items:center; gap:8px; margin-bottom:12px; }
  .ai-dot { width:7px; height:7px; border-radius:50%; background:#00d4b4; animation:pulse 2s infinite; }
  @keyframes pulse { 0%,100%{opacity:1;transform:scale(1)} 50%{opacity:.5;transform:scale(.8)} }
  .ai-title { font-family:'Syne',sans-serif; font-size:12px; font-weight:700; color:rgba(255,255,255,.75); }
  .ai-insight-item {
    padding:9px 13px; margin-bottom:7px; border-radius:7px;
    background:rgba(255,255,255,.025); border-left:2px solid rgba(99,60,255,.4);
    font-size:12px; line-height:1.65; color:rgba(255,255,255,.6);
  }
  .ai-insight-item:last-child { margin-bottom:0; }
  .ai-loading { display:flex; align-items:center; gap:7px; color:rgba(255,255,255,.35); font-size:11px; }
  .dots span { animation:blink 1.4s infinite; opacity:0; }
  .dots span:nth-child(2){animation-delay:.2s} .dots span:nth-child(3){animation-delay:.4s}
  @keyframes blink{0%,80%,100%{opacity:0}40%{opacity:1}}

  /* Tooltip */
  .custom-tooltip {
    background:rgba(10,10,20,.97); border:1px solid rgba(255,255,255,.1);
    border-radius:8px; padding:9px 13px; font-family:'DM Mono',monospace; font-size:10px;
  }
  .tooltip-label { color:rgba(255,255,255,.35); margin-bottom:5px; }
  .tooltip-row { display:flex; justify-content:space-between; gap:14px; margin-top:3px; }
  .t-base{color:#9b7eff} .t-opt{color:#00d4b4} .t-pes{color:#ff6464}

  /* Empty state */
  .empty-state { display:flex; flex-direction:column; align-items:center; justify-content:center; height:380px; gap:10px; text-align:center; }
  .empty-icon { font-size:44px; opacity:.25; }
  .empty-text { font-family:'Syne',sans-serif; font-size:15px; font-weight:600; color:rgba(255,255,255,.18); }
  .empty-sub { font-size:11px; color:rgba(255,255,255,.12); }

  @media(max-width:860px){
    .main{grid-template-columns:1fr}
    .sidebar{max-height:none;border-right:none;border-bottom:1px solid rgba(255,255,255,.06)}
    .stat-grid{grid-template-columns:1fr 1fr}
    .header,.sidebar,.content{padding:16px 18px}
  }
`;

// ─── Memoised Tooltip ────────────────────────────────────────────────────────
const CustomTooltip = memo(({ active, payload, label }) => {
  if (!active || !payload?.length) return null;
  const meta = [["Base","t-base"],["Optimistic","t-opt"],["Pessimistic","t-pes"]];
  return (
    <div className="custom-tooltip">
      <div className="tooltip-label">{label}</div>
      {payload.map((p, i) => (
        <div key={i} className={`tooltip-row ${meta[i]?.[1] || ""}`}>
          <span>{meta[i]?.[0]}</span><span>{formatINR(p.value)}</span>
        </div>
      ))}
    </div>
  );
});

// ─── App ─────────────────────────────────────────────────────────────────────
const DEFAULT_ENTRIES = [
  { id: 1, desc: "Client payment", amount: "80000", type: "income",  frequency: "monthly",  weekOffset: "0" },
  { id: 2, desc: "Office rent",    amount: "25000", type: "expense", frequency: "monthly",  weekOffset: "0" },
  { id: 3, desc: "Salaries",       amount: "45000", type: "expense", frequency: "monthly",  weekOffset: "1" },
  { id: 4, desc: "Freelance",      amount: "30000", type: "income",  frequency: "monthly",  weekOffset: "0" },
];

export default function App() {
  const [entries, setEntries] = useState(DEFAULT_ENTRIES);
  const [openingBalance, setOpeningBalance] = useState("150000");
  const [upiId, setUpiId] = useState("");
  const [scenarios, setScenarios] = useState({ base: 1.0, optimistic: 1.2, pessimistic: 0.8 });
  const [forecast, setForecast] = useState(null);
  const [aiInsight, setAiInsight] = useState("");
  const [loading, setLoading] = useState(false);
  const nextId = useRef(5);

  // ── Memoised totals ─────────────────────────────────────────────────────
  const totalIncome = useMemo(() =>
    entries.filter(e => e.type === "income").reduce((s, e) => s + Number(e.amount || 0), 0),
    [entries]
  );
  const totalExpense = useMemo(() =>
    entries.filter(e => e.type === "expense").reduce((s, e) => s + Number(e.amount || 0), 0),
    [entries]
  );
  const netCash = useMemo(() =>
    Number(openingBalance || 0) + totalIncome - totalExpense,
    [openingBalance, totalIncome, totalExpense]
  );

  // ── Stable handlers ──────────────────────────────────────────────────────
  const addEntry = useCallback(() =>
    setEntries(p => [...p, { id: nextId.current++, desc: "", amount: "", type: "income", frequency: "monthly", weekOffset: "0" }]),
    []
  );
  const removeEntry = useCallback((id) =>
    setEntries(p => p.filter(e => e.id !== id)), []
  );
  const updateEntry = useCallback((id, field, val) =>
    setEntries(p => p.map(e => e.id === id ? { ...e, [field]: val } : e)), []
  );

  // ── CSV import ────────────────────────────────────────────────────────────
  const handleCSVImport = useCallback((ev) => {
    const file = ev.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = ({ target }) => {
      const rows = target.result.trim().split("\n").slice(1);
      const parsed = rows.map(row => {
        const [desc, amount, type, frequency, weekOffset] = row.split(",").map(s => s.trim().replace(/"/g, ""));
        return {
          id: nextId.current++,
          desc: desc || "",
          amount: amount || "0",
          type: (type || "expense").toLowerCase(),
          frequency: (frequency || "monthly").toLowerCase(),
          weekOffset: weekOffset || "0",
        };
      }).filter(e => e.desc && !isNaN(Number(e.amount)));
      if (parsed.length > 0) setEntries(parsed);
    };
    reader.readAsText(file);
    ev.target.value = "";
  }, []);

  // ── UPI deep-link ─────────────────────────────────────────────────────────
  const generateUPILink = useCallback((amount, description) => {
    if (!upiId) return null;
    const params = new URLSearchParams({ pa: upiId, pn: "CashFlow.AI", am: amount, cu: "INR", tn: description });
    return `upi://pay?${params.toString()}`;
  }, [upiId]);

  // ── Export JSON ───────────────────────────────────────────────────────────
  const handleExport = useCallback(() => {
    const data = { entries, openingBalance, scenarios, forecast, generatedAt: new Date().toISOString() };
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = "cashflow-forecast.json"; a.click();
    URL.revokeObjectURL(url);
  }, [entries, openingBalance, scenarios, forecast]);

  // ── Generate forecast + AI ────────────────────────────────────────────────
  const runForecast = useCallback(async () => {
    setLoading(true); setAiInsight("");

    const base = buildForecast(entries, openingBalance, scenarios.base);
    const optimistic = buildForecast(entries, openingBalance, scenarios.optimistic);
    const pessimistic = buildForecast(entries, openingBalance, scenarios.pessimistic);

    const merged = base.map((b, i) => ({
      week: b.week,
      base: b.balance,
      optimistic: optimistic[i].balance,
      pessimistic: pessimistic[i].balance,
      risk: b.risk,
    }));
    setForecast(merged);

    const minBase = Math.min(...base.map(d => d.balance));
    const minWeek = base.find(d => d.balance === minBase)?.week || "";
    const riskWeeks = base.filter(d => d.risk).length;
    const { drops, avgVariance } = analyzeForecasts(base);
    const scenarioSpread = Math.max(...merged.map(d => d.optimistic)) - Math.min(...merged.map(d => d.pessimistic));

    const now = new Date();
    const gstDue = now.getDate() > 20 ? "next month's 20th" : `this month's 20th (in ${20 - now.getDate()} days)`;

    const prompt = `You are a CFO-level cash flow analyst specialising in Indian SMBs.

Business data:
- Opening balance: ₹${openingBalance}
- Income (${totalIncome.toLocaleString("en-IN")}): ${entries.filter(e=>e.type==="income").map(e=>`${e.desc} ₹${e.amount} (${e.frequency})`).join("; ")}
- Expenses (${totalExpense.toLocaleString("en-IN")}): ${entries.filter(e=>e.type==="expense").map(e=>`${e.desc} ₹${e.amount} (${e.frequency}, week ${e.weekOffset})`).join("; ")}
- Net monthly: ₹${totalIncome - totalExpense}
- 12-week base lowest: ₹${minBase} at ${minWeek}
- Weeks under ₹5K: ${riskWeeks}
- Sharp drops (>₹10K week-over-week): ${drops.length ? drops.join(", ") : "none"}
- Avg weekly balance swing: ₹${avgVariance.toLocaleString("en-IN")}
- Scenario spread (best vs worst): ₹${scenarioSpread.toLocaleString("en-IN")}
- GST filing due: ${gstDue}

Respond with EXACTLY 3 lines:
⚠️ [Anomaly or risk — cite specific week and ₹ amount]
💡 [Timing-based action — delay/accelerate a specific payment, mention GST or advance tax if relevant]
📈 [Opportunity — visible in the optimistic scenario or income timing gap]

Use ₹ amounts. Be specific. No preamble or headers.`;

    try {
      const res = await fetch(GROQ_API_URL, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Authorization": `Bearer ${GROQ_KEY}`
        },
        body: JSON.stringify({
          model: "llama3-8b-8192",
          messages: [{ role: "user", content: prompt }],
          max_tokens: 400,
          temperature: 0.7
        })
      });
      const result = await res.json();
      const text = result.choices?.[0]?.message?.content || "";
      setAiInsight(text);
    } catch {
      setAiInsight("⚠️ Could not connect to AI. Check your connection and try again.");
    }
    setLoading(false);
  }, [entries, openingBalance, scenarios, totalIncome, totalExpense]);

  // ── Derived display values ────────────────────────────────────────────────
  const lowestBalance = useMemo(() =>
    forecast ? Math.min(...forecast.map(d => d.base)) : null,
    [forecast]
  );
  const isDanger = lowestBalance !== null && lowestBalance < RISK_THRESHOLD;
  const aiLines = useMemo(() =>
    aiInsight.split("\n").filter(l => l.trim().length > 0),
    [aiInsight]
  );

  // ─────────────────────────────────────────────────────────────────────────
  return (
    <>
      <style>{styles}</style>
      <div className="app">

        {/* Header */}
        <header className="header">
          <div className="logo">cash<span>flow</span>.ai</div>
          <div className="header-right">
            <div className="badge">React · Recharts · AI-Powered</div>
            {forecast && (
              <button className="btn-sm btn-teal" onClick={handleExport}>↓ Export JSON</button>
            )}
          </div>
        </header>

        <div className="main">
          {/* ── Sidebar ── */}
          <aside className="sidebar">

            {/* Opening balance */}
            <div className="section-label">Opening Balance</div>
            <div className="ob-row">
              <label>₹</label>
              <input value={openingBalance} onChange={e => setOpeningBalance(e.target.value)}
                placeholder="150000" type="number" />
            </div>

            {/* UPI ID */}
            <div className="section-label">UPI ID (for payment links)</div>
            <div className="upi-id-row">
              <label>@</label>
              <input value={upiId} onChange={e => setUpiId(e.target.value)}
                placeholder="yourname@okaxis" />
            </div>

            <hr className="divider" />

            {/* CSV import */}
            <div className="section-label">Monthly Entries</div>
            <label className="csv-import-label">
              ↑ Import CSV
              <input type="file" accept=".csv" style={{ display: "none" }} onChange={handleCSVImport} />
            </label>
            <div style={{ fontSize: 9, color: "rgba(255,255,255,.18)", marginBottom: 10, lineHeight: 1.5 }}>
              CSV format: Description, Amount, Type, Frequency, WeekOffset
            </div>

            {/* Entry list */}
            {entries.map(entry => (
              <div key={entry.id}>
                <div className="entry-row">
                  <input className="input-desc" placeholder="Description" value={entry.desc}
                    onChange={e => updateEntry(entry.id, "desc", e.target.value)} />
                  <input className="input-amount" placeholder="Amount" type="number" value={entry.amount}
                    onChange={e => updateEntry(entry.id, "amount", e.target.value)} />
                  <select className="input-type" value={entry.type}
                    onChange={e => updateEntry(entry.id, "type", e.target.value)}>
                    <option value="income">Income</option>
                    <option value="expense">Expense</option>
                  </select>
                  <button className="btn-remove" onClick={() => removeEntry(entry.id)}>×</button>
                </div>
                <div className="entry-sub-row">
                  <select value={entry.frequency}
                    onChange={e => updateEntry(entry.id, "frequency", e.target.value)}>
                    <option value="monthly">Monthly</option>
                    <option value="weekly">Weekly</option>
                    <option value="one-time">One-time</option>
                  </select>
                  {entry.frequency !== "weekly" && (
                    <input className="week-offset-input" type="number" min="0" max="11"
                      title="Which week (0–11) this hits"
                      placeholder="wk"
                      value={entry.weekOffset}
                      onChange={e => updateEntry(entry.id, "weekOffset", e.target.value)} />
                  )}
                  {entry.type === "income" && upiId && (
                    <a className="upi-link"
                      href={generateUPILink(entry.amount, entry.desc) || "#"}
                      target="_blank" rel="noopener noreferrer">
                      UPI ↗
                    </a>
                  )}
                </div>
              </div>
            ))}

            <div style={{ display: "flex", justifyContent: "flex-end", marginTop: 2, marginBottom: 18 }}>
              <button className="btn-add" onClick={addEntry}>+</button>
            </div>

            <hr className="divider" />

            {/* Scenario sliders */}
            <div className="section-label">What-If Scenarios</div>
            {["base", "optimistic", "pessimistic"].map(type => (
              <div className="scenario-row" key={type}>
                <span className={`scenario-label ${type}`}>{type.charAt(0).toUpperCase() + type.slice(1)}</span>
                <input type="range" min="0.5" max="1.5" step="0.05" className={type}
                  value={scenarios[type]}
                  onChange={e => setScenarios(prev => ({ ...prev, [type]: +e.target.value }))} />
                <span className={`scenario-pct ${type}`}>{Math.round(scenarios[type] * 100)}%</span>
              </div>
            ))}

            <button className="btn-forecast" onClick={runForecast} disabled={loading} style={{ marginTop: 18 }}>
              <span className="shimmer" />
              {loading ? "Analysing..." : "Generate AI Forecast →"}
            </button>
          </aside>

          {/* ── Content ── */}
          <main className="content">
            {!forecast ? (
              <div className="empty-state">
                <div className="empty-icon">📊</div>
                <div className="empty-text">No forecast yet</div>
                <div className="empty-sub">Add entries, set scenarios, hit Generate</div>
              </div>
            ) : (
              <>
                {/* 4 hero stats */}
                <div className="stat-grid">
                  <div className="stat-card income">
                    <div className="stat-label">Monthly In</div>
                    <div className="stat-value income">{formatINR(totalIncome)}</div>
                  </div>
                  <div className="stat-card expense">
                    <div className="stat-label">Monthly Out</div>
                    <div className="stat-value expense">{formatINR(totalExpense)}</div>
                  </div>
                  <div className="stat-card balance">
                    <div className="stat-label">Net Balance</div>
                    <div className="stat-value balance">{formatINR(netCash)}</div>
                  </div>
                  <div className={`stat-card ${isDanger ? "danger" : "safe-card"}`}>
                    <div className="stat-label">Lowest Point</div>
                    <div className={`stat-value ${isDanger ? "danger" : "safe"}`}>{formatINR(lowestBalance)}</div>
                  </div>
                </div>

                {/* Chart */}
                <div className="chart-container">
                  <div className="chart-header">
                    <div className="chart-title">12-Week Projection — 3 Scenarios</div>
                    <div className="chart-legend">
                      <div className="legend-item"><div className="legend-dot" style={{background:"#9b7eff"}} />Base</div>
                      <div className="legend-item"><div className="legend-dot" style={{background:"#00d4b4"}} />Optimistic</div>
                      <div className="legend-item"><div className="legend-dot" style={{background:"#ff6464"}} />Pessimistic</div>
                    </div>
                  </div>
                  <ResponsiveContainer width="100%" height={225}>
                    <LineChart data={forecast} margin={{ top: 5, right: 12, left: 8, bottom: 5 }}>
                      <defs>
                        <linearGradient id="baseGrad" x1="0" y1="0" x2="1" y2="0">
                          <stop offset="0%" stopColor="#633cff" />
                          <stop offset="100%" stopColor="#9b7eff" />
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,.05)" />
                      <XAxis dataKey="week"
                        tick={{ fill: "rgba(255,255,255,.28)", fontSize: 9, fontFamily: "DM Mono" }}
                        axisLine={false} tickLine={false} />
                      <YAxis tickFormatter={formatINR}
                        tick={{ fill: "rgba(255,255,255,.28)", fontSize: 9, fontFamily: "DM Mono" }}
                        axisLine={false} tickLine={false} width={56} />
                      <Tooltip content={<CustomTooltip />} />
                      <ReferenceLine y={RISK_THRESHOLD} stroke="rgba(255,100,100,.4)" strokeDasharray="4 3"
                        label={{ value: "⚠ ₹5K", fill: "rgba(255,100,100,.45)", fontSize: 8, fontFamily: "DM Mono", position: "right" }} />
                      {Math.min(...forecast.map(d => d.pessimistic)) < 0 && (
                        <ReferenceLine y={0} stroke="rgba(255,100,100,.55)" strokeDasharray="4 3" />
                      )}
                      <Line type="monotone" dataKey="optimistic" stroke="#00d4b4" strokeWidth={1.5} strokeDasharray="5 3" dot={false} />
                      <Line type="monotone" dataKey="pessimistic" stroke="#ff6464" strokeWidth={1.5} strokeDasharray="5 3" dot={false} />
                      <Line type="monotone" dataKey="base" stroke="url(#baseGrad)" strokeWidth={2.5}
                        dot={({ cx, cy, payload, index }) =>
                          payload.risk
                            ? <circle key={`r${index}`} cx={cx} cy={cy} r={4} fill="#ff6464" stroke="none" />
                            : <circle key={`s${index}`} cx={cx} cy={cy} r={3} fill="#633cff" stroke="none" />
                        }
                        activeDot={{ fill: "#00d4b4", r: 5 }}
                      />
                    </LineChart>
                  </ResponsiveContainer>

                  {/* Risk tags */}
                  <div className="risk-summary">
                    {forecast.some(d => d.risk) ? (
                      <>
                        <span style={{ fontSize: 9, color: "rgba(255,255,255,.22)", alignSelf: "center" }}>Risk weeks:</span>
                        {forecast.filter(d => d.risk).map(d => (
                          <span key={d.week} className="risk-tag risk">{d.week}</span>
                        ))}
                      </>
                    ) : (
                      <span className="risk-tag safe">✓ All weeks above ₹5K threshold</span>
                    )}
                  </div>
                </div>

                {/* AI insights */}
                <div className="ai-box">
                  <div className="ai-header">
                    <div className="ai-dot" />
                    <div className="ai-title">AI Cash Flow Analysis</div>
                  </div>
                  {loading ? (
                    <div className="ai-loading">
                      Analysing your cash flow
                      <div className="dots"><span>.</span><span>.</span><span>.</span></div>
                    </div>
                  ) : aiLines.length > 0 ? (
                    aiLines.map((line, i) => (
                      <div key={i} className="ai-insight-item">{line}</div>
                    ))
                  ) : (
                    <div style={{ fontSize: 11, color: "rgba(255,255,255,.18)" }}>
                      Click Generate to see AI insights
                    </div>
                  )}
                </div>
              </>
            )}
          </main>
        </div>
      </div>
    </>
  );
}
