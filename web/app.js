"use strict";

// Verdict demo. Talks only to this origin: POST /v1/decisions.

const CATEGORY = {
  entertainment: "Entertainment", food_dining: "Restaurant", gas_transport: "Fuel & transport",
  grocery_net: "Groceries (online)", grocery_pos: "Groceries (in store)", health_fitness: "Health & fitness",
  home: "Home & garden", kids_pets: "Kids & pets", misc_net: "Other (online)", misc_pos: "Other (in store)",
  personal_care: "Personal care", shopping_net: "Shopping (online)", shopping_pos: "Shopping (in store)",
  travel: "Travel",
};

const REASON = {
  BLOCKED_CARD: "The card is blocked",
  AMOUNT_OVER_AUTO_LIMIT: "Above the limit for automatic approval",
  MODEL_UNAVAILABLE: "Fraud model unavailable, so no automatic approval",
  AMOUNT_HIGH: "Large amount",
  AMOUNT_ABOVE_CUSTOMER_NORM: "Far above this card’s usual amount",
  HIGH_SPEND_24H: "High spending in the last 24 hours",
  HIGH_VELOCITY_1H: "Several payments in the last hour",
  HIGH_VELOCITY_24H: "Many payments in the last 24 hours",
  NIGHT_TIME: "Late-night payment",
  RISKY_CATEGORY: "Merchant type common in fraud",
  RAPID_REPEAT: "Very soon after the previous payment",
  FAR_FROM_HOME: "Far from the card holder’s home",
  CUSTOMER_AGE: "Card holder age pattern",
};

const VERDICT = {
  APPROVE: { icon: "✓", text: "Approve", cls: "approve" },
  REVIEW: { icon: "!", text: "Review by a human", cls: "review" },
  DECLINE: { icon: "✕", text: "Decline", cls: "decline" },
};

const MAX_AMOUNT_CENTS = 1_000_000_000_000;
const DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];

const $ = (id) => document.getElementById(id);

let scenarios = [];
let current = null;      // the scenario as loaded
let request = null;      // the request as edited
let seq = 0;             // ignore answers to superseded requests
let editTimer = null;

// --- money: integer cents only ------------------------------------------

function parseCents(text) {
  const m = /^\s*(\d{1,10})(?:\.(\d{1,2}))?\s*$/.exec(text);
  if (!m) return null;
  const cents = Number(m[1]) * 100 + Number((m[2] || "").padEnd(2, "0"));
  return cents > 0 && cents <= MAX_AMOUNT_CENTS ? cents : null;
}

function formatCents(c) {
  const whole = Math.floor(c / 100).toLocaleString("en-US");
  return `$${whole}.${String(c % 100).padStart(2, "0")}`;
}

// --- time: naive local times, handled as UTC to avoid the viewer's zone --

const toDate = (s) => new Date(s + "Z");
const fromDate = (d) => d.toISOString().slice(0, 19);

function describeTime(s) {
  const d = toDate(s);
  const hh = String(d.getUTCHours()).padStart(2, "0");
  const mm = String(d.getUTCMinutes()).padStart(2, "0");
  return `${DAYS[d.getUTCDay()]} ${hh}:${mm}`;
}

// --- place ---------------------------------------------------------------

function km(a, b) {
  const r = (x) => (x * Math.PI) / 180;
  const h = Math.sin(r(b.lat - a.lat) / 2) ** 2 +
    Math.cos(r(a.lat)) * Math.cos(r(b.lat)) * Math.sin(r(b.lon - a.lon) / 2) ** 2;
  return 6371 * 2 * Math.asin(Math.sqrt(h));
}

function placeFor(choice, home, original) {
  if (choice === "region") return { lat: home.lat + 1.8, lon: home.lon };
  if (choice === "far") return { lat: 34.05, lon: -118.24 };
  return km(home, original) < 50 ? original : { lat: home.lat + 0.02, lon: home.lon + 0.04 };
}

function whereChoice(req) {
  const d = km(req.card.home, req.merchant);
  return d < 50 ? "near" : d < 1000 ? "region" : "far";
}

// --- rendering -----------------------------------------------------------

function median(xs) {
  if (!xs.length) return 0;
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

function renderPayment() {
  $("payment-title").textContent = current.title;
  $("story").textContent = current.story;
  $("f-amount").textContent = formatCents(request.amount_cents);
  $("f-category").textContent = CATEGORY[request.category] || request.category;
  $("f-when").textContent = describeTime(request.occurred_at);
  const d = km(request.card.home, request.merchant);
  $("f-where").textContent = d < 50 ? "Near home" : `${Math.round(d).toLocaleString("en-US")} km from home`;
  const h = request.history;
  $("f-history").textContent = h.length
    ? `${h.length} earlier payments, typically ${formatCents(median(h.map((x) => x.amount_cents)))}` +
      (request.card.blocked ? " · card blocked" : "")
    : "None: first payment" + (request.card.blocked ? " · card blocked" : "");

  $("e-amount").value = (request.amount_cents / 100).toFixed(2);
  $("e-hour").value = String(toDate(request.occurred_at).getUTCHours());
  $("e-where").value = whereChoice(request);
  document.title = `${current.title} · Verdict`;
}

function renderResult(body, replayed) {
  const v = VERDICT[body.verdict];
  const badge = $("verdict");
  badge.className = `verdict ${v.cls}`;
  badge.replaceChildren();
  const icon = document.createElement("span");
  icon.className = "icon";
  icon.setAttribute("aria-hidden", "true");
  icon.textContent = v.icon;
  badge.append(icon, document.createTextNode(v.text));

  $("live-tag").textContent = replayed ? "Recorded response" : "Live response";
  $("score-line").textContent = body.score === null
    ? "No fraud score: the model did not answer."
    : `Fraud score ${body.score.toFixed(4)} · model ${body.model_version} · policy ${body.policy_version}`;

  const list = $("reasons");
  list.replaceChildren();
  const reasons = body.reasons.length ? body.reasons : [null];
  for (const r of reasons) {
    const li = document.createElement("li");
    li.textContent = r === null ? "Nothing unusual" : (REASON[r] || r);
    list.append(li);
  }
  $("timing").textContent = `Decided in ${(body.latency_us / 1000).toFixed(2)} ms on the server`;
  $("decision-id").textContent = `Decision ${body.decision_id}`;
  $("error").hidden = true;
  $("result").hidden = false;
}

function showError(text) {
  $("result").hidden = true;
  const e = $("error");
  e.textContent = text;
  e.hidden = false;
}

// --- talking to the service ----------------------------------------------

async function decide() {
  const mine = ++seq;
  const button = $("decide");
  button.disabled = true;
  try {
    const res = await fetch("/v1/decisions", {
      method: "POST",
      headers: { "content-type": "application/json", "idempotency-key": crypto.randomUUID() },
      body: JSON.stringify({ ...request, transaction_id: `${request.transaction_id}-${mine}` }),
    });
    const body = await res.json().catch(() => null);
    if (mine !== seq) return;
    if (res.ok && body) {
      renderResult(body, res.headers.get("idempotent-replayed") === "true");
    } else if (body && body.message) {
      showError(`The service refused this payment: ${body.message}`);
    } else {
      showError("The decision service is not reachable right now. Please try again in a moment.");
    }
  } catch {
    if (mine === seq) showError("The decision service is not reachable right now. Please try again in a moment.");
  } finally {
    if (mine === seq) button.disabled = false;
  }
}

function edited() {
  $("story").textContent = `You changed this payment. The scenario was: ${current.story}`;
  clearTimeout(editTimer);
  if (!$("result").hidden || !$("error").hidden) editTimer = setTimeout(decide, 300);
}

// --- scenarios -----------------------------------------------------------

function select(id, focusPayment) {
  current = scenarios.find((s) => s.id === id) || scenarios[0];
  request = structuredClone(current.request);
  for (const b of document.querySelectorAll("[data-scenario]")) {
    b.setAttribute("aria-pressed", String(b.dataset.scenario === current.id));
  }
  $("result").hidden = true;
  $("error").hidden = true;
  renderPayment();
  history.replaceState(null, "", `?s=${encodeURIComponent(current.id)}`);
  if (focusPayment) {
    $("payment").scrollIntoView({ block: "start" });
    $("decide").focus({ preventScroll: true });
  }
}

function buildScenarioList() {
  const ul = $("scenarios");
  for (const s of scenarios) {
    const li = document.createElement("li");
    const b = document.createElement("button");
    b.type = "button";
    b.className = "scenario";
    b.dataset.scenario = s.id;
    const t = document.createElement("strong");
    t.textContent = s.title;
    const d = document.createElement("span");
    d.textContent = `${formatCents(s.request.amount_cents)} · ${describeTime(s.request.occurred_at)}`;
    b.append(t, d);
    b.addEventListener("click", () => select(s.id, true));
    li.append(b);
    ul.append(li);
  }
  for (const b of document.querySelectorAll(".step[data-scenario]")) {
    b.addEventListener("click", () => select(b.dataset.scenario, true));
  }
}

// --- editing -------------------------------------------------------------

function wireEditing() {
  const hour = $("e-hour");
  for (let h = 0; h < 24; h++) {
    const o = document.createElement("option");
    o.value = String(h);
    o.textContent = `${String(h).padStart(2, "0")}:00`;
    hour.append(o);
  }

  $("e-amount").addEventListener("input", (e) => {
    const cents = parseCents(e.target.value);
    e.target.setCustomValidity(cents === null ? "Enter an amount like 42 or 42.50" : "");
    if (cents === null) return;
    request.amount_cents = cents;
    $("f-amount").textContent = formatCents(cents);
    edited();
  });

  hour.addEventListener("change", (e) => {
    // Move the whole card history with the payment so the pattern stays the same.
    const before = toDate(request.occurred_at);
    const after = new Date(before);
    after.setUTCHours(Number(e.target.value));
    const shift = after - before;
    request.occurred_at = fromDate(after);
    request.history = request.history.map((p) => ({
      ...p, occurred_at: fromDate(new Date(toDate(p.occurred_at).getTime() + shift)),
    }));
    renderPayment();
    edited();
  });

  $("e-where").addEventListener("change", (e) => {
    request.merchant = placeFor(e.target.value, request.card.home, current.request.merchant);
    renderPayment();
    edited();
  });
}

// --- trade-off -----------------------------------------------------------

function wireTradeoff(t) {
  const points = t.points;
  const slider = $("cutoff");
  slider.max = String(points.length - 1);
  // Start on the live decline threshold (present in the data at its exact value).
  let start = points.findIndex((p) => p.threshold === t.decline_at);
  if (start < 0) start = points.length - 1;
  slider.value = String(start);
  const show = () => {
    const p = points[Number(slider.value)];
    const cut = p.threshold < 0.01 ? p.threshold.toPrecision(2) : p.threshold.toFixed(2);
    $("cutoff-out").textContent = cut;
    slider.setAttribute("aria-valuetext", `cut-off ${cut}`);
    $("t-caught").textContent = `${(p.fraud_caught * 100).toFixed(1)}%`;
    $("t-stopped").textContent = `${p.good_stopped_per_10k.toFixed(1)} in 10,000`;
  };
  slider.addEventListener("input", show);
  show();
  $("t-source").textContent = t.source;
  $("t-policy").textContent =
    `Live policy ${t.policy_version}: review from ${t.review_at.toPrecision(2)}, decline from ${t.decline_at.toFixed(2)}.`;
}

// --- start ---------------------------------------------------------------

async function start() {
  try {
    const [s, t] = await Promise.all([
      fetch("/scenarios.json").then((r) => r.json()),
      fetch("/tradeoff.json").then((r) => r.json()),
    ]);
    scenarios = s.scenarios;
    buildScenarioList();
    wireEditing();
    wireTradeoff(t);
    const wanted = new URLSearchParams(location.search).get("s");
    select(wanted || "weekly-groceries", false);
    $("decide").addEventListener("click", decide);
  } catch {
    showError("The demo could not load its scenarios. Please reload the page.");
  }
}

start();
