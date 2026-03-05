let sessionId = null;
let agentId = null;

const chatLog = document.getElementById("chatLog");
const chatInput = document.getElementById("chatInput");
const sendBtn = document.getElementById("sendBtn");
const newSessionBtn = document.getElementById("newSessionBtn");
const runBacktestBtn = document.getElementById("runBacktestBtn");
const jsonOutput = document.getElementById("jsonOutput");
const metricsGrid = document.getElementById("metricsGrid");
const equityPath = document.getElementById("equityPath");
const chartEmpty = document.getElementById("chartEmpty");
const sessionLabel = document.getElementById("sessionLabel");
const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw new Error(payload.detail || "Request failed");
  }
  return response.json();
}

function setStatus(online) {
  statusDot.classList.toggle("online", online);
  statusText.textContent = online ? "online" : "offline";
}

function appendMessage(role, text) {
  const bubble = document.createElement("div");
  bubble.className = `message ${role}`;
  bubble.textContent = text;
  chatLog.appendChild(bubble);
  chatLog.scrollTop = chatLog.scrollHeight;
}

function renderStrategy(strategy) {
  jsonOutput.textContent = JSON.stringify(strategy, null, 2);
}

function renderMetrics(payload) {
  metricsGrid.innerHTML = "";
  const perf = payload.performance || {};
  const items = [
    ["Total Return", perf.totalReturnPct],
    ["Annual Return", perf.annualizedReturnPct],
    ["Max Drawdown", perf.maxDrawdownPct],
    ["Sharpe", perf.sharpeRatio],
    ["Sortino", perf.sortinoRatio],
    ["Trades", payload.trades_count],
  ];

  items.forEach(([label, value]) => {
    const card = document.createElement("div");
    card.className = "metric";
    const labelEl = document.createElement("div");
    labelEl.className = "metric-label";
    labelEl.textContent = label;
    const valueEl = document.createElement("div");
    valueEl.className = "metric-value";
    valueEl.textContent =
      value === undefined || value === null
        ? "--"
        : typeof value === "number"
        ? value.toFixed(2)
        : value;
    card.appendChild(labelEl);
    card.appendChild(valueEl);
    metricsGrid.appendChild(card);
  });
}

function renderChart(equityCurve) {
  if (!equityCurve || equityCurve.length < 2) {
    equityPath.setAttribute("d", "");
    chartEmpty.style.display = "flex";
    return;
  }

  chartEmpty.style.display = "none";
  const values = equityCurve.map((point) => point.equity);
  const min = Math.min(...values);
  const max = Math.max(...values);
  const range = max - min || 1;

  const width = 600;
  const height = 200;
  const step = width / (values.length - 1);

  const points = values.map((value, index) => {
    const x = index * step;
    const y = height - ((value - min) / range) * height;
    return `${x.toFixed(2)},${y.toFixed(2)}`;
  });

  equityPath.setAttribute("d", `M ${points.join(" L ")}`);
}

async function startSession() {
  chatLog.innerHTML = "";
  metricsGrid.innerHTML = "";
  renderStrategy({});
  renderChart([]);
  runBacktestBtn.disabled = true;

  try {
    const data = await api("/api/sessions", { method: "POST" });
    sessionId = data.session_id;
    agentId = data.agent_id;
    sessionLabel.textContent = `Session: ${sessionId}`;
    appendMessage("agent", "Hello! Describe the strategy you want to build.");
    setStatus(true);
  } catch (error) {
    setStatus(false);
    appendMessage("agent", `Error: ${error.message}`);
  }
}

async function sendMessage() {
  const text = chatInput.value.trim();
  if (!text || !sessionId) return;

  appendMessage("user", text);
  chatInput.value = "";
  sendBtn.disabled = true;

  try {
    const data = await api(`/api/sessions/${sessionId}/message`, {
      method: "POST",
      body: JSON.stringify({ message: text }),
    });
    appendMessage("agent", data.reply || "...");
    renderStrategy(data.strategy || {});
    if (data.finalize && (!data.errors || data.errors.length === 0)) {
      runBacktestBtn.disabled = false;
    }
  } catch (error) {
    appendMessage("agent", `Error: ${error.message}`);
  } finally {
    sendBtn.disabled = false;
    chatInput.focus();
  }
}

async function runBacktest() {
  if (!sessionId) return;
  runBacktestBtn.disabled = true;
  appendMessage("agent", "Running backtest...");

  try {
    const data = await api(`/api/sessions/${sessionId}/backtest`, {
      method: "POST",
    });
    renderMetrics(data);
    renderChart(data.equity_curve || []);
    appendMessage("agent", "Backtest complete.");
  } catch (error) {
    appendMessage("agent", `Backtest error: ${error.message}`);
  } finally {
    runBacktestBtn.disabled = false;
  }
}

sendBtn.addEventListener("click", sendMessage);
newSessionBtn.addEventListener("click", startSession);
runBacktestBtn.addEventListener("click", runBacktest);
chatInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    sendMessage();
  }
});

startSession();
