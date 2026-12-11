const policyGuide = {
  "Myopic Greedy (H=1)": ["Myopic greedy", "Serves the current batch. A one-step planner gains nothing from sending a taxi empty to a future pickup."],
  "ED Heuristic Rule": ["Equal-distribution heuristic", "Serves waiting passengers, then sends idle taxis toward zones below an equal share of the fleet."],
  "Vanilla": ["Historical MPC", "Plans ahead using the historical mean trip count for each zone pair and five-minute slot of the week."],
  "Previous ridge": ["Original ridge + MPC", "Corrects the weekly demand profile using recent deviations for each origin–destination pair."],
  "Revised ridge": ["Revised ridge + MPC", "Gives recent weeks more weight and uses demand across routes leaving the same zone."],
  "GNN": ["MSE-GNN + original MPC", "A graph neural network uses flows between zones to predict demand. Training minimizes squared forecast error."],
  "Average + revised MPC": ["Historical mean + revised MPC", "Pairs a weekly mean forecast with revised penalties on empty moves and late arrivals."],
  "GNN + revised MPC": ["GNN + revised MPC", "Uses graph forecasts with a planner that rewards prompt pickups and penalizes expensive empty moves."],
  "GNN + Pareto Value-MPC": ["GNN + Pareto Value-MPC", "Adds a learned value for each taxi’s end location while retaining a relatively high penalty for empty miles."],
  "DF-GNN + Original MPC": ["DF-GNN + original MPC", "Calibrates graph forecasts against dispatch cost, then passes them to the original planner."],
  "Seasonal MSE-GNN + Value-MPC": ["Seasonal MSE-GNN + Value-MPC", "Predicts departures from a weekly pattern and values the zone where a taxi finishes its planning horizon."],
  "DF-GNN + Value-MPC": ["DF-GNN + Value-MPC", "Calibrates a seasonal graph forecast on dispatch cost. The planner also values where each taxi will be available at the end of its horizon."],
  "Oracle MPC (H=6 Hindsight)": ["Oracle MPC · hindsight", "The original planner receives the actual upcoming requests within its selected planning horizon."],
  "Oracle + Value-MPC (H=6 Bound)": ["Oracle + Value-MPC · hindsight", "Combines advance knowledge of requests with the learned value of each taxi’s final zone."],
};
const studyEl = id => document.getElementById(id);
const format = (value, digits = 0) => value.toLocaleString("en-US", {
  minimumFractionDigits: digits, maximumFractionDigits: digits,
});

function drawTable(id, caption, columns, rows) {
  const table = studyEl(id);
  table.replaceChildren();
  table.createCaption().textContent = caption;
  function addRow(section, values, isHeading = false) {
    const row = section.insertRow();
    values.forEach((value, i) => {
      const cell = document.createElement(isHeading || i === 0 ? "th" : "td");
      if (isHeading || i === 0) cell.scope = isHeading ? "col" : "row";
      cell.textContent = value;
      row.append(cell);
    });
  }
  addRow(table.createTHead(), columns, true);
  const body = table.createTBody();
  rows.forEach(row => addRow(body, row));
}

const evaluations = new Map([
  ["Midtown · nominal fleet", RESULTS.main_results],
  ...Object.entries(RESULTS.unseen_regimes),
]);
const regimeNotes = [
  "24 taxis with nominal travel times.",
  "24 taxis. The simulator varies actual travel times and increases the average at rush hour. Planners still use nominal travel times.",
  "16 taxis serve the original Midtown demand stream.",
  "20 taxis in the Upper West Side and Lincoln Square.",
  "12 taxis in Chelsea, Gramercy, Penn Station, and Union Square.",
];
const fields = [
  ["Picked up", "Served", 0], ["Expired", "Expired (SLA viol.)", 0],
  ["Service %", "Service rate (%)", 2], ["Wait / pickup (min)", "Wait / served (min)", 3],
  ["Empty miles", "Empty miles", 1], ["Cost J", "Horizon cost J (req-eq)", 1],
  ["Hard violations", "Hard constraint viol.", 0],
];
for (const key of evaluations.keys()) studyEl("regime").add(new Option(key, key));
function showResults() {
  const select = studyEl("regime");
  const entries = Object.entries(evaluations.get(select.value));
  const requests = entries[0][1].Requests;
  studyEl("regime-info").textContent = regimeNotes[select.selectedIndex];
  drawTable("policy-table", `${entries.length} policies · ${format(requests)} requests`,
    ["Controller", ...fields.map(([label]) => label)],
    entries.map(([key, scores]) => [
      policyGuide[key][0], ...fields.map(([, field, places]) => format(scores[field], places)),
    ]));
}
studyEl("regime").addEventListener("change", showResults);
showResults();

drawTable("forecast-table", "September forecast error", ["Forecaster", "5 min", "10 min", "15 min", "20 min", "25 min"],
  Object.entries(RESULTS.forecast_mae).map(([name, values]) => [name, ...values.map(n => format(n, 3))]));
drawTable("limits-table", "September 1–2 · 576 five-minute batches",
  ["Case", "Requests", "Picked up", "Expired", "Empty miles", "Hard violations"],
  Object.entries(RESULTS.limiting_cases).map(([name, row]) => [
    name, format(row.Requests), format(row.Served), format(row["Expired (SLA viol.)"]),
    format(row["Empty miles"], 1), format(row["Hard constraint viol."]),
  ]));
const matrixNames = {
  dfv_reb_matrix: "DF-GNN + Value-MPC", vanilla_reb_matrix: "Historical MPC",
  ed_reb_matrix: "Equal-distribution heuristic", oracle_reb_matrix: "Oracle + Value-MPC",
};
for (const [key, label] of Object.entries(matrixNames)) studyEl("matrix-policy").add(new Option(label, key));
function showMatrix() {
  const zones = ["Midtown Center", "Midtown East", "Midtown North", "Upper East Side South"];
  const matrix = RESULTS.trajectory_shifts[studyEl("matrix-policy").value];
  drawTable("matrix-table", "Empty trips by origin (rows) and destination (columns)",
    ["Origin ↓ / Destination →", ...zones],
    matrix.map((values, i) => [zones[i], ...values.map(n => format(n))]));
}
studyEl("matrix-policy").addEventListener("change", showMatrix);
showMatrix();

// Captions use the study's existing chart labels, notebook findings, and limitations text.
const figures = [
  ["Demand and spatial imbalance", "Net outflow (pickups − dropoffs)/hr. Positive = vehicle-draining source, negative = vehicle-accumulating sink."],
  ["Dispatch outcomes across time", "Solving each 5-minute batch myopically (Myopic Greedy H=1) eliminates empty rebalancing (0 miles) and loses 5,997 pickups (52,590 vs. 58,587 under Vanilla MPC)."],
  ["Rebalancing patterns and forecast error", "With the same Value-MPC planner, the decision-focused forecast had higher average error than the seasonal MSE-GNN, yet it served 152 more passengers in September."],
  ["Cost comparison across operating conditions", "Horizon cost J saved vs. Vanilla (positive = better, req-equiv). During the congestion test, the simulator drew trip durations from a lognormal distribution, but the controller planned using fixed durations."],
];
figures.forEach(([label, explanation], index) => {
  const figure = document.createElement("figure");
  const caption = document.createElement("figcaption");
  caption.textContent = explanation;
  const link = document.createElement("a");
  link.href = `figures/figure_${index + 1}.png`;
  const image = document.createElement("img");
  image.src = link.href;
  image.alt = label;
  image.loading = "lazy";
  link.append(image, document.createTextNode(label));
  figure.append(link, caption);
  studyEl("figures").append(figure);
});
