"use strict";

const launchToken = new URLSearchParams(location.hash.slice(1)).get("access");
if (launchToken) {
  window.sessionStorage.setItem("invoice-reviewer-access", launchToken);
  history.replaceState(null, "", location.pathname);
}
const localToken = window.sessionStorage.getItem("invoice-reviewer-access");

const byId = (id) => document.getElementById(id);
const form = byId("invoice-form");
const dialog = byId("invoice-dialog");
const decisionNames = { approve: "Approve", reject: "Reject" };
const statusNames = {
  pending: "Pending",
  in_review: "In review",
  submitted: "Awaiting finalization",
  completed: "Completed",
};
const submitted = new Map();
let reviews = [];
let selectedId = null;
let filter = "pending";
let refreshVersion = 0;
let decisionInFlight = null;
let hasLoaded = false;

async function request(path, body) {
  const options = { credentials: "same-origin", cache: "no-store" };
  if (!localToken) throw new Error("Open the private link printed by invoice-reviewer.");
  options.headers = { Authorization: "Bearer " + localToken };
  if (body) {
    options.method = "POST";
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  const response = await fetch(path, options);
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    const message = error?.detail ?? error?.error ?? error?.message;
    throw new Error(typeof message === "string" ? message : "Request failed (HTTP " + response.status + ").");
  }
  return response.json();
}

function needsDecision(review) {
  return !review.decision && ["pending", "in_review"].includes(review.status);
}

function labelFor(names, value) {
  return Object.hasOwn(names, value) ? names[value] : String(value ?? "Unknown");
}

function renderDetail(review) {
  byId("empty-detail").hidden = Boolean(review);
  byId("detail-body").hidden = !review;
  if (!review) return;

  byId("title").textContent = review.title || "Invoice proposal";
  byId("status").textContent = labelFor(statusNames, review.status);
  byId("status").className = "status";
  if (needsDecision(review)) byId("status").classList.add("pending");
  if (review.status === "completed") byId("status").classList.add("completed");
  byId("note").textContent = review.note;
  byId("document-id").textContent = review.document_id;
  byId("revision").textContent = review.document_revision;
  byId("review-id").textContent = review.id;
  byId("decision-line").hidden = !review.decision;
  byId("decision").textContent = labelFor(decisionNames, review.decision);
  byId("publication-line").hidden = !review.publication_id && (review.status !== "completed" || review.decision !== "approve");
  byId("publication").textContent = review.publication_id || "No receipt in the latest 100 result deliveries.";
  byId("decision-actions").hidden = !needsDecision(review);
  byId("approve").disabled = byId("reject").disabled = decisionInFlight !== null;
}

function render() {
  const pending = reviews.filter(needsDecision);
  const history = reviews.filter((review) => !needsDecision(review));
  const visible = filter === "pending" ? pending : history;
  const selected = visible.find((review) => review.id === selectedId) || visible[0];
  selectedId = selected?.id ?? null;
  byId("pending-count").textContent = pending.length;
  byId("history-count").textContent = history.length;
  byId("pending").setAttribute("aria-pressed", String(filter === "pending"));
  byId("history").setAttribute("aria-pressed", String(filter === "history"));

  const focusedId = document.activeElement.dataset.reviewId;
  const list = byId("reviews");
  const rows = document.createDocumentFragment();
  let focusedRow;
  for (const review of visible) {
    const li = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "review";
    button.dataset.reviewId = review.id;
    button.setAttribute("aria-pressed", String(review.id === selectedId));
    if (button.dataset.reviewId === focusedId) focusedRow = button;
    const title = document.createElement("strong");
    title.textContent = review.title || "Invoice proposal";
    const summary = document.createElement("span");
    const state = review.decision ? labelFor(decisionNames, review.decision) : labelFor(statusNames, review.status);
    summary.textContent = state + " · " + review.document_id + " · Rev " + review.document_revision;
    button.append(title, summary);
    li.append(button);
    rows.append(li);
  }
  list.replaceChildren(rows);
  focusedRow?.focus({ preventScroll: true });
  byId("list-message").textContent = filter === "pending" ? "No invoices are waiting for review." : "No previous reviews.";
  byId("list-message").hidden = visible.length > 0;
  renderDetail(selected);
}

async function refresh() {
  const version = ++refreshVersion;
  byId("refresh").disabled = true;
  try {
    const data = await request("/api/reviews");
    if (version !== refreshVersion) return;
    if (!Array.isArray(data.reviews)) throw new Error("Unexpected review list.");
    const updated = data.reviews.map((review) => {
      if (submitted.has(review.id) && !review.decision && (needsDecision(review) || review.status === "submitted")) {
        return { ...review, status: "submitted", decision: submitted.get(review.id) };
      }
      submitted.delete(review.id);
      return review;
    });
    byId("queue-error").textContent = "";
    if (!hasLoaded || JSON.stringify(reviews) !== JSON.stringify(updated)) {
      reviews = updated;
      render();
    }
    hasLoaded = true;
  } catch (error) {
    if (version === refreshVersion) {
      byId("queue-error").textContent = "Could not refresh the queue. " + error.message;
      if (byId("list-message").textContent === "Loading reviews…") byId("list-message").textContent = "Queue unavailable.";
    }
  } finally {
    if (version === refreshVersion) byId("refresh").disabled = false;
  }
}

for (const name of ["pending", "history"]) {
  byId(name).addEventListener("click", () => {
    filter = name;
    render();
  });
}
byId("reviews").addEventListener("click", (event) => {
  const button = event.target.closest("button[data-review-id]");
  if (!button) return;
  selectedId = button.dataset.reviewId;
  render();
  if (window.matchMedia("(max-width: 720px)").matches) byId("title").focus();
});

async function submitDecision(decision) {
  const review = reviews.find((item) => item.id === selectedId);
  if (!review || !needsDecision(review) || decisionInFlight !== null) return;
  decisionInFlight = review.id;
  renderDetail(review);
  byId("notice").textContent = "";
  try {
    await request("/api/reviews/" + encodeURIComponent(review.id) + "/decision", { decision });
    submitted.set(review.id, decision);
    reviews = reviews.map((item) => item.id === review.id ? { ...item, status: "submitted", decision } : item);
    if (selectedId === review.id) filter = "history";
    byId("notice").textContent = "Decision submitted for " + (review.title || review.document_id) + ".";
    render();
  } catch (error) {
    byId("action-error").textContent = "Could not submit the decision. " + error.message;
  } finally {
    decisionInFlight = null;
    renderDetail(reviews.find((item) => item.id === selectedId));
    await refresh();
  }
}
for (const decision of ["approve", "reject"]) {
  byId(decision).addEventListener("click", () => {
    byId("action-error").textContent = "";
    void submitDecision(decision);
  });
}

byId("new-invoice").addEventListener("click", () => {
  byId("invoice-error").textContent = "";
  dialog.showModal();
});
byId("close-dialog").addEventListener("click", () => dialog.close());
dialog.addEventListener("cancel", (event) => {
  if (byId("submit-invoice").disabled) event.preventDefault();
});
form.addEventListener("input", (event) => event.target.setCustomValidity(""));
form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const submit = byId("submit-invoice");
  if (submit.disabled) return;
  const fields = form.elements;
  const number = fields.invoice_number.value.trim();
  const total = fields.total.value.trim();
  const [whole, fraction = ""] = total.split(".");
  const amount = Number(whole + fraction.padEnd(2, "0"));
  if (!/^[A-Za-z0-9./_-]{1,64}$/.test(number)) {
    fields.invoice_number.setCustomValidity("Use letters, numbers, periods, slashes, underscores or hyphens.");
  }
  if (!fields.document_id.value.trim()) fields.document_id.setCustomValidity("Enter a document ID.");
  if (!/^\d+(?:\.\d{1,2})?$/.test(total) || !Number.isSafeInteger(amount) || amount > 1e14) {
    fields.total.setCustomValidity("Enter an amount from 0 to 1000000000000 with up to two decimal places.");
  }
  if (!form.reportValidity()) return;
  const invoice = {
    document_id: fields.document_id.value.trim(),
    document_revision: fields.document_revision.valueAsNumber,
    invoice_number: number,
    currency: fields.currency.value,
    total_minor_units: amount,
  };
  submit.disabled = byId("invoice-fields").disabled = byId("close-dialog").disabled = true;
  submit.textContent = "Submitting…";
  byId("invoice-error").textContent = "";
  try {
    const submission = await request("/api/invoices", invoice);
    form.reset();
    dialog.close();
    byId("notice").textContent = submission.status === "duplicate" ? "This invoice revision was already submitted." : "Invoice " + number + " submitted.";
    filter = "pending";
    render();
    await refresh();
  } catch (error) {
    byId("invoice-error").textContent = "Could not submit the invoice. " + error.message;
  } finally {
    submit.disabled = byId("invoice-fields").disabled = byId("close-dialog").disabled = false;
    submit.textContent = "Submit invoice";
  }
});
byId("refresh").addEventListener("click", refresh);
void refresh();
window.setInterval(() => {
  if (!document.hidden && !byId("refresh").disabled) void refresh();
}, 10000);
