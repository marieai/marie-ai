import { readFileSync } from "node:fs";
import { getTextContent, LLMock, MCPMock } from "@copilotkit/aimock";

const catalogPath = new URL("../fixtures/mcp/tools.json", import.meta.url);
const catalog = JSON.parse(readFileSync(catalogPath, "utf8"));
const { mockResponse, ...tool } = catalog.tools.find(({ name }) => name === "classify_document");
const mcp = new MCPMock();
mcp.addTool(tool);
mcp.onToolCall(tool.name, ({ document_id }) => {
  if (document_id !== mockResponse.document_id) throw new Error("Unknown fixture document");
  return JSON.stringify(mockResponse);
});

const server = new LLMock({
  host: process.env.AIMOCK_HOST ?? "127.0.0.1",
  port: Number(process.env.AIMOCK_PORT ?? 4010),
  strict: true,
});
server.mount("/mcp", mcp);
const callId = "call_classification";
function toolResultText(request, callId) {
  const { content } = callId
    ? request.messages.find((message) => message.role === "tool" && message.tool_call_id === callId)
    : request.messages.at(-1);
  return typeof content === "string" ? content : content.map((part) => part.text).join("");
}

// Return the tool result that actually came back, including a reviewer's denial.
server.onToolResult(callId, (request) => ({ content: toolResultText(request) }));
server.addFixture({
  match: {
    userMessage: "Classify document doc_12345.",
    toolName: tool.name,
    hasToolResult: false,
  },
  response: {
    toolCalls: [{
      id: callId,
      name: tool.name,
      arguments: JSON.stringify({ document_id: mockResponse.document_id }),
    }],
  },
});
// The lead delegates to the specialist. Its final summary uses the returned record.
const delegationId = "call_document_classifier";
server.onToolResult(delegationId, (request) => {
  const record = JSON.parse(toolResultText(request));
  return {
    content: `${record.document_id} is an ${record.primary_category} (${Math.round(record.confidence * 100)}% confidence).`,
  };
});
server.addFixture({
  match: {
    userMessage: "Review document doc_12345.",
    toolName: "document_classifier",
    hasToolResult: false,
  },
  response: {
    toolCalls: [{
      id: delegationId,
      name: "document_classifier",
      arguments: JSON.stringify({ input: "Classify document doc_12345." }),
    }],
  },
});
// Script the planning example's model turns. Each specialist still runs as a real agent.
function callTool(id, name, input) {
  return { toolCalls: [{ id, name, arguments: JSON.stringify(input) }] };
}
function writePlan(id, classification, routing) {
  return callTool(id, "todo_write", { todos: [
    { content: "Classify the document", activeForm: "Classifying the document", status: classification },
    { content: "Recommend a review queue", activeForm: "Choosing a review queue", status: routing },
  ] });
}
server.addFixture({
  match: { userMessage: "Plan the review of doc_12345 and recommend a queue.", toolName: "todo_write", hasToolResult: false },
  response: writePlan("plan_start", "in_progress", "pending"),
});
server.onToolResult("plan_start", callTool("plan_classify", "document_classifier", { input: "Classify document doc_12345." }));
server.onToolResult("plan_classify", writePlan("plan_progress", "completed", "in_progress"));
server.onToolResult("plan_progress", (request) =>
  callTool("plan_route", "queue_reviewer", { input: toolResultText(request, "plan_classify") }));
server.addFixture({
  match: { systemMessage: "Apply this example's routing policy", hasToolResult: false },
  response: (request) => {
    const { content } = request.messages.findLast((message) => message.role === "user");
    const record = JSON.parse(typeof content === "string" ? content : content.map((part) => part.text).join(""));
    const queue = record.primary_category === "invoice" && record.confidence >= 0.95 ? "accounts payable" : "manual review";
    return { content: `Send ${record.document_id} to ${queue}.` };
  },
});
server.onToolResult("plan_route", writePlan("plan_complete", "completed", "completed"));
server.onToolResult("plan_complete", (request) => {
  const record = JSON.parse(toolResultText(request, "plan_classify"));
  return { content: `Classified as ${record.primary_category} (${Math.round(record.confidence * 100)}% confidence). ${toolResultText(request, "plan_route")}` };
});
const invoiceCheckId = "call_check_invoice_total";
server.addFixture({
  match: {
    userMessage: "Check invoice INV-1042. The line totals are 1250 and 750 cents and the stated total is 2000 cents.",
    toolName: "check_invoice_total",
    hasToolResult: false,
  },
  response: callTool(invoiceCheckId, "check_invoice_total", {
    invoice_id: "INV-1042",
    line_totals_cents: [1250, 750],
    stated_total_cents: 2000,
  }),
});
server.onToolResult(invoiceCheckId, (request) => ({ content: toolResultText(request) }));
const reviewNoteId = "call_record_review_note";
server.addFixture({
  match: {
    userMessage: "Record the note 'Total verified' for invoice INV-1042.",
    toolName: "record_review_note",
    hasToolResult: false,
  },
  response: callTool(reviewNoteId, "record_review_note", {
    invoice_id: "INV-1042",
    note: "Total verified",
  }),
});
server.onToolResult(reviewNoteId, (request) => ({ content: toolResultText(request) }));
const preference = "I prefer my invoice summaries in euros.";
const memory = "Prefers invoice summaries in euros.";
server.addFixture({
  match: { endpoint: "embedding", model: "memory-embedding" },
  response: { embedding: [1, 0, 0] },
});
server.addFixture({
  match: { model: "memory-demo", responseFormat: "json_object" },
  response: (request) => ({
    content: JSON.stringify({ memory: toolResultText(request).includes(preference) ? [{ text: memory }] : [] }),
  }),
});
server.addFixture({
  match: { model: "memory-demo", userMessage: preference },
  response: { content: "Preference noted." },
});
server.addFixture({
  match: { model: "memory-demo", userMessage: "Which currency do I prefer for invoice summaries?" },
  response: (request) => ({
    content: JSON.stringify(request.messages).includes(memory) ? "Euros." : "Unknown.",
  }),
});
const deliveryNotice = "Delivery DN-104: three cartons expected on March 14. Two cartons received on March 15.";
for (const [prompt, reply] of [
  ["Summarize this delivery notice", "DN-104 received two of three cartons on March 15, one day after the March 14 due date."],
  ["Report the quantity discrepancy", "DN-104 is missing one carton."],
  ["Report the timing discrepancy", "DN-104 arrived one day late."],
]) {
  server.addFixture({
    match: { model: "delivery-review", userMessage: new RegExp(`^${prompt}.*${deliveryNotice.replaceAll(".", "\\.")}`) },
    response: { content: reply },
  });
}
server.addFixture({
  match: { model: "delivery-review", userMessage: "Draft one question for the carrier asking when the missing carton for delivery DN-104 will arrive." },
  response: { content: "When will the missing carton for DN-104 arrive?" },
});
server.addFixture({
  match: { model: "delivery-review", userMessage: "What was the receiving code? Return only the code." },
  response: (request) => {
    const notice = request.messages.findLast((message) =>
      message.role === "user" && getTextContent(message.content)?.includes(deliveryNotice));
    const code = notice && /Receiving code: ([\da-f-]{36})\./.exec(getTextContent(notice.content))?.[1];
    return { content: code || "Unknown." };
  },
});
console.log(`AIMock model and MCP server listening at ${await server.start()}`);
