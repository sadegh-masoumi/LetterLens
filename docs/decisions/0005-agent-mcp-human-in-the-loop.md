# ADR 0005: Agent, MCP and human-in-the-loop

- **Status:** accepted
- **Date:** 2026-11-29

## Context

Phase 4 turns the RAG pipeline into an agent that can look things up, compute deadlines and propose actions (calendar reminder, draft reply) that a human must approve; the knowledge base must be reachable through MCP.

## Decisions

1. **MCP SDK v2: `MCPServer`.** The official `mcp` package is at 2.x, where `FastMCP` was renamed `MCPServer` (`mcp.server`). We use it directly (not the separate `fastmcp` package) for the server. The agent's client side is Pydantic AI's `MCPToolset` (built on the `fastmcp` client); both speak the same protocol.
2. **Identity from the transport, never from tool arguments.** `search_knowledge(query, top_k)` and `get_document_section(chunk_id)` have no user parameter, because an LLM can put anything into arguments. Over streamable HTTP the identity is the `X-User-Id` header set by the calling client; in-process and over stdio it is fixed when the server instance is created (`MCP_STDIO_USER` for stdio). No identity → public documents only. The owner filter itself stays in SQL.
3. **In-process MCP by default, HTTP optional.** The API builds a lightweight `MCPServer` per user and talks to it through `MCPToolset(server)` (real MCP protocol over an in-memory transport) while sharing the already-loaded embedding/reranker models. A separate process would load the same ~4.5 GB of models again. Setting `MCP_URL` switches to a standalone server (`make mcp`), which is also what MCP Inspector and Claude Desktop use.
4. **Tool loop inside one node, business process as a graph.** The `agent` node is a Pydantic AI agent that may call `search_knowledge`, `get_document_section` and `compute_deadline` in several rounds before returning an `AgentDecision`. The process around it (propose → approve → execute → compose) is explicit LangGraph structure. This keeps the LLM's freedom where it helps (choosing queries) and removes it where it is dangerous (side effects).
5. **Least privilege for side effects.** `create_reminder` and `draft_reply` are not tools of the LLM. It can only fill `proposed_action`; `human_approval` pauses with `interrupt()`, and `execute_action` runs only after `Command(resume={"approved": true})`. A test asserts the LLM's tool list contains no side-effect tool.
6. **Deterministic dates.** The default reminder date is computed by code (deadline − `REMINDER_DAYS_BEFORE` days, moved back to a working day); `compute_deadline` applies § 108 Abs. 3 AO / § 193 BGB with German public holidays (`holidays`, Bundesland from `HOLIDAY_STATE`). The LLM never does date arithmetic.
7. **Durable state.** `AsyncPostgresSaver` on a psycopg pool (`autocommit`, `prepare_threshold=0`, `dict_row`); state is plain JSON. The approval node does nothing before `interrupt()` because LangGraph re-runs it from the start on resume. Verified by a test that closes the pool ("restart"), builds a new graph and resumes, and live through the API with a real process restart.
8. **Citations by chunk id.** The agent cites `[#chunk_id]`; only chunk ids that its knowledge tools actually returned in this run are rendered (as `[source, § N]`), others are dropped and noted.
9. **No response cache for agent runs.** Tool results can change, so `LLMClient.run_agent` uses the guard (budget, retry, usage, tracing) but never the replay cache.
10. **Threads are owned.** `/chat`, `/threads/{id}`, approve and reject check that the thread's `user_id` equals the caller (404 otherwise); new messages are refused (409) while an approval is pending.
11. **Memory.** Within a thread the graph keeps the letter and the last turns. Across threads, "the letter from yesterday" is resolved deterministically from the user's letter store (relative day words in de/en/fa, sender name, else the most recent letter).
12. **Tracing.** Every node is a span (`guardrail`, `agent`, `tool` types), the human decision is its own observation, and the request that paused and the one that resumed share a Langfuse session (= thread id).

## Consequences

- `guard_input` / `guard_output` are placeholders until Phase 5 (PII masking, injection detection, groundedness check), and so is rate-limiting of side-effect tools.
- An agent turn costs one tool-using LLM run (~10–15k input tokens with the retrieved passages on Flash-Lite), more than `/ask`.
- The interrupt → resume trace link has not been checked in Langfuse Cloud yet (no keys configured); it is covered by the in-memory tracing tests only.
