export interface OverviewStats {
  total_traces: number;
  total_events: number;
  total_tool_calls: number;
  total_failures: number;
  recoveries_attempted: number;
  recoveries_succeeded: number;
  recoveries_failed: number;
  recovery_rate: number;
  total_tokens: number;
  policy_invocations: Record<string, number>;
}

export interface TraceListItem {
  trace_id: string;
  agent_name: string;
  started_at: string;
  event_count: number;
  tool_calls: number;
  failure_count: number;
  recoveries_attempted: number;
  recoveries_succeeded: number;
  recoveries_failed: number;
  total_tokens: number;
  total_duration_ms: number;
  status: "ok" | "healed" | "escalated" | "failed";
}

export interface TraceEventItem {
  event_id: string;
  trace_id: string;
  span_id: string;
  parent_span_id: string | null;
  kind: string;
  timestamp: number;
  iso_timestamp: string;
  agent_name: string;
  tool_name: string | null;
  duration_ms: number | null;
  tokens_used: number;
  failure_type: string | null;
  payload: Record<string, unknown>;
  metadata: Record<string, unknown>;
}

export interface TraceSummary {
  trace_id: string;
  agent_name: string;
  total_events: number;
  tool_calls: number;
  failures_by_type: Record<string, number>;
  recoveries_attempted: number;
  recoveries_succeeded: number;
  recoveries_failed: number;
  total_duration_ms: number;
  total_tokens_used: number;
}

export interface TraceDetailResponse {
  trace_id: string;
  summary: TraceSummary | null;
  events: TraceEventItem[];
}

export interface HeatmapCell {
  tool_name: string;
  failure_type: string;
  count: number;
  recovered: number;
  failed: number;
}

export interface FailureHeatmapData {
  failure_types: string[];
  tools: string[];
  cells: HeatmapCell[];
  totals_by_failure: Record<string, number>;
  totals_by_tool: Record<string, number>;
  max_cell_count: number;
}
