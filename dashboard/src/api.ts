import type {
  FailureHeatmapData,
  OverviewStats,
  TraceDetailResponse,
  TraceListItem,
} from "./types";

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) {
    throw new Error(`HTTP ${response.status}: ${response.statusText}`);
  }
  return (await response.json()) as T;
}

export function getOverview(): Promise<OverviewStats> {
  return fetchJson<OverviewStats>("/api/overview");
}

export async function getTraces(limit = 50): Promise<TraceListItem[]> {
  const payload = await fetchJson<{ count: number; traces: TraceListItem[] }>(
    `/api/traces?limit=${limit}`
  );
  return payload.traces;
}

export function getTraceDetail(traceId: string): Promise<TraceDetailResponse> {
  return fetchJson<TraceDetailResponse>(`/api/traces/${encodeURIComponent(traceId)}`);
}

export function getFailureHeatmap(): Promise<FailureHeatmapData> {
  return fetchJson<FailureHeatmapData>("/api/heatmap");
}

export function getOtelExport(traceId?: string): Promise<Record<string, unknown>> {
  const suffix = traceId ? `?trace_id=${encodeURIComponent(traceId)}` : "";
  return fetchJson<Record<string, unknown>>(`/api/otel/export${suffix}`);
}

export function seedDemoTraces(limit = 21): Promise<Record<string, unknown>> {
  return fetchJson<Record<string, unknown>>("/api/demo/seed", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ limit, seed: 42 }),
  });
}
