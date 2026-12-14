import { useCallback, useEffect, useState } from "react";
import {
  getFailureHeatmap,
  getOtelExport,
  getOverview,
  getTraceDetail,
  getTraces,
  seedDemoTraces,
} from "./api";
import { FailureHeatmap } from "./components/FailureHeatmap";
import { StatsHeader } from "./components/StatsHeader";
import { TraceTimeline } from "./components/TraceTimeline";
import type {
  FailureHeatmapData,
  OverviewStats,
  TraceDetailResponse,
  TraceListItem,
} from "./types";

export function App() {
  const [stats, setStats] = useState<OverviewStats | null>(null);
  const [traces, setTraces] = useState<TraceListItem[]>([]);
  const [selectedTraceId, setSelectedTraceId] = useState<string | null>(null);
  const [traceDetail, setTraceDetail] = useState<TraceDetailResponse | null>(null);
  const [heatmap, setHeatmap] = useState<FailureHeatmapData | null>(null);
  const [busy, setBusy] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const loadDashboard = useCallback(async () => {
    setError(null);
    try {
      const [overviewRes, tracesRes, heatmapRes] = await Promise.all([
        getOverview(),
        getTraces(100),
        getFailureHeatmap(),
      ]);
      setStats(overviewRes);
      setTraces(tracesRes);
      setHeatmap(heatmapRes);
      if (tracesRes.length > 0) {
        setSelectedTraceId((prev) => prev ?? tracesRes[0].trace_id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load dashboard data");
    }
  }, []);

  useEffect(() => {
    void loadDashboard();
  }, [loadDashboard]);

  useEffect(() => {
    if (!selectedTraceId) {
      setTraceDetail(null);
      return;
    }
    void getTraceDetail(selectedTraceId)
      .then((detail) => setTraceDetail(detail))
      .catch((err) => {
        setError(err instanceof Error ? err.message : "Failed to load trace detail");
      });
  }, [selectedTraceId]);

  const handleSeedDemo = async () => {
    setBusy(true);
    setError(null);
    try {
      await seedDemoTraces(21);
      await loadDashboard();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to seed offline demo traces");
    } finally {
      setBusy(false);
    }
  };

  const handleExportOtel = async (traceId?: string) => {
    setError(null);
    try {
      const otlp = await getOtelExport(traceId);
      const blob = new Blob([JSON.stringify(otlp, null, 2)], {
        type: "application/json",
      });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = traceId ? `agentheal-otel-${traceId}.json` : "agentheal-otel-all.json";
      link.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to export OTLP payload");
    }
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-dot" />
          <div>
            <h1 className="brand-title">AgentHeal Observability</h1>
            <p className="brand-subtitle">
              Offline Trace Timeline, Self-Healing Diagnostics &amp; Failure Heatmap
            </p>
          </div>
        </div>
        <div className="topbar-actions">
          <button className="btn btn-primary" disabled={busy} onClick={() => void handleSeedDemo()}>
            {busy ? "Seeding..." : "Seed Offline Demo Traces"}
          </button>
          <button className="btn" onClick={() => void handleExportOtel(undefined)}>
            Export All OTLP JSON
          </button>
          <button className="btn" onClick={() => void loadDashboard()}>
            Refresh
          </button>
        </div>
      </header>

      {error && <div className="error-banner">{error}</div>}

      <StatsHeader stats={stats} />

      <div className="workspace-grid">
        <aside className="panel">
          <div className="panel-header">
            <h2 className="panel-title">Traces ({traces.length})</h2>
            <span className="panel-caption">SQLite</span>
          </div>
          {traces.length === 0 ? (
            <div className="empty-state">No traces stored yet.</div>
          ) : (
            <div className="trace-list">
              {traces.map((trace) => (
                <button
                  key={trace.trace_id}
                  className={`trace-item ${selectedTraceId === trace.trace_id ? "active" : ""}`}
                  onClick={() => setSelectedTraceId(trace.trace_id)}
                >
                  <div className="trace-item-top">
                    <span className="trace-agent">{trace.agent_name}</span>
                    <span className={`badge badge-${trace.status}`}>{trace.status}</span>
                  </div>
                  <div className="trace-meta mono">
                    <span>{trace.tool_calls} calls</span>
                    <span>{trace.failure_count} faults</span>
                    <span>{trace.total_duration_ms.toFixed(1)} ms</span>
                  </div>
                </button>
              ))}
            </div>
          )}
        </aside>

        <main className="main-column">
          <FailureHeatmap data={heatmap} />
          <TraceTimeline detail={traceDetail} onExportOtel={(id) => void handleExportOtel(id)} />
        </main>
      </div>
    </div>
  );
}
