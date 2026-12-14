import { useState } from "react";
import type { TraceDetailResponse } from "../types";

interface TraceTimelineProps {
  detail: TraceDetailResponse | null;
  onExportOtel: (traceId: string) => void;
}

export function TraceTimeline({ detail, onExportOtel }: TraceTimelineProps) {
  const [expandedEventId, setExpandedEventId] = useState<string | null>(null);

  if (!detail) {
    return (
      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">Trace Timeline</h2>
        </div>
        <div className="empty-state">Select a trace on the left to inspect its event timeline.</div>
      </section>
    );
  }

  return (
    <section className="panel">
      <div className="panel-header">
        <div>
          <h2 className="panel-title">Trace Timeline — {detail.summary?.agent_name ?? "Agent"}</h2>
          <span className="panel-caption mono">
            {detail.trace_id} | {detail.events.length} events |{" "}
            {detail.summary?.total_duration_ms.toFixed(2) ?? "0.00"} ms
          </span>
        </div>
        <button className="btn" onClick={() => onExportOtel(detail.trace_id)}>
          Export OTLP JSON
        </button>
      </div>

      <div className="timeline-list">
        {detail.events.map((evt) => {
          const isExpanded = expandedEventId === evt.event_id;
          return (
            <div key={evt.event_id} className="timeline-row">
              <div className="timeline-row-header">
                <div className="timeline-row-left">
                  <span className={`badge badge-${evt.kind}`}>{evt.kind}</span>
                  {evt.tool_name && <span className="mono">{evt.tool_name}</span>}
                  {evt.failure_type && (
                    <span className="badge badge-failure_detected">{evt.failure_type}</span>
                  )}
                </div>
                <div className="timeline-row-left">
                  {evt.duration_ms !== null && (
                    <span className="panel-caption mono">{evt.duration_ms.toFixed(2)} ms</span>
                  )}
                  {evt.tokens_used > 0 && (
                    <span className="panel-caption mono">{evt.tokens_used} tok</span>
                  )}
                  <button
                    className="btn"
                    onClick={() =>
                      setExpandedEventId(isExpanded ? null : evt.event_id)
                    }
                  >
                    {isExpanded ? "Hide JSON" : "Inspect"}
                  </button>
                </div>
              </div>
              <div className="panel-caption mono">
                span={evt.span_id} {evt.parent_span_id ? `parent=${evt.parent_span_id}` : ""} |{" "}
                {evt.iso_timestamp}
              </div>
              {isExpanded && (
                <pre className="payload-pre">{JSON.stringify(evt.payload, null, 2)}</pre>
              )}
            </div>
          );
        })}
      </div>
    </section>
  );
}
