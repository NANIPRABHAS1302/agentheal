import type { FailureHeatmapData, HeatmapCell } from "../types";

interface FailureHeatmapProps {
  data: FailureHeatmapData | null;
}

function cellBackground(count: number, maxCount: number): string {
  if (count === 0 || maxCount === 0) {
    return "rgba(20, 30, 53, 0.55)";
  }
  const intensity = Math.max(0.18, Math.min(0.92, count / maxCount));
  return `rgba(251, 113, 133, ${intensity.toFixed(2)})`;
}

export function FailureHeatmap({ data }: FailureHeatmapProps) {
  if (!data || data.tools.length === 0) {
    return (
      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">Failure Heatmap</h2>
          <span className="panel-caption">Tool x FailureType matrix</span>
        </div>
        <div className="empty-state">
          No failure detections recorded yet. Click Seed Offline Demo Traces to populate.
        </div>
      </section>
    );
  }

  const lookup = new Map<string, HeatmapCell>();
  for (const cell of data.cells) {
    lookup.set(`${cell.tool_name}::${cell.failure_type}`, cell);
  }

  return (
    <section className="panel">
      <div className="panel-header">
        <h2 className="panel-title">Failure Heatmap</h2>
        <span className="panel-caption">
          Peak density: {data.max_cell_count} detections per tool/failure pair
        </span>
      </div>
      <div className="heatmap-wrap">
        <table className="heatmap-table">
          <thead>
            <tr>
              <th className="tool-col">Tool</th>
              {data.failure_types.map((ft) => (
                <th key={ft}>{ft}</th>
              ))}
              <th>Total</th>
            </tr>
          </thead>
          <tbody>
            {data.tools.map((toolName) => (
              <tr key={toolName}>
                <td className="heatmap-tool-label">{toolName}</td>
                {data.failure_types.map((ft) => {
                  const cell = lookup.get(`${toolName}::${ft}`);
                  const count = cell?.count ?? 0;
                  const recovered = cell?.recovered ?? 0;
                  const failed = cell?.failed ?? 0;
                  return (
                    <td
                      key={ft}
                      className="heatmap-cell"
                      style={{
                        backgroundColor: cellBackground(count, data.max_cell_count),
                        color: count > 0 ? "#ffffff" : "#647594",
                      }}
                      title={`${toolName} | ${ft}: ${count} detected, ${recovered} recovered, ${failed} failed`}
                    >
                      {count}
                    </td>
                  );
                })}
                <td className="heatmap-cell" style={{ color: "#38bdf8" }}>
                  {data.totals_by_tool[toolName] ?? 0}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
