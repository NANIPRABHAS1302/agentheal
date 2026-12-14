import type { OverviewStats } from "../types";

interface StatsHeaderProps {
  stats: OverviewStats | null;
}

export function StatsHeader({ stats }: StatsHeaderProps) {
  const recoveryPct = stats ? `${(stats.recovery_rate * 100).toFixed(1)}%` : "0.0%";
  const topPolicy =
    stats && Object.keys(stats.policy_invocations).length > 0
      ? Object.entries(stats.policy_invocations)[0]
      : null;

  return (
    <section className="kpi-grid" aria-label="Overview Metrics">
      <div className="kpi-card">
        <span className="kpi-label">Recorded Traces</span>
        <span className="kpi-value cyan">{stats?.total_traces ?? 0}</span>
        <span className="kpi-sub">{stats?.total_events ?? 0} structured events</span>
      </div>
      <div className="kpi-card">
        <span className="kpi-label">Tool Calls</span>
        <span className="kpi-value">{stats?.total_tool_calls ?? 0}</span>
        <span className="kpi-sub">{stats?.total_tokens ?? 0} total tokens logged</span>
      </div>
      <div className="kpi-card">
        <span className="kpi-label">Failures Detected</span>
        <span className="kpi-value rose">{stats?.total_failures ?? 0}</span>
        <span className="kpi-sub">
          {stats?.recoveries_failed ?? 0} unrecovered attempts
        </span>
      </div>
      <div className="kpi-card">
        <span className="kpi-label">Recovery Rate</span>
        <span className="kpi-value emerald">{recoveryPct}</span>
        <span className="kpi-sub">
          {stats?.recoveries_succeeded ?? 0} / {stats?.recoveries_attempted ?? 0} attempts succeeded
        </span>
      </div>
      <div className="kpi-card">
        <span className="kpi-label">Top Recovery Policy</span>
        <span className="kpi-value">{topPolicy ? topPolicy[0] : "None"}</span>
        <span className="kpi-sub">
          {topPolicy ? `${topPolicy[1]} invocations` : "No recoveries yet"}
        </span>
      </div>
    </section>
  );
}
