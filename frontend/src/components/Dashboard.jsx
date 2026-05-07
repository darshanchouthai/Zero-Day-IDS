import { useMemo } from 'react'
import { MetricGrid } from './MetricGrid'
import { ChartPanel } from './ChartPanel'
import { TopNetworkStats } from './TopNetworkStats'
import { AlertFeed } from './AlertFeed'

export const Dashboard = ({ sessionMetrics, batchAnalytics, alerts }) => {
  const sessionSummary = useMemo(() => {
    const total = sessionMetrics.predictions
    const anomalyPct = total ? Math.round((sessionMetrics.anomalies / total) * 100) : 0
    return { ...sessionMetrics, anomalyPct }
  }, [sessionMetrics])

  const distributionData = batchAnalytics?.attack_distribution || Object.entries(sessionMetrics.attackCounts).map(([attack_class, count]) => ({
    attack_class,
    count,
    percent: sessionMetrics.predictions ? Math.round((count / sessionMetrics.predictions) * 100) : 0
  }))

  const topDomains = batchAnalytics?.top_domains || []
  const topSourceIps = batchAnalytics?.top_source_ips || []
  const topDestinationIps = batchAnalytics?.top_destination_ips || []

  const metrics = [
    { label: 'Total predictions', value: sessionSummary.predictions },
    { label: 'Anomaly rate', value: `${sessionSummary.anomalyPct}%` },
    { label: 'Average latency', value: `${Math.round(sessionSummary.averageLatencyMs)} ms` },
    { label: 'Alerts triggered', value: alerts.length }
  ]

  return (
    <>
      <div className="panel-header">
        <div>
          <h2>Detection dashboard</h2>
          <p>Monitor alerts, targeted traffic, and attack trends in one place.</p>
        </div>
        <span className="badge">Live insight</span>
      </div>

      <MetricGrid metrics={metrics} />

      <ChartPanel 
        title="Attack distribution" 
        data={distributionData}
        isEmpty={distributionData.length === 0}
        emptyMessage="No metrics yet."
      />

      <TopNetworkStats 
        topDomains={topDomains}
        topSourceIps={topSourceIps}
        topDestinationIps={topDestinationIps}
      />

      <AlertFeed alerts={alerts} />
    </>
  )
}
