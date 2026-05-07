export const MetricGrid = ({ metrics }) => {
  return (
    <div className="metric-grid">
      {metrics.map((metric, index) => (
        <div key={index} className="metric-card">
          <span>{metric.label}</span>
          <strong>{metric.value}</strong>
        </div>
      ))}
    </div>
  )
}
