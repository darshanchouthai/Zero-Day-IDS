export const ChartPanel = ({ title, data, isEmpty = false, emptyMessage = 'No data available.' }) => {
  return (
    <div className="panel-block">
      <h3>{title}</h3>
      <div className="chart-panel">
        {isEmpty ? (
          <p>{emptyMessage}</p>
        ) : (
          data.map((row) => (
            <div key={row.attack_class} className="chart-row">
              <div className="chart-label">
                <span>{row.attack_class}</span>
                <strong>{row.count}</strong>
              </div>
              <div className="chart-bar-wrap">
                <div className="chart-bar" style={{ width: `${Math.max(6, row.percent)}%` }} />
              </div>
              <span className="chart-value">{row.percent}%</span>
            </div>
          ))
        )}
      </div>
    </div>
  )
}
