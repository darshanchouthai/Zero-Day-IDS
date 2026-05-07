export const AlertFeed = ({ alerts }) => {
  const recentAlerts = alerts.slice(0, 8)

  return (
    <div className="panel-block alerts-panel">
      <div className="panel-header">
        <div>
          <h3>Alert feed</h3>
          <p>Recent attack and anomaly alerts from your current session.</p>
        </div>
        <span className="badge">Alerting</span>
      </div>
      {recentAlerts.length ? (
        <ul className="alert-list">
          {recentAlerts.map((item, index) => (
            <li key={index} className={`alert-row ${item.alert_level.toLowerCase()}`}>
              <div>
                <strong>{item.attack_class}</strong>
                <p>{item.alert_reason}</p>
              </div>
              <div className="alert-meta">
                <span>{item.alert_level}</span>
                <small>{item.metadata.domain || item.metadata.host || item.metadata.src_ip || item.metadata.dst_ip || 'metadata not set'}</small>
              </div>
            </li>
          ))}
        </ul>
      ) : (
        <p>No alerts yet. Run predictions to start monitoring.</p>
      )}
    </div>
  )
}
