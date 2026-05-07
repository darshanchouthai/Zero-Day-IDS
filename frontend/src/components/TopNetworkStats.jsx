export const TopNetworkStats = ({ topDomains, topSourceIps, topDestinationIps }) => {
  return (
    <div className="panel-block top-grid-block">
      <div className="top-card">
        <h4>Top domains</h4>
        {topDomains.length ? (
          <ol>
            {topDomains.map((item) => (
              <li key={item.domain}>{item.domain} <span>{item.count}</span></li>
            ))}
          </ol>
        ) : (
          <p>No domain metadata yet.</p>
        )}
      </div>
      <div className="top-card">
        <h4>Top source IPs</h4>
        {topSourceIps.length ? (
          <ol>
            {topSourceIps.map((item) => (
              <li key={item.ip}>{item.ip} <span>{item.count}</span></li>
            ))}
          </ol>
        ) : (
          <p>No source IP metadata yet.</p>
        )}
      </div>
      <div className="top-card">
        <h4>Top destination IPs</h4>
        {topDestinationIps.length ? (
          <ol>
            {topDestinationIps.map((item) => (
              <li key={item.ip}>{item.ip} <span>{item.count}</span></li>
            ))}
          </ol>
        ) : (
          <p>No destination IP metadata yet.</p>
        )}
      </div>
    </div>
  )
}
