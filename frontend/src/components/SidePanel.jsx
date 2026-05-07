export const SidePanel = ({ status, schema, monitorFilter, domainFilter, sourceFilter, destinationFilter }) => {
  return (
    <aside className="panel card side-panel">
      <div className="panel-block">
        <h3>Model metadata</h3>
        <div className="status-grid side-grid">
          <div className="status-item small">
            <span>Features</span>
            <strong>{schema?.feature_count ?? '—'}</strong>
          </div>
          <div className="status-item small">
            <span>Attack classes</span>
            <strong>{schema?.attack_classes?.length ?? 0}</strong>
          </div>
          <div className="status-item small">
            <span>Backend</span>
            <strong>{status?.loaded ? 'Ready' : 'Offline'}</strong>
          </div>
        </div>
      </div>

      <div className="panel-block">
        <h3>Active monitor</h3>
        <div className="monitor-badge">
          <p>{monitorFilter ? 'Filtering network traffic by selected criteria.' : 'No domain/IP filter is active.'}</p>
          {monitorFilter && (
            <div className="filter-pill">
              {monitorFilter.domain && <span>Domain: {monitorFilter.domain}</span>}
              {monitorFilter.src_ip && <span>Source: {monitorFilter.src_ip}</span>}
              {monitorFilter.dst_ip && <span>Dest: {monitorFilter.dst_ip}</span>}
            </div>
          )}
        </div>
      </div>

      <div className="panel-block">
        <h3>Class labels</h3>
        <div className="classes-box compact">
          {schema?.attack_classes?.length ? (
            <ul>
              {schema.attack_classes.slice(0, 8).map((label) => (
                <li key={label}>{label}</li>
              ))}
              {schema.attack_classes.length > 8 && <li>+ more classes...</li>}
            </ul>
          ) : (
            <p>No label metadata loaded.</p>
          )}
        </div>
      </div>

      <div className="panel-block">
        <h3>How to use</h3>
        <ul className="mini-list">
          <li>1. Start backend API</li>
          <li>2. Load sample payloads</li>
          <li>3. Use batch upload for JSON/CSV</li>
          <li>4. Run realtime simulation</li>
        </ul>
      </div>
    </aside>
  )
}
