export const RealtimeSimulator = ({
  batchText,
  setBatchText,
  loading,
  error,
  domainFilter,
  setDomainFilter,
  sourceFilter,
  setSourceFilter,
  destinationFilter,
  setDestinationFilter,
  realtimeSpeed,
  setRealtimeSpeed,
  realtimeRunning,
  onStartRealtime,
  onStopRealtime,
  realtimeEvents
}) => {
  return (
    <>
      <div className="panel-header">
        <div>
          <h2>Realtime analysis simulator</h2>
          <p>Simulate streaming traffic with a file or payload list, then watch detections and alerts instantly.</p>
        </div>
        <span className="badge">Stream monitor</span>
      </div>

      <div className="inline-filters">
        <label>
          Monitor domain
          <input value={domainFilter} onChange={(event) => setDomainFilter(event.target.value)} placeholder="example.com" />
        </label>
        <label>
          Source IP
          <input value={sourceFilter} onChange={(event) => setSourceFilter(event.target.value)} placeholder="192.168.1.1" />
        </label>
        <label>
          Destination IP
          <input value={destinationFilter} onChange={(event) => setDestinationFilter(event.target.value)} placeholder="10.0.0.5" />
        </label>
      </div>

      <label htmlFor="batchTextRealtime">Stream source input</label>
      <textarea
        id="batchTextRealtime"
        rows="12"
        value={batchText}
        onChange={(event) => setBatchText(event.target.value)}
        placeholder="Paste JSON array or CSV row stream here..."
      />
      <div className="stream-controls">
        <div>
          <label htmlFor="realtimeSpeed">Interval (ms)</label>
          <input
            id="realtimeSpeed"
            type="range"
            min="250"
            max="2000"
            step="50"
            value={realtimeSpeed}
            onChange={(event) => setRealtimeSpeed(Number(event.target.value))}
          />
          <span>{realtimeSpeed} ms</span>
        </div>
        <div className="actions">
          <button type="button" className="primary" onClick={onStartRealtime} disabled={realtimeRunning}>
            {realtimeRunning ? 'Running…' : 'Start simulation'}
          </button>
          <button type="button" className="secondary" onClick={onStopRealtime} disabled={!realtimeRunning}>
            Stop
          </button>
        </div>
      </div>

      {error && <div className="alert error">{error}</div>}
      <div className="panel-block">
        <h3>Realtime event stream</h3>
        {realtimeEvents.length ? (
          <div className="stream-table-wrap">
            <table className="stream-table">
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Attack</th>
                  <th>Anomaly</th>
                  <th>Confidence</th>
                  <th>Filter match</th>
                </tr>
              </thead>
              <tbody>
                {realtimeEvents.map((event) => (
                  <tr key={event.id}>
                    <td>{new Date(event.id.split('-')[0] * 1).toLocaleTimeString()}</td>
                    <td>{event.output.attack_class}</td>
                    <td>{event.output.is_anomaly ? 'Yes' : 'No'}</td>
                    <td>{(event.output.confidence * 100).toFixed(1)}%</td>
                    <td>{event.output.filter_match ? 'Yes' : 'No'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p>No realtime events yet. Start the simulation to populate the stream.</p>
        )}
      </div>
    </>
  )
}
