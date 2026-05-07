import { MetricGrid } from './MetricGrid'

export const BatchUpload = ({
  batchText,
  setBatchText,
  batchFileName,
  loading,
  error,
  domainFilter,
  setDomainFilter,
  sourceFilter,
  setSourceFilter,
  destinationFilter,
  setDestinationFilter,
  batchAnalytics,
  batchResults,
  onBatchFile,
  onBatchPredict,
  onClear
}) => {
  const metrics = batchAnalytics ? [
    { label: 'Total samples', value: batchAnalytics.total_samples },
    { label: 'Attack count', value: batchAnalytics.attack_count },
    { label: 'Anomaly count', value: batchAnalytics.anomaly_count },
    { label: 'Filter active', value: batchAnalytics.filter_active ? 'Yes' : 'No' }
  ] : []

  return (
    <>
      <div className="panel-header">
        <div>
          <h2>Batch traffic analysis</h2>
          <p>Upload traffic records or paste JSON/CSV to run bulk detection and analytics.</p>
        </div>
        <span className="badge">Bulk mode</span>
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

      <label className="file-upload-label">
        <span>Upload batch file</span>
        <input
          type="file"
          accept="application/json,text/csv"
          onChange={(event) => onBatchFile(event.target.files?.[0])}
        />
      </label>
      {batchFileName && <p className="file-name">Loaded: {batchFileName}</p>}

      <label htmlFor="batchText">Or paste batch JSON / CSV</label>
      <textarea
        id="batchText"
        rows="14"
        value={batchText}
        onChange={(event) => setBatchText(event.target.value)}
        placeholder="Paste JSON array or CSV content here..."
      />
      <div className="actions">
        <button type="button" className="primary" onClick={onBatchPredict} disabled={loading}>
          {loading ? 'Predicting batch…' : 'Run batch prediction'}
        </button>
        <button type="button" className="secondary" onClick={onClear}>
          Clear
        </button>
      </div>

      {error && <div className="alert error">{error}</div>}
      {batchAnalytics && <MetricGrid metrics={metrics} />}

      {batchResults.length > 0 && (
        <div className="result-card">
          <h3>Batch response preview</h3>
          <p>{batchResults.length} results received.</p>
          <div className="stream-table-wrap">
            <table className="stream-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Attack</th>
                  <th>Anomaly</th>
                  <th>Confidence</th>
                  <th>Alert</th>
                </tr>
              </thead>
              <tbody>
                {batchResults.slice(0, 10).map((result, index) => (
                  <tr key={index}>
                    <td>{index + 1}</td>
                    <td>{result.attack_class}</td>
                    <td>{result.is_anomaly ? 'Yes' : 'No'}</td>
                    <td>{(result.confidence * 100).toFixed(1)}%</td>
                    <td>{result.alert_level}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </>
  )
}
