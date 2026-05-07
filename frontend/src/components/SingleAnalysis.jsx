import { useMemo } from 'react'

export const SingleAnalysis = ({
  payload,
  setPayload,
  loading,
  error,
  singleResult,
  schema,
  domainFilter,
  setDomainFilter,
  sourceFilter,
  setSourceFilter,
  destinationFilter,
  setDestinationFilter,
  onPredict,
  onLoadSample
}) => {
  const sampleHint = useMemo(() => {
    if (!schema || !schema.feature_names?.length) {
      return 'Paste a JSON object with feature values, or a JSON array of feature values.'
    }
    return `Use feature names such as ${schema.feature_names.slice(0, 6).join(', ')}...`
  }, [schema])

  return (
    <>
      <div className="panel-header">
        <div>
          <h2>Single traffic analysis</h2>
          <p>Paste a payload and optionally monitor a domain or IP address.</p>
        </div>
        <span className="badge">Deep inspect</span>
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

      <form onSubmit={onPredict}>
        <label htmlFor="payload">Feature payload (JSON)</label>
        <textarea
          id="payload"
          rows="16"
          value={payload}
          onChange={(event) => setPayload(event.target.value)}
          placeholder={sampleHint}
        />
        <div className="actions">
          <button type="submit" className="primary" disabled={loading}>
            {loading ? 'Running…' : 'Run single analysis'}
          </button>
          <button type="button" className="secondary" onClick={onLoadSample}>
            Load sample
          </button>
        </div>
      </form>
      {error && <div className="alert error">{error}</div>}
      {singleResult && (
        <div className="result-card">
          <h3>Inference result</h3>
          <pre>{JSON.stringify(singleResult, null, 2)}</pre>
        </div>
      )}
    </>
  )
}
