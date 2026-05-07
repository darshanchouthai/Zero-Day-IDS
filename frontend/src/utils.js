export const parseJSON = (value) => {
  try {
    return JSON.parse(value)
  } catch {
    return null
  }
}

export const parseCSV = (csvText) => {
  const lines = csvText
    .trim()
    .split(/\r?\n/)
    .filter((line) => line.trim())
  if (!lines.length) return []

  const header = lines[0].split(',').map((h) => h.trim())
  const rows = lines.slice(1)
  return rows.map((line) => {
    const values = line.split(',').map((v) => v.trim())
    if (values.length !== header.length) return null
    return header.reduce((acc, key, index) => {
      const parsed = Number(values[index])
      acc[key] = Number.isNaN(parsed) ? values[index] : parsed
      return acc
    }, {})
  }).filter((row) => row !== null)
}

export const buildSamplePayload = (schema) => {
  const defaultExample = { feature_dict: {} }
  if (!schema || !schema.feature_names?.length) {
    return defaultExample
  }

  const payload = schema.feature_names.slice(0, 20).reduce((acc, name) => {
    acc[name] = 0
    return acc
  }, {})

  return { feature_dict: payload }
}
