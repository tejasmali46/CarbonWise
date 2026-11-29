const API_BASE_URL = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/+$/, '')

class ApiError extends Error {
  constructor(message, status = 0, details = null) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.details = details
  }
}

async function request(path, options = {}) {
  const url = `${API_BASE_URL}${path}`
  const controller = new AbortController()
  const timeoutId = setTimeout(() => controller.abort(), options.timeoutMs || 45000)

  try {
    const response = await fetch(url, {
      ...options,
      signal: controller.signal,
      headers: {
        'Content-Type': 'application/json',
        ...(options.headers || {}),
      },
    })

    const contentType = response.headers.get('content-type') || ''
    const data = contentType.includes('application/json') ? await response.json() : null

    if (!response.ok) {
      let message = `Request failed with status ${response.status}`
      if (data?.detail) {
        if (Array.isArray(data.detail)) {
          message = data.detail.map((err) => `${err.loc?.slice(-1)[0] || 'field'}: ${err.msg}`).join('; ')
        } else {
          message = String(data.detail)
        }
      }
      throw new ApiError(message, response.status, data)
    }

    return data
  } catch (err) {
    if (err instanceof ApiError) throw err
    if (err.name === 'AbortError') {
      throw new ApiError('Request timed out while contacting the CarbonWise backend.', 408)
    }
    throw new ApiError(
      `Unable to reach the CarbonWise API at ${API_BASE_URL}. Ensure the FastAPI server is running.`,
      0
    )
  } finally {
    clearTimeout(timeoutId)
  }
}

export function getApiBaseUrl() {
  return API_BASE_URL
}

export function fetchHealth() {
  return request('/api/health')
}

export function fetchModelInfo() {
  return request('/api/model-info')
}

export function fetchAnalytics() {
  return request('/api/analytics')
}

export function fetchClassificationInfo() {
  return request('/api/classification-info')
}

export function fetchClusteringInfo() {
  return request('/api/clustering-info')
}

export function fetchVisualizations() {
  return request('/api/visualizations')
}

export function predictCarbonFootprint(payload) {
  return request('/api/predict', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export function getVisualizationUrl(relativeOrFilename) {
  if (!relativeOrFilename) return ''
  if (relativeOrFilename.startsWith('http')) return relativeOrFilename
  if (relativeOrFilename.startsWith('/')) return `${API_BASE_URL}${relativeOrFilename}`
  return `${API_BASE_URL}/api/visualizations/${relativeOrFilename}`
}

export { ApiError }
