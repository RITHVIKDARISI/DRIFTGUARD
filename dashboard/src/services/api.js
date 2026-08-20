const API_BASE_URL = 'http://localhost:8000/api';

// Generate session ID for tab isolation
let sessionId = sessionStorage.getItem('driftguard_session_id');
if (!sessionId) {
  sessionId = 'session_' + Math.random().toString(36).substring(2, 11);
  sessionStorage.setItem('driftguard_session_id', sessionId);
}

const getHeaders = () => ({
  'Content-Type': 'application/json',
  'X-Session-ID': sessionId
});

export async function fetchStatus() {
  const res = await fetch(`${API_BASE_URL}/status`, {
    headers: { 'X-Session-ID': sessionId }
  });
  if (!res.ok) throw new Error('Failed to fetch status');
  return res.json();
}

export async function fetchDatasetDrift(domain = 'Finance') {
  const res = await fetch(`${API_BASE_URL}/dataset-drift?domain=${encodeURIComponent(domain)}`, {
    headers: { 'X-Session-ID': sessionId }
  });
  if (!res.ok) throw new Error('Failed to fetch dataset drift');
  return res.json();
}

export async function switchDomain(domain) {
  const res = await fetch(`${API_BASE_URL}/domain`, {
    method: 'POST',
    headers: getHeaders(),
    body: JSON.stringify({ domain })
  });
  if (!res.ok) throw new Error('Failed to switch domain');
  return res.json();
}

export async function streamStep(batchSize = 100, driftSeverity = 0.0) {
  const res = await fetch(`${API_BASE_URL}/stream/step`, {
    method: 'POST',
    headers: getHeaders(),
    body: JSON.stringify({ batch_size: batchSize, drift_severity: driftSeverity })
  });
  if (!res.ok) throw new Error('Failed to send stream step');
  return res.json();
}

export async function fetchEngineeringDashboard() {
  const res = await fetch(`${API_BASE_URL}/dashboard/engineering`, {
    headers: { 'X-Session-ID': sessionId }
  });
  if (!res.ok) throw new Error('Failed to fetch engineering data');
  return res.json();
}

export async function fetchBusinessDashboard() {
  const res = await fetch(`${API_BASE_URL}/dashboard/business`, {
    headers: { 'X-Session-ID': sessionId }
  });
  if (!res.ok) throw new Error('Failed to fetch business data');
  return res.json();
}

export async function fetchAdminDashboard() {
  const res = await fetch(`${API_BASE_URL}/dashboard/admin`, {
    headers: { 'X-Session-ID': sessionId }
  });
  if (!res.ok) throw new Error('Failed to fetch admin data');
  return res.json();
}

export async function fetchBenchmarkResults() {
  const res = await fetch(`${API_BASE_URL}/benchmark/results`, {
    headers: { 'X-Session-ID': sessionId }
  });
  if (!res.ok) throw new Error('Failed to fetch benchmark results');
  return res.json();
}

export async function resetCalibration() {
  const res = await fetch(`${API_BASE_URL}/calibration/reset`, {
    method: 'POST',
    headers: getHeaders()
  });
  if (!res.ok) throw new Error('Failed to reset calibration');
  return res.json();
}
