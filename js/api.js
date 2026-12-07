async function fetchPrediction(payload) {
  const url = `${CONFIG.API_BASE_URL}${CONFIG.ENDPOINTS.PREDICT}`;
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 2*60000);
  try {
    const response = await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json'
      },
      body: JSON.stringify(payload),
      signal: controller.signal
    });
    clearTimeout(timeoutId);
    if (!response.ok) {
      const errData = await response.json().catch(() => ({}));
      throw new Error(errData.message || `HTTP error! status: ${response.status}`);
    }
    return await response.json();
  } catch (error) {
    clearTimeout(timeoutId);
    if (error.name === 'AbortError') {
      throw new Error('Время ожидания ответа от сервера истекло.');
    }
    throw error;
  }
}
