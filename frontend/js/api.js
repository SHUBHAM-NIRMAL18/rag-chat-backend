/**
 * RAG Backend API Client
 * Clean HTTP client for interacting with the FastAPI RAG backend.
 */

class ApiClient {
  constructor() {
    this.baseUrl = localStorage.getItem('rag_api_base_url') || window.location.origin;
    if (this.baseUrl.endsWith('/ui')) {
      this.baseUrl = this.baseUrl.replace(/\/ui$/, '');
    }
  }

  setBaseUrl(url) {
    this.baseUrl = url.replace(/\/+$/, '');
    localStorage.setItem('rag_api_base_url', this.baseUrl);
  }

  getBaseUrl() {
    return this.baseUrl;
  }

  async request(endpoint, options = {}) {
    const url = `${this.baseUrl}${endpoint}`;
    const startTime = performance.now();

    try {
      const response = await fetch(url, {
        ...options,
        headers: {
          ...(options.headers || {}),
        },
      });

      const latencyMs = Math.round(performance.now() - startTime);

      if (response.status === 204) {
        return { data: null, latencyMs, status: 204 };
      }

      const contentType = response.headers.get('content-type');
      let data = null;
      if (contentType && contentType.includes('application/json')) {
        data = await response.json();
      } else {
        data = await response.text();
      }

      if (!response.ok) {
        const errorMsg = data?.detail || data?.message || `HTTP ${response.status}: ${response.statusText}`;
        throw new Error(errorMsg);
      }

      return { data, latencyMs, status: response.status };
    } catch (err) {
      const latencyMs = Math.round(performance.now() - startTime);
      throw {
        message: err.message || 'Network request failed',
        status: err.status || 0,
        latencyMs,
      };
    }
  }

  // --- Health Checks ---
  async checkHealth() {
    return this.request('/health');
  }

  async checkReadiness() {
    return this.request('/health/ready');
  }

  async checkApiHealth() {
    return this.request('/api/v1/health');
  }

  // --- Ingestion & Documents ---
  async ingestDocument(file, strategy = 'fixed', chunkSize = 500, chunkOverlap = 50) {
    const formData = new FormData();
    formData.append('file', file);

    const queryParams = new URLSearchParams({
      strategy,
      chunk_size: chunkSize.toString(),
      chunk_overlap: chunkOverlap.toString(),
    });

    return this.request(`/api/v1/ingest?${queryParams.toString()}`, {
      method: 'POST',
      body: formData,
    });
  }

  async listDocuments(skip = 0, limit = 50) {
    return this.request(`/api/v1/documents?skip=${skip}&limit=${limit}`);
  }

  async getDocument(documentId) {
    return this.request(`/api/v1/documents/${documentId}`);
  }

  async deleteDocument(documentId) {
    return this.request(`/api/v1/documents/${documentId}`, {
      method: 'DELETE',
    });
  }

  // --- Chat & Grounded RAG ---
  async sendChatMessage(sessionId, message, topK = null, documentId = null, options = {}) {
    const payload = {
      session_id: sessionId,
      message: message,
    };
    if (topK !== null && topK !== undefined) {
      payload.top_k = parseInt(topK, 10);
    }
    if (documentId) {
      payload.document_id = documentId;
    }
    if (options.enableRewriting !== undefined) {
      payload.enable_rewriting = options.enableRewriting;
    }
    if (options.enableReranking !== undefined) {
      payload.enable_reranking = options.enableReranking;
    }
    if (options.scoreThreshold !== undefined && options.scoreThreshold !== null) {
      payload.score_threshold = parseFloat(options.scoreThreshold);
    }

    return this.request('/api/v1/chat', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(payload),
    });
  }

  async streamChatMessage(sessionId, message, topK = null, documentId = null, onEvent = () => {}, options = {}) {
    const payload = {
      session_id: sessionId,
      message: message,
    };
    if (topK !== null && topK !== undefined) {
      payload.top_k = parseInt(topK, 10);
    }
    if (documentId) {
      payload.document_id = documentId;
    }
    if (options.enableRewriting !== undefined) {
      payload.enable_rewriting = options.enableRewriting;
    }
    if (options.enableReranking !== undefined) {
      payload.enable_reranking = options.enableReranking;
    }
    if (options.scoreThreshold !== undefined && options.scoreThreshold !== null) {
      payload.score_threshold = parseFloat(options.scoreThreshold);
    }

    const url = `${this.baseUrl}/api/v1/chat/stream`;
    const response = await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      const err = await response.text();
      throw new Error(err || `Stream failed with status ${response.status}`);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n\n');
      buffer = lines.pop();

      for (const block of lines) {
        if (!block.trim()) continue;
        const eventMatch = block.match(/^event:\s*(.+)$/m);
        const dataMatch = block.match(/^data:\s*(.+)$/m);

        const eventType = eventMatch ? eventMatch[1].trim() : 'message';
        let parsedData = null;
        if (dataMatch) {
          try {
            parsedData = JSON.parse(dataMatch[1].trim());
          } catch {
            parsedData = dataMatch[1].trim();
          }
        }

        onEvent(eventType, parsedData);
      }
    }
  }

  async getChatHistory(sessionId) {
    return this.request(`/api/v1/chat/history/${encodeURIComponent(sessionId)}`);
  }

  async clearChatHistory(sessionId) {
    return this.request(`/api/v1/chat/history/${encodeURIComponent(sessionId)}`, {
      method: 'DELETE',
    });
  }

  // --- Bookings ---
  async listBookings(skip = 0, limit = 50) {
    return this.request(`/api/v1/bookings?skip=${skip}&limit=${limit}`);
  }

  async getBooking(bookingId) {
    return this.request(`/api/v1/bookings/${bookingId}`);
  }

  async deleteBooking(bookingId) {
    return this.request(`/api/v1/bookings/${bookingId}`, {
      method: 'DELETE',
    });
  }
}

export const api = new ApiClient();
