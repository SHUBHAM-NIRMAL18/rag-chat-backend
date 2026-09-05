import { api } from './api.js';

// Global Application State
const state = {
  activeTab: 'chat',
  activeDeckTab: 'sources',
  sessionId: generateSessionId(),
  topK: 4,
  selectedFile: null,
  documents: [],
  bookings: [],
  lastResponseData: null,
  isGenerating: false,
};

// Utilities
function generateSessionId() {
  return 'sess-' + Math.random().toString(36).substring(2, 10) + '-' + Date.now().toString(36).substring(4);
}

function formatBytes(bytes, decimals = 2) {
  if (!+bytes) return '0 Bytes';
  const k = 1024;
  const dm = decimals < 0 ? 0 : decimals;
  const sizes = ['Bytes', 'KB', 'MB', 'GB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return `${parseFloat((bytes / Math.pow(k, i)).toFixed(dm))} ${sizes[i]}`;
}

function formatDate(isoString) {
  if (!isoString) return '-';
  try {
    const d = new Date(isoString);
    return d.toLocaleString(undefined, {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    });
  } catch {
    return isoString;
  }
}

// Markdown renderer with fallback
function renderMarkdown(text) {
  if (window.marked && typeof window.marked.parse === 'function') {
    try {
      return window.marked.parse(text);
    } catch (e) {
      console.warn('Marked parse error:', e);
    }
  }
  // Safe simple fallback
  const escaped = text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
  return `<p>${escaped.replace(/\n\n/g, '</p><p>').replace(/\n/g, '<br/>')}</p>`;
}

// Toast Notifications
export function showToast(message, type = 'info') {
  const container = document.getElementById('toast-container');
  if (!container) return;

  const toast = document.createElement('div');
  toast.className = `toast ${type}`;
  
  const icon = type === 'success' ? '✓' : type === 'error' ? '✕' : 'ℹ';
  toast.innerHTML = `<span>${icon}</span> <span>${message}</span>`;

  container.appendChild(toast);
  setTimeout(() => {
    toast.style.opacity = '0';
    toast.style.transform = 'translateY(10px)';
    toast.style.transition = 'all 0.2s ease';
    setTimeout(() => toast.remove(), 200);
  }, 3500);
}

// ==========================================================================
// WORKSPACE NAVIGATION
// ==========================================================================
function initNavigation() {
  const tabButtons = document.querySelectorAll('.tab-btn');
  tabButtons.forEach(btn => {
    btn.addEventListener('click', () => {
      const targetTab = btn.dataset.tab;
      switchTab(targetTab);
    });
  });

  // Deck tabs (Right pane in chat)
  const deckTabButtons = document.querySelectorAll('.deck-tab-btn');
  deckTabButtons.forEach(btn => {
    btn.addEventListener('click', () => {
      const targetDeckTab = btn.dataset.deckTab;
      switchDeckTab(targetDeckTab);
    });
  });
}

function switchTab(tabName) {
  state.activeTab = tabName;

  // Update tab buttons
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.tab === tabName);
  });

  // Update content panels
  document.querySelectorAll('.workspace-tab-content').forEach(panel => {
    panel.classList.toggle('active', panel.id === `tab-content-${tabName}`);
  });

  // Trigger refreshes for active workspace
  if (tabName === 'ingestion') {
    loadDocumentsList();
  } else if (tabName === 'bookings') {
    loadBookingsList();
  }
}

function switchDeckTab(deckTabName) {
  state.activeDeckTab = deckTabName;

  document.querySelectorAll('.deck-tab-btn').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.deckTab === deckTabName);
  });

  document.querySelectorAll('.deck-tab-panel').forEach(panel => {
    panel.classList.toggle('active', panel.id === `deck-panel-${deckTabName}`);
  });
}

// ==========================================================================
// HEARTBEAT & SYSTEM STATUS
// ==========================================================================
async function checkSystemHealth() {
  const dot = document.getElementById('status-dot');
  const text = document.getElementById('status-text');
  const urlDisplay = document.getElementById('api-url-display');

  if (urlDisplay) {
    urlDisplay.textContent = api.getBaseUrl().replace(/^https?:\/\//, '');
  }

  try {
    const { data, latencyMs } = await api.checkReadiness();
    if (dot) {
      dot.className = data.status === 'ready' ? 'status-dot online' : 'status-dot warning';
    }
    if (text) {
      const isReady = data.status === 'ready';
      text.textContent = isReady ? `Ready (${latencyMs}ms)` : `Degraded (${latencyMs}ms)`;
      text.title = `PG: ${data.components?.postgres?.status || '?'}, Redis: ${data.components?.redis?.status || '?'}, Qdrant: ${data.components?.qdrant?.status || '?'}`;
    }
  } catch (err) {
    try {
      const { latencyMs } = await api.checkHealth();
      if (dot) dot.className = 'status-dot online';
      if (text) text.textContent = `Online (${latencyMs}ms)`;
    } catch {
      if (dot) dot.className = 'status-dot error';
      if (text) text.textContent = 'Disconnected';
    }
  }
}

// ==========================================================================
// WORKSPACE 1: CHAT & GROUNDED RAG CONTROLLER
// ==========================================================================
function initChatWorkspace() {
  // Session display
  updateSessionDisplay();

  // Session Action Buttons
  const btnNewSession = document.getElementById('btn-new-session');
  if (btnNewSession) {
    btnNewSession.addEventListener('click', () => {
      state.sessionId = generateSessionId();
      updateSessionDisplay();
      clearChatUI();
      resetInspectionDeck();
      showToast(`Started new session: ${state.sessionId}`, 'info');
    });
  }

  const btnCopySession = document.getElementById('btn-copy-session');
  if (btnCopySession) {
    btnCopySession.addEventListener('click', () => {
      navigator.clipboard.writeText(state.sessionId);
      showToast('Session ID copied to clipboard', 'success');
    });
  }

  const btnClearHistory = document.getElementById('btn-clear-history');
  if (btnClearHistory) {
    btnClearHistory.addEventListener('click', async () => {
      if (confirm('Clear Redis conversation memory for this session?')) {
        try {
          await api.clearChatHistory(state.sessionId);
          clearChatUI();
          resetInspectionDeck();
          showToast('Redis session history cleared', 'success');
        } catch (err) {
          showToast(err.message || 'Failed to clear history', 'error');
        }
      }
    });
  }

  // Top-K Slider
  const sliderTopK = document.getElementById('slider-top-k');
  const labelTopK = document.getElementById('val-top-k');
  if (sliderTopK && labelTopK) {
    sliderTopK.value = state.topK;
    labelTopK.textContent = state.topK;
    sliderTopK.addEventListener('input', (e) => {
      state.topK = parseInt(e.target.value, 10);
      labelTopK.textContent = state.topK;
    });
  }

  // Score Threshold Slider
  const sliderThreshold = document.getElementById('slider-threshold');
  const labelThreshold = document.getElementById('val-threshold');
  if (sliderThreshold && labelThreshold) {
    sliderThreshold.addEventListener('input', (e) => {
      labelThreshold.textContent = (parseInt(e.target.value, 10) / 100).toFixed(2);
    });
  }

  // Prompt Preset Chips
  document.querySelectorAll('.preset-chip').forEach(chip => {
    chip.addEventListener('click', () => {
      const prompt = chip.dataset.prompt;
      const input = document.getElementById('chat-input');
      if (input) {
        input.value = prompt;
        input.focus();
      }
    });
  });

  // Chat Input & Submit
  const chatInput = document.getElementById('chat-input');
  const btnSend = document.getElementById('btn-send');

  if (chatInput) {
    chatInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendChatMessage();
      }
    });
  }

  if (btnSend) {
    btnSend.addEventListener('click', () => sendChatMessage());
  }
}

function updateSessionDisplay() {
  const el = document.getElementById('current-session-id');
  if (el) {
    el.textContent = state.sessionId;
  }
}

function clearChatUI() {
  const stream = document.getElementById('message-stream');
  if (!stream) return;
  stream.innerHTML = `
    <div class="empty-chat-state" id="empty-chat-state">
      <div class="empty-icon">⚡</div>
      <h3>RAG & Autonomous Booking Workbench</h3>
      <p>Ask grounded questions against indexed documents or test multi-turn interview booking slot extraction in real-time.</p>
    </div>
  `;
}

function showQueryRewriteBanner(original, rewritten) {
  const banner = document.getElementById('deck-query-rewrite-banner');
  const textEl = document.getElementById('deck-query-rewrite-text');
  if (banner && textEl) {
    banner.style.display = 'block';
    textEl.innerHTML = `<span style="color: var(--text-muted);">From:</span> "${escapeHtml(original)}"<br/><span style="color: var(--accent-cyan); font-weight: 600;">➔</span> "${escapeHtml(rewritten)}"`;
  }
}

function hideQueryRewriteBanner() {
  const banner = document.getElementById('deck-query-rewrite-banner');
  if (banner) banner.style.display = 'none';
}

function resetInspectionDeck() {
  hideQueryRewriteBanner();

  // Reset Sources
  const sourcesContainer = document.getElementById('deck-sources-list');
  if (sourcesContainer) {
    sourcesContainer.innerHTML = `
      <div style="color: var(--text-muted); font-size: 12px; text-align: center; padding: 24px 0;">
        No retrieval queries executed in this turn.
      </div>
    `;
  }
  const sourcesCount = document.getElementById('deck-sources-count');
  if (sourcesCount) sourcesCount.textContent = '0';

  // Reset Booking State Tracker
  updateBookingVisualizer(null);

  // Reset Raw JSON
  const rawBox = document.getElementById('raw-json-content');
  if (rawBox) {
    rawBox.textContent = '// Ready for request...';
  }
}

async function sendChatMessage() {
  const input = document.getElementById('chat-input');
  const message = input.value.trim();
  if (!message || state.isGenerating) return;

  // Clear input
  input.value = '';

  // Remove empty state
  const emptyState = document.getElementById('empty-chat-state');
  if (emptyState) emptyState.remove();

  // Append user message
  appendMessageToStream('user', message);

  // Document scoping
  const docSelect = document.getElementById('select-filter-doc');
  const docId = docSelect && docSelect.value ? docSelect.value : null;

  // Streaming toggle
  const toggleStream = document.getElementById('toggle-stream');
  const isStream = toggleStream ? toggleStream.checked : true;

  // Advanced RAG Options
  const toggleRewrite = document.getElementById('toggle-rewrite');
  const enableRewriting = toggleRewrite ? toggleRewrite.checked : true;

  const toggleRerank = document.getElementById('toggle-rerank');
  const enableReranking = toggleRerank ? toggleRerank.checked : true;

  const sliderThreshold = document.getElementById('slider-threshold');
  const scoreThreshold = sliderThreshold ? (parseInt(sliderThreshold.value, 10) / 100) : 0.35;

  const chatOptions = {
    enableRewriting,
    enableReranking,
    scoreThreshold,
  };

  hideQueryRewriteBanner();

  state.isGenerating = true;
  const btnSend = document.getElementById('btn-send');
  if (btnSend) btnSend.disabled = true;

  const startTime = performance.now();

  if (isStream) {
    // Append empty streaming assistant item
    const stream = document.getElementById('message-stream');
    const msgItem = document.createElement('div');
    msgItem.className = 'message-item assistant';
    const timeStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
    msgItem.innerHTML = `
      <div class="message-header">
        <span class="role-badge assistant">assistant</span>
        <span>${timeStr}</span>
        <span class="latency-meta" id="stream-meta">⚡ streaming...</span>
      </div>
      <div class="message-bubble" id="stream-content">
        <span class="streaming-cursor">▍</span>
      </div>
    `;
    stream.appendChild(msgItem);
    stream.scrollTop = stream.scrollHeight;

    const contentEl = msgItem.querySelector('#stream-content');
    const metaEl = msgItem.querySelector('#stream-meta');
    let accumulatedText = '';
    let streamSources = [];
    let streamBooking = null;
    let streamRewrittenQuery = null;

    try {
      await api.streamChatMessage(state.sessionId, message, state.topK, docId, (eventType, data) => {
        if (eventType === 'query_rewrite' && data?.rewritten) {
          streamRewrittenQuery = data.rewritten;
          showQueryRewriteBanner(data.original, data.rewritten);
        } else if (eventType === 'sources' && data?.sources) {
          streamSources = data.sources;
          if (data.rewritten_query) {
            streamRewrittenQuery = data.rewritten_query;
            showQueryRewriteBanner(message, data.rewritten_query);
          }
          updateSourcesInspector(streamSources, streamRewrittenQuery);
        } else if (eventType === 'booking' && data) {
          streamBooking = data;
          updateBookingVisualizer(data);
        } else if (eventType === 'token' && data?.token) {
          accumulatedText += data.token;
          contentEl.innerHTML = renderMarkdown(accumulatedText) + '<span class="streaming-cursor">▍</span>';
          stream.scrollTop = stream.scrollHeight;
        } else if (eventType === 'done') {
          const latencyMs = Math.round(performance.now() - startTime);
          metaEl.textContent = `⚡ ${latencyMs}ms ${streamSources.length > 0 ? `• ${streamSources.length} chunks` : ''}`;
          contentEl.innerHTML = renderMarkdown(accumulatedText);

          // Append citations if any
          if (streamSources.length > 0) {
            const citDiv = document.createElement('div');
            citDiv.className = 'message-citations';
            citDiv.innerHTML = streamSources.map(s => `
              <div class="citation-chip" title="Vector Score: ${(s.score * 100).toFixed(1)}%${s.rerank_score !== null && s.rerank_score !== undefined ? `, Rerank: ${(s.rerank_score * 100).toFixed(1)}%` : ''}">
                <span>📄 ${escapeHtml(s.filename)} #${s.chunk_index}</span>
                <span class="score-badge">${(s.score * 100).toFixed(0)}%</span>
                ${s.rerank_score !== null && s.rerank_score !== undefined ? `
                  <span class="score-badge" style="background-color: #312e81; color: #c7d2fe;">🎯 ${(s.rerank_score * 100).toFixed(0)}%</span>
                ` : ''}
              </div>
            `).join('');
            contentEl.appendChild(citDiv);
          }

          updateRawJsonInspector({
            session_id: state.sessionId,
            response: accumulatedText,
            sources: streamSources,
            rewritten_query: streamRewrittenQuery,
            booking: streamBooking,
            latency_ms: latencyMs,
          });
        }
      }, chatOptions);
    } catch (err) {
      contentEl.innerHTML = `⚠️ **Error during streaming:** ${escapeHtml(err.message)}`;
      showToast(err.message || 'Stream error', 'error');
    } finally {
      state.isGenerating = false;
      if (btnSend) btnSend.disabled = false;
      input.focus();
    }
  } else {
    // Non-streaming fallback
    const typingId = appendTypingIndicator();
    try {
      const { data, latencyMs } = await api.sendChatMessage(state.sessionId, message, state.topK, docId, chatOptions);
      removeTypingIndicator(typingId);

      state.lastResponseData = data;
      appendMessageToStream('assistant', data.response, data.sources, latencyMs);

      if (data.rewritten_query) {
        showQueryRewriteBanner(message, data.rewritten_query);
      } else {
        hideQueryRewriteBanner();
      }

      updateSourcesInspector(data.sources, data.rewritten_query);
      updateBookingVisualizer(data.booking);
      updateRawJsonInspector(data);
    } catch (err) {
      removeTypingIndicator(typingId);
      appendMessageToStream('assistant', `⚠️ **Error executing query:** ${err.message}`);
      showToast(err.message || 'Chat error', 'error');
    } finally {
      state.isGenerating = false;
      if (btnSend) btnSend.disabled = false;
      input.focus();
    }
  }
}

function appendMessageToStream(role, text, sources = [], latencyMs = null) {
  const stream = document.getElementById('message-stream');
  if (!stream) return;

  const item = document.createElement('div');
  item.className = `message-item ${role}`;

  const timeStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });

  let citationsHtml = '';
  if (sources && sources.length > 0) {
    citationsHtml = `
      <div class="message-citations">
        ${sources.map((s, idx) => `
          <div class="citation-chip" title="Vector Score: ${(s.score * 100).toFixed(1)}%${s.rerank_score !== null && s.rerank_score !== undefined ? `, Rerank: ${(s.rerank_score * 100).toFixed(1)}%` : ''}">
            <span>📄 ${escapeHtml(s.filename)} #${s.chunk_index}</span>
            <span class="score-badge">${(s.score * 100).toFixed(0)}%</span>
            ${s.rerank_score !== null && s.rerank_score !== undefined ? `
              <span class="score-badge" style="background-color: #312e81; color: #c7d2fe;">🎯 ${(s.rerank_score * 100).toFixed(0)}%</span>
            ` : ''}
          </div>
        `).join('')}
      </div>
    `;
  }

  let latencyHtml = '';
  if (latencyMs !== null) {
    latencyHtml = `
      <span class="latency-meta">
        ⚡ ${latencyMs}ms ${sources.length > 0 ? `• ${sources.length} chunks` : ''}
      </span>
    `;
  }

  item.innerHTML = `
    <div class="message-header">
      <span class="role-badge ${role}">${role}</span>
      <span>${timeStr}</span>
      ${latencyHtml}
    </div>
    <div class="message-bubble">
      ${role === 'assistant' ? renderMarkdown(text) : escapeHtml(text)}
      ${citationsHtml}
    </div>
  `;

  stream.appendChild(item);
  stream.scrollTop = stream.scrollHeight;
}

function appendTypingIndicator() {
  const stream = document.getElementById('message-stream');
  if (!stream) return null;

  const id = 'typing-' + Date.now();
  const item = document.createElement('div');
  item.id = id;
  item.className = 'message-item assistant';
  item.innerHTML = `
    <div class="message-header">
      <span class="role-badge assistant">assistant</span>
      <span class="latency-meta">Thinking & retrieving...</span>
    </div>
    <div class="message-bubble" style="color: var(--text-muted); font-style: italic;">
      Retrieving context & generating answer...
    </div>
  `;
  stream.appendChild(item);
  stream.scrollTop = stream.scrollHeight;
  return id;
}

function removeTypingIndicator(id) {
  if (!id) return;
  const el = document.getElementById(id);
  if (el) el.remove();
}

function updateSourcesInspector(sources, rewrittenQuery = null) {
  const container = document.getElementById('deck-sources-list');
  const countBadge = document.getElementById('deck-sources-count');
  if (!container) return;

  if (!sources || sources.length === 0) {
    container.innerHTML = `
      <div style="color: var(--text-muted); font-size: 12px; text-align: center; padding: 24px 0;">
        No document chunks passed relevance threshold for this query.
      </div>
    `;
    if (countBadge) countBadge.textContent = '0';
    return;
  }

  if (countBadge) countBadge.textContent = sources.length.toString();

  container.innerHTML = sources.map((s, idx) => `
    <div class="source-card">
      <div class="source-header">
        <div class="source-title">
          <span>📄</span>
          <span>${escapeHtml(s.filename)}</span>
        </div>
        <div class="source-meta">
          <span class="score-badge">Vector: ${(s.score * 100).toFixed(1)}%</span>
          ${s.rerank_score !== null && s.rerank_score !== undefined ? `
            <span class="score-badge" style="background-color: #312e81; color: #a5b4fc;">Rerank: ${(s.rerank_score * 100).toFixed(1)}%</span>
          ` : ''}
        </div>
      </div>
      <div style="font-family: var(--font-mono); font-size: 10.5px; color: var(--text-muted); display: flex; gap: 8px;">
        <span>Chunk #${s.chunk_index}</span>
        <span>Doc ID: ${s.document_id ? s.document_id.substring(0, 8) + '...' : '-'}</span>
        <span>Chunk ID: ${s.chunk_id ? s.chunk_id.substring(0, 8) + '...' : '-'}</span>
      </div>
      <div class="source-snippet">${escapeHtml(s.text_snippet)}</div>
    </div>
  `).join('');
}

function updateBookingVisualizer(booking) {
  const container = document.getElementById('deck-booking-tracker');
  const countBadge = document.getElementById('deck-booking-badge');
  if (!container) return;

  if (!booking) {
    container.innerHTML = `
      <div class="booking-tracker-card">
        <div class="state-badge-row">
          <span style="font-size: 13px; font-weight: 600;">Interview Booking Intent</span>
          <span class="state-pill idle">IDLE</span>
        </div>
        <div style="color: var(--text-muted); font-size: 12px;">
          No active booking intent detected in this turn. Try prompting: <em>"I'd like to schedule an interview for tomorrow"</em>.
        </div>
      </div>
    `;
    if (countBadge) {
      countBadge.textContent = 'IDLE';
      countBadge.className = 'tab-count';
    }
    return;
  }

  const status = booking.status;
  const isConfirmed = status === 'CONFIRMED';
  const isInProgress = status === 'IN_PROGRESS';

  if (countBadge) {
    countBadge.textContent = status;
    countBadge.className = `tab-count ${isConfirmed ? 'accent-emerald' : 'accent-amber'}`;
  }

  let slotsData = {};
  let missingFields = [];

  if (isConfirmed && booking.booking) {
    slotsData = {
      name: booking.booking.name,
      email: booking.booking.email,
      date: booking.booking.booking_date,
      time: booking.booking.booking_time,
    };
  } else if (isInProgress) {
    slotsData = booking.slots || {};
    missingFields = booking.missing_fields || [];
  }

  container.innerHTML = `
    <div class="booking-tracker-card">
      <div class="state-badge-row">
        <span style="font-size: 13px; font-weight: 700;">Interview Booking State</span>
        <span class="state-pill ${isConfirmed ? 'confirmed' : 'in-progress'}">${status}</span>
      </div>

      <div class="slot-grid">
        ${renderSlotBox('Name', slotsData.name, missingFields.includes('name'))}
        ${renderSlotBox('Email', slotsData.email, missingFields.includes('email'))}
        ${renderSlotBox('Date', slotsData.date, missingFields.includes('date'))}
        ${renderSlotBox('Time', slotsData.time, missingFields.includes('time'))}
      </div>

      ${isConfirmed ? `
        <div style="background-color: var(--accent-emerald-bg); border: 1px solid var(--accent-emerald-border); border-radius: var(--radius-sm); padding: 10px; font-size: 12px; color: #a7f3d0;">
          🎉 <strong>Booking Confirmed & Saved to PostgreSQL!</strong><br/>
          ID: <code style="font-family: var(--font-mono);">${booking.booking.id}</code>
        </div>
      ` : ''}

      ${isInProgress && missingFields.length > 0 ? `
        <div style="background-color: var(--accent-amber-bg); border: 1px solid var(--accent-amber-border); border-radius: var(--radius-sm); padding: 10px; font-size: 12px; color: #fde68a;">
          ⏳ <strong>Missing required fields:</strong> ${missingFields.join(', ')}
        </div>
      ` : ''}
    </div>
  `;
}

function renderSlotBox(label, value, isMissing) {
  const hasVal = Boolean(value);
  return `
    <div class="slot-box ${hasVal ? 'filled' : isMissing ? 'missing' : ''}">
      <div class="slot-key">
        <span>${label}</span>
        <span>${hasVal ? '✓' : isMissing ? '⚠️' : '○'}</span>
      </div>
      <div class="slot-val ${hasVal ? '' : 'empty'}">
        ${hasVal ? escapeHtml(value) : 'Not provided'}
      </div>
    </div>
  `;
}

function updateRawJsonInspector(data) {
  const rawBox = document.getElementById('raw-json-content');
  if (rawBox) {
    rawBox.textContent = JSON.stringify(data, null, 2);
  }
}

// ==========================================================================
// WORKSPACE 2: INGESTION & DOCUMENT CHUNK STUDIO
// ==========================================================================
function initIngestionWorkspace() {
  const dropzone = document.getElementById('dropzone');
  const fileInput = document.getElementById('file-input');
  const fileInfo = document.getElementById('file-picked-info');
  const fileNameDisplay = document.getElementById('file-name-display');
  const strategySelect = document.getElementById('ingest-strategy');
  const chunkSizeInput = document.getElementById('chunk-size');
  const chunkOverlapInput = document.getElementById('chunk-overlap');
  const btnIngest = document.getElementById('btn-ingest-submit');
  const btnRefreshDocs = document.getElementById('btn-refresh-docs');

  // File Picker Trigger
  if (dropzone && fileInput) {
    dropzone.addEventListener('click', () => fileInput.click());

    // Drag & Drop
    ['dragenter', 'dragover'].forEach(eventName => {
      dropzone.addEventListener(eventName, (e) => {
        e.preventDefault();
        dropzone.classList.add('dragover');
      });
    });

    ['dragleave', 'drop'].forEach(eventName => {
      dropzone.addEventListener(eventName, (e) => {
        e.preventDefault();
        dropzone.classList.remove('dragover');
      });
    });

    dropzone.addEventListener('drop', (e) => {
      if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
        handleFileSelect(e.dataTransfer.files[0]);
      }
    });

    fileInput.addEventListener('change', (e) => {
      if (e.target.files && e.target.files.length > 0) {
        handleFileSelect(e.target.files[0]);
      }
    });
  }

  function handleFileSelect(file) {
    const ext = file.name.split('.').pop().toLowerCase();
    if (ext !== 'pdf' && ext !== 'txt') {
      showToast('Only .pdf and .txt files are supported', 'error');
      return;
    }
    state.selectedFile = file;
    if (fileNameDisplay) {
      fileNameDisplay.textContent = `${file.name} (${formatBytes(file.size)})`;
    }
    if (fileInfo) {
      fileInfo.style.display = 'flex';
    }
    if (btnIngest) {
      btnIngest.disabled = false;
    }
  }

  // Strategy change
  if (strategySelect && chunkOverlapInput) {
    strategySelect.addEventListener('change', (e) => {
      const isSemantic = e.target.value === 'semantic';
      chunkOverlapInput.disabled = isSemantic;
      chunkOverlapInput.style.opacity = isSemantic ? '0.4' : '1';
    });
  }

  // Ingestion Submit
  if (btnIngest) {
    btnIngest.addEventListener('click', async () => {
      if (!state.selectedFile) return;

      const strategy = strategySelect ? strategySelect.value : 'fixed';
      const chunkSize = chunkSizeInput ? parseInt(chunkSizeInput.value, 10) : 500;
      const chunkOverlap = chunkOverlapInput ? parseInt(chunkOverlapInput.value, 10) : 50;

      btnIngest.disabled = true;
      btnIngest.innerHTML = `<span>⏳ Ingesting & Indexing into Qdrant...</span>`;

      try {
        const { data, latencyMs } = await api.ingestDocument(state.selectedFile, strategy, chunkSize, chunkOverlap);
        
        // Show result banner
        const banner = document.getElementById('ingest-result-banner');
        if (banner) {
          banner.style.display = 'flex';
          banner.innerHTML = `
            <div>
              <strong>✓ Document Ingested & Indexed Successfully! (${latencyMs}ms)</strong><br/>
              <span style="font-size: 11px;">Document ID: ${data.document_id} • Chunks: ${data.chunk_count} • Size: ${formatBytes(data.file_size_bytes)}</span>
            </div>
          `;
        }

        showToast(`Ingested ${data.filename} (${data.chunk_count} chunks)`, 'success');
        
        // Refresh Documents list
        loadDocumentsList();

        // Reset selected file
        state.selectedFile = null;
        if (fileInfo) fileInfo.style.display = 'none';
        if (fileInput) fileInput.value = '';

      } catch (err) {
        showToast(err.message || 'Ingestion failed', 'error');
      } finally {
        btnIngest.disabled = false;
        btnIngest.innerHTML = `<span>🚀 Ingest & Index Document</span>`;
      }
    });
  }

  if (btnRefreshDocs) {
    btnRefreshDocs.addEventListener('click', () => loadDocumentsList());
  }
}

async function loadDocumentsList() {
  const tableBody = document.getElementById('docs-table-body');
  const countBadge = document.getElementById('nav-docs-count');
  if (!tableBody) return;

  tableBody.innerHTML = `
    <tr>
      <td colspan="7" style="text-align: center; color: var(--text-muted); padding: 24px;">
        Loading documents from database...
      </td>
    </tr>
  `;

  try {
    const { data } = await api.listDocuments(0, 100);
    state.documents = data.documents || [];

    // Update Document Scope filter in Chat Workspace
    const filterDocSelect = document.getElementById('select-filter-doc');
    if (filterDocSelect) {
      const currentVal = filterDocSelect.value;
      filterDocSelect.innerHTML = `<option value="">All Documents</option>` +
        state.documents.map(d => `<option value="${d.id}" ${d.id === currentVal ? 'selected' : ''}>${escapeHtml(d.filename)}</option>`).join('');
    }

    if (state.documents.length === 0) {
      tableBody.innerHTML = `
        <tr>
          <td colspan="7" style="text-align: center; color: var(--text-muted); padding: 32px;">
            No documents ingested yet. Upload a .pdf or .txt above to begin!
          </td>
        </tr>
      `;
      return;
    }

    tableBody.innerHTML = state.documents.map(doc => `
      <tr>
        <td style="font-weight: 600; font-family: var(--font-mono);">${escapeHtml(doc.filename)}</td>
        <td><span class="table-badge">${escapeHtml(doc.file_type.toUpperCase())}</span></td>
        <td style="font-family: var(--font-mono);">${formatBytes(doc.file_size_bytes)}</td>
        <td><span class="table-badge ${doc.chunk_strategy}">${escapeHtml(doc.chunk_strategy)}</span></td>
        <td style="font-family: var(--font-mono); font-weight: 700; color: var(--accent-cyan);">${doc.chunk_count}</td>
        <td style="font-family: var(--font-mono); color: var(--text-muted); font-size: 11px;">${formatDate(doc.created_at)}</td>
        <td>
          <div style="display: flex; gap: 6px;">
            <button class="icon-btn btn-inspect-doc" data-id="${doc.id}" title="Inspect All Chunks">
              🔍 Inspect
            </button>
            <button class="icon-btn danger btn-delete-doc" data-id="${doc.id}" data-name="${escapeHtml(doc.filename)}" title="Delete Document & Vectors">
              🗑 Delete
            </button>
          </div>
        </td>
      </tr>
    `).join('');

    // Attach inspect & delete listeners
    document.querySelectorAll('.btn-inspect-doc').forEach(btn => {
      btn.addEventListener('click', () => openChunkInspectorModal(btn.dataset.id));
    });

    document.querySelectorAll('.btn-delete-doc').forEach(btn => {
      btn.addEventListener('click', () => deleteDocumentHandler(btn.dataset.id, btn.dataset.name));
    });

  } catch (err) {
    tableBody.innerHTML = `
      <tr>
        <td colspan="7" style="text-align: center; color: var(--accent-rose); padding: 24px;">
          Failed to load documents: ${err.message}
        </td>
      </tr>
    `;
  }
}

async function deleteDocumentHandler(documentId, filename) {
  if (!confirm(`Are you sure you want to delete "${filename}"?\nThis removes metadata from PostgreSQL and all vector chunks from Qdrant.`)) {
    return;
  }

  try {
    await api.deleteDocument(documentId);
    showToast(`Deleted ${filename}`, 'success');
    loadDocumentsList();
  } catch (err) {
    showToast(err.message || 'Failed to delete document', 'error');
  }
}

// Chunk Inspector Modal
async function openChunkInspectorModal(documentId) {
  const modal = document.getElementById('chunk-modal');
  const modalTitle = document.getElementById('modal-doc-title');
  const modalBody = document.getElementById('modal-chunk-list');

  if (!modal || !modalBody) return;

  modal.classList.add('active');
  modalBody.innerHTML = `<div style="text-align: center; padding: 32px; color: var(--text-muted);">Fetching chunks from database...</div>`;

  try {
    const { data } = await api.getDocument(documentId);
    if (modalTitle) {
      modalTitle.textContent = `Chunk Explorer: ${data.filename} (${data.chunk_count} chunks)`;
    }

    if (!data.chunks || data.chunks.length === 0) {
      modalBody.innerHTML = `<div style="text-align: center; padding: 32px; color: var(--text-muted);">No chunks found for this document.</div>`;
      return;
    }

    modalBody.innerHTML = data.chunks.map(c => `
      <div class="chunk-item">
        <div class="chunk-item-header">
          <span style="font-weight: 700; color: var(--accent-cyan);">Chunk Index #${c.chunk_index}</span>
          <span>Vector ID: ${c.vector_id}</span>
          <span>${c.char_count} chars</span>
        </div>
        <div class="chunk-text">${escapeHtml(c.text_preview)}</div>
      </div>
    `).join('');

  } catch (err) {
    modalBody.innerHTML = `<div style="color: var(--accent-rose); padding: 24px;">Failed to load chunks: ${err.message}</div>`;
  }
}

// ==========================================================================
// WORKSPACE 3: BOOKINGS MANAGER
// ==========================================================================
function initBookingsWorkspace() {
  const btnRefresh = document.getElementById('btn-refresh-bookings');
  if (btnRefresh) {
    btnRefresh.addEventListener('click', () => loadBookingsList());
  }
}

async function loadBookingsList() {
  const tableBody = document.getElementById('bookings-table-body');
  const countBadge = document.getElementById('nav-bookings-count');
  if (!tableBody) return;

  tableBody.innerHTML = `
    <tr>
      <td colspan="7" style="text-align: center; color: var(--text-muted); padding: 24px;">
        Loading interview bookings...
      </td>
    </tr>
  `;

  try {
    const { data } = await api.listBookings(0, 100);
    state.bookings = data.bookings || [];

    if (countBadge) {
      countBadge.textContent = state.bookings.length.toString();
    }

    if (state.bookings.length === 0) {
      tableBody.innerHTML = `
        <tr>
          <td colspan="7" style="text-align: center; color: var(--text-muted); padding: 32px;">
            No interview bookings recorded yet. Use the Chat Playground to book an interview!
          </td>
        </tr>
      `;
      return;
    }

    tableBody.innerHTML = state.bookings.map(b => `
      <tr>
        <td style="font-weight: 600;">${escapeHtml(b.name)}</td>
        <td style="font-family: var(--font-mono);">${escapeHtml(b.email)}</td>
        <td style="font-family: var(--font-mono); color: var(--accent-cyan); font-weight: 600;">${escapeHtml(b.booking_date)}</td>
        <td style="font-family: var(--font-mono); font-weight: 600;">${escapeHtml(b.booking_time)}</td>
        <td><span class="table-badge" style="background: rgba(16, 185, 129, 0.15); color: #10b981; border: 1px solid rgba(16, 185, 129, 0.3);">${b.status}</span></td>
        <td style="font-family: var(--font-mono); font-size: 11px; color: var(--text-muted);">${formatDate(b.created_at)}</td>
        <td>
          <button class="icon-btn danger btn-delete-booking" data-id="${b.id}" data-name="${escapeHtml(b.name)}" title="Cancel/Delete Booking">
            🗑 Cancel
          </button>
        </td>
      </tr>
    `).join('');

    document.querySelectorAll('.btn-delete-booking').forEach(btn => {
      btn.addEventListener('click', () => deleteBookingHandler(btn.dataset.id, btn.dataset.name));
    });

  } catch (err) {
    tableBody.innerHTML = `
      <tr>
        <td colspan="7" style="text-align: center; color: var(--accent-rose); padding: 24px;">
          Failed to load bookings: ${err.message}
        </td>
      </tr>
    `;
  }
}

async function deleteBookingHandler(bookingId, candidateName) {
  if (!confirm(`Cancel/Delete interview booking for "${candidateName}"?`)) {
    return;
  }

  try {
    await api.deleteBooking(bookingId);
    showToast(`Cancelled booking for ${candidateName}`, 'success');
    loadBookingsList();
  } catch (err) {
    showToast(err.message || 'Failed to delete booking', 'error');
  }
}

// ==========================================================================
// API CONFIG MODAL
// ==========================================================================
function initApiConfigModal() {
  const modal = document.getElementById('api-config-modal');
  const btnOpen = document.getElementById('btn-open-api-config');
  const btnClose = document.getElementById('btn-close-api-config');
  const btnSave = document.getElementById('btn-save-api-url');
  const inputUrl = document.getElementById('input-api-url');

  if (btnOpen && modal && inputUrl) {
    btnOpen.addEventListener('click', () => {
      inputUrl.value = api.getBaseUrl();
      modal.classList.add('active');
    });
  }

  if (btnClose && modal) {
    btnClose.addEventListener('click', () => {
      modal.classList.remove('active');
    });
  }

  if (btnSave && modal && inputUrl) {
    btnSave.addEventListener('click', () => {
      const newUrl = inputUrl.value.trim();
      if (newUrl) {
        api.setBaseUrl(newUrl);
        modal.classList.remove('active');
        checkSystemHealth();
        loadDocumentsList();
        loadBookingsList();
        showToast(`API URL updated to: ${newUrl}`, 'success');
      }
    });
  }

  // Close Chunk Modal Button
  const btnCloseChunkModal = document.getElementById('btn-close-chunk-modal');
  const chunkModal = document.getElementById('chunk-modal');
  if (btnCloseChunkModal && chunkModal) {
    btnCloseChunkModal.addEventListener('click', () => {
      chunkModal.classList.remove('active');
    });
  }
}

// Helper escape HTML
function escapeHtml(str) {
  if (!str) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}

// ==========================================================================
// BOOTSTRAP APPLICATION
// ==========================================================================
document.addEventListener('DOMContentLoaded', () => {
  initNavigation();
  initChatWorkspace();
  initIngestionWorkspace();
  initBookingsWorkspace();
  initApiConfigModal();

  // Initial Health Check & Data Load
  checkSystemHealth();
  loadDocumentsList();
  loadBookingsList();

  // Poll Health every 15s
  setInterval(checkSystemHealth, 15000);
});
