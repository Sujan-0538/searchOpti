// ── DOM Elements ──────────────────────────────────────────
const queryInput = document.getElementById('query-input');
const searchBtn = document.getElementById('search-btn');
const chatArea = document.getElementById('chat-area');
const messages = document.getElementById('messages');
const welcomeScreen = document.getElementById('welcome-screen');
const fileUpload = document.getElementById('file-upload');
const docList = document.getElementById('doc-list');
const uploadStatus = document.getElementById('upload-status');

// Pipeline node mapping
const PIPE_MAP = {
    'QueryDecomposer': 'pipe-decomposer',
    'RetrieverAgent': 'pipe-retriever',
    'RelevanceEvaluator': 'pipe-evaluator',
    'AnswerSynthesizer': 'pipe-synthesizer',
    'VerifierAgent': 'pipe-verifier'
};

const PIPE_ORDER = ['pipe-decomposer', 'pipe-retriever', 'pipe-evaluator', 'pipe-synthesizer', 'pipe-verifier'];

// ── Init ──────────────────────────────────────────────────
loadDocuments();

queryInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); doSearch(); }
});
searchBtn.addEventListener('click', doSearch);
fileUpload.addEventListener('change', doUpload);

function fillQuery(text) {
    queryInput.value = text;
    queryInput.focus();
}

// ── Search ────────────────────────────────────────────────
async function doSearch() {
    const query = queryInput.value.trim();
    if (!query) return;

    welcomeScreen.style.display = 'none';
    queryInput.disabled = true;
    searchBtn.disabled = true;
    resetPipeline();
    addMessage('user', query);

    try {
        const res = await fetch('/api/search', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ query })
        });

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split('\n');
            buffer = lines.pop();

            for (const line of lines) {
                if (!line.trim()) continue;
                try {
                    handleEvent(JSON.parse(line));
                } catch (e) {
                    console.error('Parse error:', e, line);
                }
            }
        }
    } catch (err) {
        console.error(err);
        addMessage('error', 'System', 'Network error. Is the server running?');
    } finally {
        queryInput.disabled = false;
        searchBtn.disabled = false;
        queryInput.value = '';
        queryInput.focus();
    }
}

// ── Stream Event Handler ──────────────────────────────────
function handleEvent(ev) {
    switch (ev.type) {
        case 'step':
            setPipelineActive(ev.agent);
            addMessage('step', ev.agent, ev.message);
            break;
        case 'result':
            setPipelineDone(ev.agent);
            addMessage('result', ev.agent, ev.message);
            break;
        case 'error':
            addMessage('error', ev.agent, ev.message);
            break;
        case 'answer':
            setPipelineDone(ev.agent);
            addAnswerMessage(ev.message, ev.data);
            break;
        case 'done':
            break;
    }
}

// ── Pipeline Visualization ────────────────────────────────
function resetPipeline() {
    PIPE_ORDER.forEach(id => {
        const el = document.getElementById(id);
        if (el) el.className = 'pipe-node';
    });
    document.querySelectorAll('.pipe-line').forEach(l => l.classList.remove('done'));
}

function setPipelineActive(agent) {
    const id = PIPE_MAP[agent];
    if (!id) return;
    const el = document.getElementById(id);
    if (el) { el.classList.remove('done'); el.classList.add('active'); }
}

function setPipelineDone(agent) {
    const id = PIPE_MAP[agent];
    if (!id) return;
    const el = document.getElementById(id);
    if (el) { el.classList.remove('active'); el.classList.add('done'); }

    // Also mark connecting line
    const idx = PIPE_ORDER.indexOf(id);
    if (idx >= 0) {
        const lines = document.querySelectorAll('.pipe-line');
        if (idx < lines.length) lines[idx].classList.add('done');
    }
}

// ── Message Rendering ─────────────────────────────────────
function addMessage(type, agentOrQuery, text) {
    const el = document.createElement('div');

    if (type === 'user') {
        el.className = 'msg msg-user';
        el.innerHTML = `<div class="msg-text">${escapeHtml(agentOrQuery)}</div>`;
    } else if (type === 'step') {
        el.className = 'msg msg-agent-step';
        el.innerHTML = `
            <div class="msg-label">${agentOrQuery}</div>
            <div class="msg-text">${escapeHtml(text)}</div>
        `;
    } else if (type === 'result') {
        el.className = 'msg msg-agent-result';
        el.innerHTML = `
            <div class="msg-label">${agentOrQuery}</div>
            <div class="msg-text">${escapeHtml(text)}</div>
        `;
    } else if (type === 'error') {
        el.className = 'msg msg-agent-error';
        el.innerHTML = `
            <div class="msg-label">${agentOrQuery}</div>
            <div class="msg-text">${escapeHtml(text)}</div>
        `;
    }

    messages.appendChild(el);
    chatArea.scrollTop = chatArea.scrollHeight;
}

function addAnswerMessage(answer, data) {
    const el = document.createElement('div');
    el.className = 'msg msg-answer';

    const sources = (data?.sources || []).map(s => `<span>${escapeHtml(s)}</span>`).join('');
    const v = data?.verification || {};
    const grounded = v.is_grounded;
    const confidence = v.confidence != null ? Math.round(v.confidence * 100) : null;

    let badgeHtml = '';
    if (grounded === true) {
        badgeHtml = `<span class="badge badge-green">✓ Grounded</span>`;
    } else if (grounded === false) {
        badgeHtml = `<span class="badge badge-red">✗ Not Grounded</span>`;
    }
    if (confidence != null) {
        const cls = confidence >= 80 ? 'badge-green' : confidence >= 50 ? 'badge-amber' : 'badge-red';
        badgeHtml += `<span class="badge ${cls}">${confidence}% confidence</span>`;
    }

    el.innerHTML = `
        <div class="msg-label">Final Answer</div>
        <div class="msg-text">${formatAnswer(answer)}</div>
        ${sources ? `<div class="msg-sources">Sources: ${sources}</div>` : ''}
        ${badgeHtml ? `<div class="msg-verification">${badgeHtml}</div>` : ''}
    `;

    messages.appendChild(el);
    chatArea.scrollTop = chatArea.scrollHeight;
}

// ── File Upload ───────────────────────────────────────────
async function doUpload(e) {
    const file = e.target.files[0];
    if (!file) return;

    showUploadStatus(`Uploading ${file.name}...`, 'info');

    const formData = new FormData();
    formData.append('file', file);

    try {
        const res = await fetch('/api/upload', { method: 'POST', body: formData });
        const data = await res.json();
        if (res.ok) {
            showUploadStatus(data.message, 'success');
            loadDocuments();
        } else {
            showUploadStatus(`Error: ${data.error}`, 'error');
        }
    } catch (err) {
        showUploadStatus('Upload failed.', 'error');
    }
    fileUpload.value = '';
}

function showUploadStatus(msg, type) {
    uploadStatus.textContent = msg;
    uploadStatus.className = `upload-status ${type}`;
    setTimeout(() => { uploadStatus.className = 'upload-status hidden'; }, 4000);
}

// ── Document List ─────────────────────────────────────────
async function loadDocuments() {
    try {
        const res = await fetch('/api/documents');
        const data = await res.json();
        if (data.documents.length === 0) {
            docList.innerHTML = '<div class="doc-empty">No documents indexed</div>';
        } else {
            docList.innerHTML = data.documents.map(d =>
                `<div class="doc-item">
                    <span class="doc-name">${escapeHtml(d)}</span>
                    <button class="doc-delete-btn" onclick="doDelete('${escapeHtml(d)}')" title="Delete">✕</button>
                </div>`
            ).join('');
        }
    } catch (e) {
        docList.innerHTML = '<div class="doc-empty">Could not load</div>';
    }
}

// ── File Deletion ─────────────────────────────────────────
async function doDelete(filename) {
    if (!confirm(`Delete "${filename}" and rebuild index?`)) return;

    showUploadStatus(`Deleting ${filename}...`, 'info');

    try {
        const res = await fetch('/api/delete', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ filename })
        });
        const data = await res.json();
        if (res.ok) {
            showUploadStatus(data.message, 'success');
            loadDocuments();
        } else {
            showUploadStatus(`Error: ${data.error}`, 'error');
        }
    } catch (err) {
        showUploadStatus('Delete failed.', 'error');
    }
}

// ── Helpers ───────────────────────────────────────────────
function escapeHtml(text) {
    const d = document.createElement('div');
    d.textContent = text;
    return d.innerHTML;
}

function formatAnswer(text) {
    return escapeHtml(text).replace(/\n/g, '<br>');
}
