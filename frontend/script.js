const byId = id => document.getElementById(id);
const zone = byId('upload-zone');
const input = byId('file-input');
const question = byId('query-input');
const button = byId('analyze-btn');
const preview = byId('image-preview');
const results = byId('results-state');
const statusText = byId('status-text');
const errorText = byId('error');
let selected;

function resetResults() {
    results.classList.add('hidden');
    errorText.textContent = '';
    statusText.textContent = 'Standby';
}

function select(file) {
    if (!file || button.disabled) return;
    resetResults();
    if (selected) URL.revokeObjectURL(preview.src);
    selected = null;
    preview.style.display = 'none';
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type) ||
        file.size > 10 * 1024 * 1024) {
        errorText.textContent = 'Choose a JPEG, PNG or WebP up to 10 MiB.';
        return;
    }
    selected = file;
    preview.src = URL.createObjectURL(file);
    preview.style.display = 'block';
}

document.querySelector('.file-label').onkeydown = event => {
    if (['Enter', ' '].includes(event.key)) {
        event.preventDefault();
        input.click();
    }
};
input.onchange = () => {
    select(input.files[0]);
    input.value = '';
};
question.oninput = resetResults;
zone.ondragover = event => {
    event.preventDefault();
    zone.classList.add('dragover');
};
zone.ondragleave = () => zone.classList.remove('dragover');
zone.ondrop = event => {
    event.preventDefault();
    zone.ondragleave();
    select(event.dataTransfer.files[0]);
};

const percent = value => Math.round(value * 100) + '%';

function showResult(data) {
    byId('ai-answer').textContent = data.answer;
    byId('confidence-val').textContent = percent(data.confidence);
    byId('confidence-bar').style.width = percent(data.confidence);
    byId('object-count').textContent = data.detected_objects?.length ?? '—';
    byId('model').textContent = data.model;
    byId('inference-time').textContent = data.inference_time_ms + ' ms';
    const objects = data.detected_objects;
    byId('objects').textContent = objects === null ? 'Object detection unavailable.' :
        objects.length ? objects.map(o => o.label + ' ' + percent(o.confidence)).join(' · ') :
        'No objects detected.';
    const overlay = byId('overlay');
    overlay.hidden = !data.annotated_image;
    if (data.annotated_image) overlay.src = data.annotated_image;
    results.classList.remove('hidden');
    statusText.textContent = 'Complete';
}

button.onclick = async () => {
    resetResults();
    if (!selected || !question.value.trim()) {
        errorText.textContent = 'Choose an image and enter a question.';
        return;
    }
    button.disabled = input.disabled = question.disabled = true;
    statusText.textContent = 'Analyzing';
    byId('loading-state').classList.remove('hidden');
    try {
        const body = new FormData();
        body.append('image', selected);
        body.append('question', question.value.trim());
        const response = await fetch('/api/analyze', {method: 'POST', body});
        const data = await response.json();
        if (!response.ok) {
            throw new Error(typeof data.detail === 'string' ? data.detail : 'Check your image and question.');
        }
        showResult(data);
        await loadHistory();
    } catch (error) {
        statusText.textContent = 'Failed';
        errorText.textContent = error.message;
    } finally {
        button.disabled = input.disabled = question.disabled = false;
        byId('loading-state').classList.add('hidden');
    }
};

async function loadHistory() {
    const list = byId('history-list');
    try {
        const response = await fetch('/api/history?limit=10', {cache: 'no-store'});
        if (!response.ok) throw new Error();
        const items = await response.json();
        list.replaceChildren();
        if (!items.length) list.textContent = 'Your questions and answers will appear here.';
        for (const item of items) {
            const row = document.createElement('article');
            row.className = 'history-item';
            const lines = {
                header: new Date(item.timestamp).toLocaleString(),
                q: item.question,
                a: item.answer,
                meta: item.model + ' · Token score ' + percent(item.confidence)
            };
            for (const [key, value] of Object.entries(lines)) {
                const line = document.createElement('div');
                line.className = 'history-' + key;
                line.textContent = value;
                row.appendChild(line);
            }
            list.appendChild(row);
        }
    } catch {
        list.textContent = 'History unavailable.';
    }
}
loadHistory();
