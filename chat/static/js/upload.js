let uploadedLines = [];
let uploadedFileName = 'NO_FILE_NAME';

// Block reports are written in Markdown by the language model (e.g. the log snippet as a code block).
// Render them like the chat answers, sanitised; single line breaks are kept. Plain text if the libraries are missing.
function renderMarkdown(target, text) {
    if (window.marked && window.DOMPurify) {
        target.classList.add('md');
        target.innerHTML = DOMPurify.sanitize(marked.parse(text, { breaks: true }));
    } else {
        target.textContent = text;
    }
}

function getCSRFToken() {
    const cookie = document.cookie.split(';').map(c => c.trim()).find(c => c.startsWith('csrftoken='));
    return cookie ? cookie.substring('csrftoken='.length) : null;
}

// Read the file into a list of log lines: one line per row (first column of a CSV, header 'log' skipped)
document.getElementById('logFileInput').addEventListener('change', function (event) {
    const file = event.target.files[0];
    if (!file) return;
    uploadedFileName = file.name;

    const reader = new FileReader();
    reader.onload = function (e) {
        const isCsv = file.name.toLowerCase().endsWith('.csv');
        let rows = e.target.result.split(/\r?\n/).map(r => r.trim()).filter(r => r.length > 0);
        if (isCsv) {
            if (rows.length && rows[0].toLowerCase() === 'log') rows = rows.slice(1);
            rows = rows.map(r => r.split(',')[0].trim());
        }
        uploadedLines = rows;
        document.getElementById('fileName').textContent = `${file.name} (${rows.length} lines)`;
        document.getElementById('filterAnomaliesButton').disabled = rows.length === 0;
    };
    reader.readAsText(file);
});

document.getElementById('filterAnomaliesButton').addEventListener('click', async function () {
    const button = this;
    button.disabled = true;
    document.getElementById('spinner').hidden = false;
    try {
        const response = await fetch('/api/uploader/find_anomalies/', {
            method: 'POST',
            headers: {'Content-Type': 'application/json', 'X-CSRFToken': getCSRFToken()},
            body: JSON.stringify({message: 'Show anomalies', log_data: uploadedLines, file: uploadedFileName})
        });
        if (response.status >= 500) throw new Error(`Server responded with ${response.status}`);
        const data = await response.json();
        if (data.blocks) {
            document.getElementById('chatMessages').replaceChildren();
            clearSelectedLine();
            renderResults(data);
        }
        addMessage(data.message, 'bot');
    } catch (error) {
        console.error('Error analysing the file:', error);
        addMessage('❌ An error occurred while analyzing the data. Please try again.', 'bot');
    } finally {
        document.getElementById('spinner').hidden = true;
        button.disabled = uploadedLines.length === 0;
    }
});

function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
}

function metric(label, value, extraClass) {
    const box = el('div', 'metric' + (extraClass ? ' ' + extraClass : ''));
    box.appendChild(el('div', 'label', label));
    box.appendChild(el('div', 'value', String(value)));
    return box;
}

function renderResults(data) {
    document.getElementById('emptyResults').hidden = true;

    const s = data.summary;
    const summary = document.getElementById('summary');
    summary.replaceChildren(
        metric('Lines', s.lines),
        metric('Blocks', s.blocks),
        metric('Anomalous blocks', s.anomalous_blocks, s.anomalous_blocks ? 'danger' : ''),
        metric('Not classified', s.not_classified)
    );
    summary.hidden = false;

    const container = document.getElementById('blocks');
    container.replaceChildren(...data.blocks.map(renderBlock));

    const nc = document.getElementById('notClassified');
    nc.replaceChildren();
    if (data.not_classified.length) {
        const box = el('div', 'block');
        box.appendChild(el('div', 'block-head')).appendChild(el('span', '', 'Not classified (no block ID)'));
        data.not_classified.forEach(item => {
            const row = el('div', 'line-row');
            row.appendChild(el('span', 'msg', item.line));
            box.appendChild(row);
        });
        nc.appendChild(box);
    }
    nc.hidden = data.not_classified.length === 0;
}

function renderBlock(block) {
    const card = el('div', 'block' + (block.anomalous ? ' anomaly' : ''));
    const head = el('div', 'block-head');
    head.appendChild(el('span', 'block-id', block.block_id));
    head.appendChild(el('span', 'badge ' + (block.anomalous ? 'anomaly' : 'normal'),
        `${block.anomalous ? 'Anomaly' : 'Normal'} ${block.max_prob.toFixed(2)}`));
    card.appendChild(head);
    card.appendChild(el('div', 'block-meta', `${block.n_lines} lines, ${block.pairs.length} distinct messages`));

    block.pairs.forEach(pair => {
        const row = el('div', 'line-row');
        row.dataset.pairId = pair.id;
        const msg = el('span', 'msg', pair.log);
        msg.title = pair.log;
        row.appendChild(msg);
        row.appendChild(el('span', 'p', `${pair.n_lines}x · p=${pair.prob.toFixed(3)}`));
        const actions = el('span', 'row-actions');
        const bert = el('button', 'btn small', 'BertViz');
        bert.title = 'Attention views for this line';
        bert.addEventListener('click', e => { e.stopPropagation(); openVisualization('bert-visualization', pair.id); });
        const captum = el('button', 'btn small', 'Captum');
        captum.title = 'Word attributions for this line (slow the first time)';
        captum.addEventListener('click', e => { e.stopPropagation(); openVisualization('captum-visualization', pair.id); });
        const explain = el('button', 'btn small primary', 'Explain');
        explain.title = 'Ask the chatbot about this line';
        explain.addEventListener('click', e => { e.stopPropagation(); selectLine(block, pair, row, true); });
        actions.append(bert, captum, explain);
        row.appendChild(actions);
        row.title = 'Click to select this line';
        row.addEventListener('click', () => selectLine(block, pair, row, false));
        card.appendChild(row);
    });

    if (block.explanation) {
        const details = el('details');
        details.appendChild(el('summary', '', 'Show explanation'));
        const report = el('div', 'explanation');
        renderMarkdown(report, block.explanation);
        details.appendChild(report);
        card.appendChild(details);
    }

    return card;
}
