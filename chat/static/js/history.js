// Earlier analyses: list the user's saved conversations and reopen one with its results and messages.

function conversationLabel(c) {
    const date = c.date ? c.date.replace('T', ' ') : '';
    const counts = (c.blocks !== null && c.blocks !== undefined) ? ` · ${c.anomalous_blocks} of ${c.blocks} anomalous` : '';
    return `${c.file_name} · ${date}${counts}`;
}

async function loadConversations() {
    const select = document.getElementById('conversationSelect');
    if (!select) return;
    try {
        const response = await fetch('/api/chat/conversations/');
        if (!response.ok) throw new Error(`Server responded with ${response.status}`);
        const data = await response.json();
        const placeholder = new Option('Earlier analyses', '', true, true);
        placeholder.disabled = true;
        select.replaceChildren(placeholder, ...data.conversations.map(c => new Option(conversationLabel(c), c.id)));
        select.hidden = data.conversations.length === 0;
    } catch (error) {
        console.error('Error loading earlier analyses:', error);
        select.hidden = true;
    }
}

async function resumeConversation(id) {
    try {
        const response = await fetch('/api/chat/resume/', {
            method: 'POST',
            headers: {'Content-Type': 'application/json', 'X-CSRFToken': getCSRFToken()},
            body: JSON.stringify({id: id})
        });
        const data = await response.json();
        if (!response.ok) {
            addMessage(`❌ ${data.message || 'The analysis could not be opened.'}`, 'bot');
            return;
        }
        clearSelectedLine();
        renderResults(data.results);
        document.getElementById('chatMessages').replaceChildren();
        data.display.forEach(m => addMessage(m.text, m.sender));
        document.getElementById('fileName').textContent = data.file_name || 'Earlier analysis';
    } catch (error) {
        console.error('Error opening the analysis:', error);
        addMessage('❌ The analysis could not be opened. Please try again.', 'bot');
    }
}

document.getElementById('conversationSelect').addEventListener('change', function () {
    if (this.value) resumeConversation(this.value);
});

loadConversations();
