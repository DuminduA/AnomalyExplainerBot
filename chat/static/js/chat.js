let selectedPairId = null;

let warmupTimer = null;

// When a line stays selected for a second, start its word attributions on the server, so the first
// question about it does not wait for them. Selecting lines quickly starts nothing.
function scheduleWarmup(pairId) {
    clearTimeout(warmupTimer);
    warmupTimer = setTimeout(() => {
        if (selectedPairId !== pairId) return;
        fetch('/api/chat/warm-attribution/', {
            method: 'POST',
            headers: {'Content-Type': 'application/json', 'X-CSRFToken': getCSRFToken()},
            body: JSON.stringify({pair_id: pairId})
        }).catch(() => {});   // only a speed-up: the question computes the attributions itself if needed
    }, 1000);
}

function selectLine(block, pair, row, askQuestion) {
    if (chatBusy) return;   // the answer being loaded is about the selected line; keep it selected
    selectedPairId = pair.id;
    scheduleWarmup(pair.id);
    document.querySelectorAll('.line-row.selected').forEach(r => r.classList.remove('selected'));
    row.classList.add('selected');
    document.getElementById('selectedLineText').textContent = `Explaining: ${block.block_id} · ${pair.log}`;
    document.getElementById('selectedLine').hidden = false;
    if (askQuestion) {
        const input = document.getElementById('userInput');
        input.value = pair.pred === 1 ? 'Why is this line an anomaly?' : 'Why is this line normal?';
        input.focus();
    }
}

function clearSelectedLine() {
    selectedPairId = null;
    document.querySelectorAll('.line-row.selected').forEach(r => r.classList.remove('selected'));
    document.getElementById('selectedLine').hidden = true;
}

function addMessage(text, sender) {
    const chatMessages = document.getElementById('chatMessages');
    const messageDiv = document.createElement('div');
    messageDiv.classList.add('message', sender);

    const textSpan = document.createElement('span');
    textSpan.classList.add('text');
    // Bot answers are written in Markdown by GPT-4o; render them, sanitised, when the libraries are loaded
    if (sender === 'bot' && window.marked && window.DOMPurify) {
        textSpan.classList.add('md');
        textSpan.innerHTML = DOMPurify.sanitize(marked.parse(text));
    } else {
        textSpan.innerText = text;
    }

    messageDiv.appendChild(textSpan);
    chatMessages.appendChild(messageDiv);

    // Scroll to the bottom of the chat
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

let chatBusy = false;

// While an answer is loading: a "Thinking…" message with a spinner, and no second question until it arrives.
// The first answer about a line can take about 20 seconds (the word attributions are computed first).
function showThinking() {
    const chatMessages = document.getElementById('chatMessages');
    const messageDiv = document.createElement('div');
    messageDiv.classList.add('message', 'bot', 'thinking');
    const textSpan = document.createElement('span');
    textSpan.classList.add('text');
    const spinner = document.createElement('span');
    spinner.className = 'spinner sm';
    const label = document.createElement('span');
    label.textContent = 'Thinking…';
    textSpan.append(spinner, label);
    messageDiv.appendChild(textSpan);
    chatMessages.appendChild(messageDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    const slowTimer = setTimeout(() => {
        label.textContent = 'Still working… the first answer about a line can take about 20 seconds.';
    }, 8000);
    return () => { clearTimeout(slowTimer); messageDiv.remove(); };
}

function setChatBusy(busy) {
    chatBusy = busy;
    const blocks = document.getElementById('blocks');
    if (blocks) blocks.classList.toggle('locked', busy);
    document.getElementById('userInput').disabled = busy;
    const sendButton = document.getElementById('sendButton');
    if (sendButton) sendButton.disabled = busy;
}

async function sendMessage() {
    if (chatBusy) return;
    const userInput = document.getElementById('userInput');
    const userMessage = userInput.value;

    if (userMessage.trim() === '') return;

    // Add user message to chat
    addMessage(userMessage, 'user');

    // Clear input field
    userInput.value = '';

    setChatBusy(true);
    const hideThinking = showThinking();
    try {
        const botResponse = await getBotResponse(userMessage);
        hideThinking();
        // getBotResponse shows its own error message and returns nothing when the request fails
        if (botResponse !== undefined && botResponse !== null) addMessage(botResponse, 'bot');
    } finally {
        hideThinking();
        setChatBusy(false);
        userInput.focus();
    }
}

async function clearChat() {
    try {
        const response = await fetch('/api/chat/clear-chat/', {
            method: 'DELETE',
            headers: {
                'X-CSRFToken': getCSRFToken()
            }
        });

        const data = await response.json();
        document.getElementById('chatMessages').replaceChildren();
        return data.bot_message
    } catch (error) {
        console.error("Error deleting history:", error);
        addMessage("Sorry, an error occurred while processing your request.", 'bot');
    }
}

async function getBotResponse(message) {
    try {
        const response = await fetch('/api/chat/chat-with-gpt/', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'X-CSRFToken': getCSRFToken() },
            body: JSON.stringify({
                message: message,
                pair_id: selectedPairId
            })
        });

        const data = await response.json();
        console.log(data)
        return data.bot_message
    } catch (error) {
        console.error("Error fetching chatbot response:", error);
        addMessage("Sorry, an error occurred while processing your request.", 'bot');
    }
}

document.getElementById("userInput").addEventListener("keydown", function(event) {
    if (event.key === "Enter") {
        event.preventDefault();
        sendMessage();
    }
});