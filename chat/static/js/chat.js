let selectedPairId = null;

function selectLine(block, pair, row, askQuestion) {
    selectedPairId = pair.id;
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

function sendMessage() {
    const userInput = document.getElementById('userInput');
    const userMessage = userInput.value;

    if (userMessage.trim() === '') return;

    // Add user message to chat
    addMessage(userMessage, 'user');

    // Clear input field
    userInput.value = '';

    setTimeout(async () => {
        const botResponse = await getBotResponse(userMessage);
        addMessage(botResponse, 'bot');
    }, 500);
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