
const API_BASE = "http://127.0.0.1:8000";

// HTML Elements
const uploadBtn = document.getElementById("uploadBtn");
const sendBtn = document.getElementById("sendBtn");
const fileInput = document.getElementById("fileInput");
const documentList = document.getElementById("documentList");
const statusText = document.getElementById("status");
const chatBox = document.getElementById("chatBox");
const questionInput = document.getElementById("question");

// Initialize
window.onload = function () {
    checkBackend();
    loadDocuments();
};

// ==========================
// Backend Health Check
// ==========================
async function checkBackend() {

    try {

        const response = await fetch(`${API_BASE}/api/health`);

        if (!response.ok) throw new Error();

        const data = await response.json();

        statusText.innerHTML =
            `🟢 Online<br>Documents: ${data.cached_docs_count}`;

    } catch {

        statusText.innerHTML = "🔴 Offline";

    }

}

// ==========================
// Upload Document
// ==========================
uploadBtn.addEventListener("click", uploadDocument);

async function uploadDocument() {

    if (fileInput.files.length === 0) {

        alert("Please choose a file.");

        return;
    }

    const formData = new FormData();

    formData.append("file", fileInput.files[0]);

    uploadBtn.disabled = true;
    uploadBtn.textContent = "Uploading...";

    try {

        const response = await fetch(`${API_BASE}/api/docs/add`, {

            method: "POST",

            body: formData

        });

        const data = await response.json();

        if (!response.ok) {

            throw new Error(data.detail);

        }

        alert(data.message);

        fileInput.value = "";

        loadDocuments();

        checkBackend();

    } catch (err) {

        alert(err.message);

    }

    uploadBtn.disabled = false;
    uploadBtn.textContent = "Upload";

}

// ==========================
// Load Documents
// ==========================
async function loadDocuments() {

    documentList.innerHTML = "";

    try {

        const response = await fetch(`${API_BASE}/api/docs/list`);

        const data = await response.json();

        if (data.total_count === 0) {

            documentList.innerHTML = "<p>No documents.</p>";

            return;
        }

        data.documents.forEach(doc => {

            const item = document.createElement("div");

            item.className = "document";

            item.innerHTML = `

                <div class="document-name">

                    ${doc.doc_name}

                </div>

                <button class="delete-btn">

                    Delete

                </button>

            `;

            item.querySelector("button").onclick = () => {

                deleteDocument(doc.doc_name);

            };

            documentList.appendChild(item);

        });

    } catch (err) {

        console.error(err);

    }

}

// ==========================
// Delete Document
// ==========================
async function deleteDocument(docName) {

    if (!confirm(`Delete ${docName}?`)) return;

    try {

        const response = await fetch(

            `${API_BASE}/api/docs/delete/${encodeURIComponent(docName)}`,

            {

                method: "DELETE"

            }

        );

        const data = await response.json();

        if (!response.ok) {

            throw new Error(data.detail);

        }

        alert(data.message);

        loadDocuments();

        checkBackend();

    }

    catch (err) {

        alert(err.message);

    }

}

// ==========================
// Add Chat Bubble
// ==========================
function addMessage(text, sender) {

    const div = document.createElement("div");

    div.className = `message ${sender}`;

    div.textContent = text;

    chatBox.appendChild(div);

    chatBox.scrollTop = chatBox.scrollHeight;

    return div;

}

// ==========================
// Send Question
// ==========================
sendBtn.addEventListener("click", sendQuestion);

questionInput.addEventListener("keydown", function (event) {

    if (event.key === "Enter" && !event.shiftKey) {

        event.preventDefault();

        sendQuestion();

    }

});

async function sendQuestion() {

    const question = questionInput.value.trim();

    if (question === "") return;

    addMessage(question, "user");

    questionInput.value = "";

    const aiMessage = addMessage("", "ai");

    sendBtn.disabled = true;
    sendBtn.textContent = "Thinking...";

    try {

        const response = await fetch(

            `${API_BASE}/api/chat/stream`,

            {

                method: "POST",

                headers: {

                    "Content-Type": "application/json"

                },

                body: JSON.stringify({

                    prompt: question

                })

            }

        );

        if (!response.ok) {

            throw new Error("Failed to connect.");

        }

        const reader = response.body.getReader();

        const decoder = new TextDecoder();

        while (true) {

            const { done, value } = await reader.read();

            if (done) break;

            const chunk = decoder.decode(value);

            aiMessage.textContent += chunk;

            chatBox.scrollTop = chatBox.scrollHeight;

        }

    }

    catch (err) {

        aiMessage.textContent = "Error: " + err.message;

    }

    sendBtn.disabled = false;
    sendBtn.textContent = "Send";

}