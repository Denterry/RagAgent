/* ── RAG Agent UI — vanilla JS ────────────────────────────────────────────── */

const BADGE_CLASSES = {
  answerable:       "badge-answerable",
  not_in_document:  "badge-not_in_document",
  false_premise:    "badge-false_premise",
  prompt_injection: "badge-prompt_injection",
  ambiguous:        "badge-ambiguous",
};

const BADGE_LABELS = {
  answerable:       "Ответ найден",
  not_in_document:  "Нет в документе",
  false_premise:    "Ложная предпосылка",
  prompt_injection: "Prompt Injection",
  ambiguous:        "Неоднозначно",
};

// Allow Enter (without Shift) to submit
document.addEventListener("DOMContentLoaded", () => {
  const ta = document.getElementById("question-input");
  ta.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      askQuestion();
    }
  });
});

function setQuestion(el) {
  document.getElementById("question-input").value = el.textContent.trim();
  document.getElementById("question-input").focus();
}

async function askQuestion() {
  const question = document.getElementById("question-input").value.trim();
  if (!question) return;

  const debug = document.getElementById("debug-toggle").checked;
  setLoading(true);
  hideResults();

  try {
    const resp = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, debug }),
    });

    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ detail: resp.statusText }));
      showError(err.detail || "Ошибка сервера");
      return;
    }

    const data = await resp.json();
    showAnswer(data, debug);

  } catch (e) {
    showError("Сетевая ошибка: " + e.message);
  } finally {
    setLoading(false);
  }
}

function showAnswer(data, debug) {
  const section = document.getElementById("answer-section");
  const textEl  = document.getElementById("answer-text");
  const badge   = document.getElementById("question-type-badge");

  textEl.textContent = data.answer || "(пустой ответ)";

  const qtype = data.question_type || "answerable";
  badge.className = "badge " + (BADGE_CLASSES[qtype] || "");
  badge.textContent = BADGE_LABELS[qtype] || qtype;

  section.classList.remove("hidden");

  if (debug && data.retrieved_chunks && data.retrieved_chunks.length > 0) {
    showDebug(data.retrieved_chunks);
  }
}

function showDebug(chunks) {
  const section = document.getElementById("debug-section");
  const content = document.getElementById("debug-content");

  content.innerHTML = chunks.map((c, i) => `
    <div class="chunk-card">
      <div class="chunk-meta">
        <span>#${i + 1} ${c.chunk_id}</span>
        <span>стр. ${c.page_start}–${c.page_end}</span>
        <span>dense: ${c.dense_score.toFixed(3)}</span>
        <span>lexical: ${c.lexical_score.toFixed(3)}</span>
        <span>final: ${c.final_score.toFixed(3)}</span>
      </div>
      <div class="chunk-text">${escapeHtml(c.text.slice(0, 400))}${c.text.length > 400 ? "…" : ""}</div>
    </div>
  `).join("");

  section.classList.remove("hidden");
}

function showError(msg) {
  const el = document.getElementById("error-block");
  el.textContent = "Ошибка: " + msg;
  el.classList.remove("hidden");
}

function hideResults() {
  document.getElementById("answer-section").classList.add("hidden");
  document.getElementById("debug-section").classList.add("hidden");
  document.getElementById("error-block").classList.add("hidden");
}

function setLoading(on) {
  const btn = document.getElementById("ask-btn");
  const spinner = document.getElementById("loading");
  btn.disabled = on;
  spinner.classList.toggle("hidden", !on);
}

function escapeHtml(s) {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}
