// Assistant conversationnel : panneau de discussion, envoi des questions à /api/chat.
// L'historique de la conversation reste dans l'onglet (sessionStorage) et n'est envoyé qu'au
// serveur du site, avec chaque question, pour que l'assistant comprenne les relances.
(function () {
  const launcher = document.getElementById('chatLauncher');
  const panel = document.getElementById('chatPanel');
  if (!launcher || !panel) return;

  const messagesEl = document.getElementById('chatMessages');
  const form = document.getElementById('chatForm');
  const input = document.getElementById('chatInput');
  const sendBtn = document.getElementById('chatSend');
  const suggestions = document.getElementById('chatSuggestions');
  const csrfToken = form.querySelector('input[name=csrfmiddlewaretoken]').value;
  const STORAGE_KEY = 'energy-chat-history';
  const WELCOME = "Bonjour ! Je réponds à vos questions sur la consommation électrique, les prévisions " +
    "(24 h, mois, années) et le fonctionnement du site, en expliquant chaque chiffre.";

  let history = [];
  try { history = JSON.parse(sessionStorage.getItem(STORAGE_KEY) || '[]'); } catch (e) { history = []; }
  if (!Array.isArray(history)) history = [];

  function save() {
    try { sessionStorage.setItem(STORAGE_KEY, JSON.stringify(history.slice(-20))); } catch (e) { /* stockage indisponible */ }
  }

  // Mise en forme minimale (gras, listes, retours à la ligne) appliquée APRÈS échappement du HTML :
  // le texte reçu ne peut jamais injecter de balise.
  function escapeHtml(s) {
    return s.replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
  }
  function format(text) {
    const lines = escapeHtml(text).replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>').split('\n');
    let html = '', inList = false;
    for (const line of lines) {
      const item = line.match(/^\s*[-•]\s+(.*)$/);
      if (item) {
        if (!inList) { html += '<ul>'; inList = true; }
        html += `<li>${item[1]}</li>`;
      } else {
        if (inList) { html += '</ul>'; inList = false; }
        if (line.trim()) html += `${line}<br>`;
      }
    }
    if (inList) html += '</ul>';
    return html.replace(/(<br>)+$/, '');
  }

  function addMessage(role, text, meta) {
    const div = document.createElement('div');
    div.className = `chat-msg ${role}`;
    if (role === 'user') div.textContent = text;
    else div.innerHTML = format(text);
    if (meta) {
      const m = document.createElement('div');
      m.className = 'chat-meta';
      m.innerHTML = meta.mode === 'ai'
        ? '<span class="badge ai">IA · Claude</span>calculé à partir des données du site'
        : '<span class="badge free">gratuit</span>réponse construite à partir des données du site';
      div.appendChild(m);
    }
    messagesEl.appendChild(div);
    messagesEl.scrollTop = messagesEl.scrollHeight;
    return div;
  }

  function renderAll() {
    messagesEl.innerHTML = '';
    addMessage('bot', WELCOME);
    for (const m of history) addMessage(m.role === 'user' ? 'user' : 'bot', m.content, m.meta);
    suggestions.hidden = history.length > 0;
  }

  function open() {
    panel.hidden = false;
    launcher.hidden = true;
    launcher.setAttribute('aria-expanded', 'true');
    messagesEl.scrollTop = messagesEl.scrollHeight;
    input.focus();
  }
  function close() {
    panel.hidden = true;
    launcher.hidden = false;
    launcher.setAttribute('aria-expanded', 'false');
    launcher.focus();
  }

  async function ask(question) {
    question = question.trim();
    if (!question || sendBtn.disabled) return;
    suggestions.hidden = true;
    addMessage('user', question);
    const typing = addMessage('bot', '');
    typing.innerHTML = '<span class="chat-typing" aria-label="L\'assistant rédige sa réponse"><span></span><span></span><span></span></span>';
    sendBtn.disabled = true;
    input.value = '';
    autosize();
    try {
      const resp = await fetch('/api/chat', {
        method: 'POST',
        headers: {'Content-Type': 'application/json', 'X-CSRFToken': csrfToken},
        body: JSON.stringify({
          question,
          history: history.map(m => ({role: m.role, content: m.content})).slice(-10),
        }),
      });
      const body = await resp.json().catch(() => ({}));
      typing.remove();
      if (!resp.ok) {
        addMessage('bot', body.error || "Désolé, l'assistant est momentanément indisponible.").classList.add('error');
        return;
      }
      history.push({role: 'user', content: question});
      history.push({role: 'assistant', content: body.answer, meta: {mode: body.mode}});
      save();
      addMessage('bot', body.answer, {mode: body.mode});
    } catch (e) {
      typing.remove();
      addMessage('bot', 'Connexion impossible. Vérifiez votre réseau et réessayez.').classList.add('error');
    } finally {
      sendBtn.disabled = false;
      input.focus();
    }
  }

  function autosize() {
    input.style.height = 'auto';
    input.style.height = Math.min(input.scrollHeight, 120) + 'px';
  }

  launcher.addEventListener('click', open);
  document.getElementById('chatClose').addEventListener('click', close);
  document.getElementById('chatReset').addEventListener('click', () => {
    history = [];
    save();
    renderAll();
    input.focus();
  });
  panel.addEventListener('keydown', e => { if (e.key === 'Escape') close(); });
  form.addEventListener('submit', e => { e.preventDefault(); ask(input.value); });
  input.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); ask(input.value); }
  });
  input.addEventListener('input', autosize);
  suggestions.addEventListener('click', e => {
    if (e.target.classList.contains('chat-chip')) ask(e.target.textContent);
  });

  renderAll();
})();
