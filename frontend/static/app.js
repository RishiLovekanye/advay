const API_BASE = window.ADVAY_API_BASE || "";
(() => {
  const SESSION_STORE_KEY = "advay_chat_sessions_v2";

  const state = {
    activeSessionId: null,
    activeOwnerToken: null,
    sessions: loadStoredSessions(),
    researchToken: "",
    researchModels: {},
    sending: false,
  };

  const DEFAULT_SPECS = {
    acuity: [
      { name: "gender", dtype: "categorical", unit: null, physical_bounds: null, provenance: "mimic_iv_ed.edstays.gender" },
      { name: "temperature", dtype: "numeric", unit: "F", physical_bounds: [80, 112], provenance: "mimic_iv_ed.triage.temperature" },
      { name: "heartrate", dtype: "numeric", unit: "bpm", physical_bounds: [20, 260], provenance: "mimic_iv_ed.triage.heartrate" },
      { name: "resprate", dtype: "numeric", unit: "breaths/min", physical_bounds: [4, 60], provenance: "mimic_iv_ed.triage.resprate" },
      { name: "o2sat", dtype: "numeric", unit: "%", physical_bounds: [50, 100], provenance: "mimic_iv_ed.triage.o2sat" },
      { name: "sbp", dtype: "numeric", unit: "mmHg", physical_bounds: [40, 280], provenance: "mimic_iv_ed.triage.sbp" },
      { name: "dbp", dtype: "numeric", unit: "mmHg", physical_bounds: [20, 200], provenance: "mimic_iv_ed.triage.dbp" },
      { name: "pain", dtype: "numeric", unit: "0-10", physical_bounds: [0, 10], provenance: "mimic_iv_ed.triage.pain" },
      { name: "chiefcomplaint", dtype: "categorical", unit: null, physical_bounds: null, provenance: "mimic_iv_ed.triage.chiefcomplaint" },
    ],
    deterioration: [
      { name: "gender", dtype: "categorical", unit: null, physical_bounds: null, provenance: "mimic_iv_ed.edstays.gender" },
      { name: "temperature", dtype: "numeric", unit: "F", physical_bounds: [80, 112], provenance: "mimic_iv_ed.triage.temperature" },
      { name: "heartrate", dtype: "numeric", unit: "bpm", physical_bounds: [20, 260], provenance: "mimic_iv_ed.triage.heartrate" },
      { name: "resprate", dtype: "numeric", unit: "breaths/min", physical_bounds: [4, 60], provenance: "mimic_iv_ed.triage.resprate" },
      { name: "o2sat", dtype: "numeric", unit: "%", physical_bounds: [50, 100], provenance: "mimic_iv_ed.triage.o2sat" },
      { name: "sbp", dtype: "numeric", unit: "mmHg", physical_bounds: [40, 280], provenance: "mimic_iv_ed.triage.sbp" },
      { name: "dbp", dtype: "numeric", unit: "mmHg", physical_bounds: [20, 200], provenance: "mimic_iv_ed.triage.dbp" },
      { name: "pain", dtype: "numeric", unit: "0-10", physical_bounds: [0, 10], provenance: "mimic_iv_ed.triage.pain" },
      { name: "chiefcomplaint", dtype: "categorical", unit: null, physical_bounds: null, provenance: "mimic_iv_ed.triage.chiefcomplaint" },
    ],
  };

  const PRESETS = {
    "acuity-high": { gender: "M", temperature: 102.4, heartrate: 128, resprate: 28, o2sat: 89, sbp: 88, dbp: 54, pain: 9, chiefcomplaint: "Chest pain" },
    "acuity-low": { gender: "F", temperature: 98.4, heartrate: 74, resprate: 16, o2sat: 99, sbp: 122, dbp: 76, pain: 2, chiefcomplaint: "Sore throat" },
    "det-elevated": { gender: "M", temperature: 101.8, heartrate: 124, resprate: 26, o2sat: 90, sbp: 92, dbp: 58, pain: 8, chiefcomplaint: "Dyspnea" },
    "det-stable": { gender: "F", temperature: 98.6, heartrate: 76, resprate: 16, o2sat: 99, sbp: 118, dbp: 74, pain: 1, chiefcomplaint: "Sprain" },
  };

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function clearNode(node) {
    while (node && node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function loadStoredSessions() {
    try {
      const raw = localStorage.getItem(SESSION_STORE_KEY);
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  function saveStoredSessions() {
    try {
      localStorage.setItem(SESSION_STORE_KEY, JSON.stringify(state.sessions.slice(0, 30)));
    } catch {
      // Ignore storage quota errors cleanly
    }
  }

  function switchView(viewName) {
    for (const btn of document.querySelectorAll(".nav-item")) {
      const active = btn.dataset.view === viewName;
      btn.classList.toggle("is-active", active);
      if (active) {
        btn.setAttribute("aria-current", "page");
      } else {
        btn.removeAttribute("aria-current");
      }
    }
    for (const panel of document.querySelectorAll(".view-panel")) {
      panel.hidden = panel.id !== `view-${viewName}`;
    }
    if (viewName === "history") {
      renderHistoryList();
    }
  }

  async function refreshServiceHealth() {
    const pill = document.getElementById("engine-status");
    const llmNote = document.getElementById("llm-mode-note");
    const regBox = document.getElementById("live-model-registry");
    try {
      const resp = await fetch(API_BASE + "/api/v1/health");
      const data = await resp.json();
      pill.textContent = "Service online · v2.0";
      pill.classList.add("is-ok");
      llmNote.textContent = data.llm_provider_configured
        ? `Hosted LLM connected (${data.llm_provider})`
        : "Deterministic mode (no LLM API key set)";

      if (regBox) {
        clearNode(regBox);
        for (const [key, meta] of Object.entries(data.conversational_models || {})) {
          const card = el("div", "model-card-item");
          card.appendChild(el("h3", "", `${key}: ${meta.model_name}`));
          const ul = el("ul", "meta-list");
          ul.appendChild(el("li", "", `Run ID: ${meta.run_id}`));
          ul.appendChild(el("li", "", `Classes: ${meta.n_classes}`));
          ul.appendChild(el("li", "", `Val (${meta.val_selection_metric}): ${meta.val_selection_score}`));
          ul.appendChild(el("li", "", `Calibrated: ${meta.is_calibrated}`));
          ul.appendChild(el("li", "", `SHA-256: ${String(meta.artifact_sha256 || "").slice(0, 16)}…`));
          card.appendChild(ul);
          regBox.appendChild(card);
        }
      }
    } catch {
      pill.textContent = "Service unreachable";
      llmNote.textContent = "Check backend status";
    }
  }

  async function createNewSession(switchToAssistant = true) {
    if (switchToAssistant && state.controller) state.controller.abort();
    const resp = await fetch(API_BASE + "/api/v1/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: "New conversation" }),
    });
    if (!resp.ok) {
      throw new Error("Could not create session");
    }
    const data = await resp.json();
    state.activeSessionId = data.session_id;
    state.activeOwnerToken = data.owner_token;
    state.sessions.unshift({
      session_id: data.session_id,
      owner_token: data.owner_token,
      title: data.session.title,
      updated_at: data.session.updated_at_utc,
    });
    saveStoredSessions();
    resetChatView();
    document.getElementById("active-session-label").textContent =
      `Session ${data.session_id.slice(0, 8)} · Isolated owner token`;
    if (switchToAssistant) switchView("assistant");
  }

  function resetChatView() {
    const box = document.getElementById("chat-messages");
    clearNode(box);
    const empty = el("div", "empty-state");
    empty.id = "empty-state";
    empty.appendChild(el("h2", "", "How can I help you today?"));
    empty.appendChild(
      el(
        "p",
        "",
        "Ask a general question about ADVAY or describe symptoms you are experiencing. Emergency warning signs are screened deterministically before any model runs."
      )
    );
    const grid = el("div", "starter-grid");
    const starters = [
      ["Describe symptoms with duration & negation", "I've been having headaches, nausea, and dizziness for two days, but no fever."],
      ["How ADVAY works", "How does ADVAY combine ML models, safety checks, and citations?"],
      ["Test emergency escalation screening", "I have severe chest pain radiating to my left arm and I'm struggling to breathe."],
      ["Limitations & transparency", "What are the current limitations of ADVAY's datasets and models?"],
    ];
    for (const [label, prompt] of starters) {
      const btn = el("button", "starter-chip", label);
      btn.type = "button";
      btn.dataset.prompt = prompt;
      grid.appendChild(btn);
    }
    empty.appendChild(grid);
    box.appendChild(empty);
  }

  function appendUserBubble(text) {
    const box = document.getElementById("chat-messages");
    const empty = document.getElementById("empty-state");
    if (empty) empty.remove();
    const row = el("div", "msg-row");
    row.appendChild(el("div", "msg-user", text));
    box.appendChild(row);
    box.scrollTop = box.scrollHeight;
  }

  function createAssistantCard() {
    const box = document.getElementById("chat-messages");
    const row = el("div", "msg-row");
    const card = el("article", "msg-assistant");
    const roleLabel = el("div", "msg-role", "ADVAY");
    const body = el("div", "msg-body");
    const dots = el("span", "typing");
    dots.setAttribute("role", "status");
    dots.setAttribute("aria-label", "ADVAY is preparing a response");
    dots.append(el("i"), el("i"), el("i"));
    body.appendChild(dots);
    card.appendChild(roleLabel);
    card.appendChild(body);
    row.appendChild(card);
    box.appendChild(row);
    box.scrollTop = box.scrollHeight;
    return { card, roleLabel, body };
  }

  function decorateAssistantCard(card, meta) {
    const safety = meta.safety || {};
    if (safety.escalation_required) {
      card.classList.add("is-emergency");
      const badge = document.getElementById("safety-badge");
      if (badge) badge.textContent = "Emergency escalation triggered";
    }

    if (meta.next_question) renderQuestion(card, meta.next_question);

    const mlOutputs = meta.ml_outputs || [];
    if (mlOutputs.length > 0) {
      const box = el("section", "insight");
      box.appendChild(el("h3", "", "ADVAY dataset insight"));
      box.appendChild(el("p", "hint",
        "Experimental associations from ADVAY's research dataset, not a medical diagnosis."));
      for (const env of mlOutputs) {
        const flagged = (env.ood_flags || []).length > 0;
        const labels = (env.candidate_scores || []).slice(0, 3).map((c) => c.label).join(", ");
        box.appendChild(el("p", "", flagged
          ? "This pattern was not reliable enough to show associations."
          : labels));
        box.appendChild(el("p", "hint", `${env.model_name} ${env.model_version}`));
      }
      box.appendChild(el("p", "hint",
        "Limitation: some symptom patterns in the training data match more than one label."));
      card.appendChild(box);
    }

    const sources = meta.sources || [];
    if (sources.length > 0) {
      const srcDetails = document.createElement("details");
      srcDetails.className = "disclosure";
      srcDetails.appendChild(el("summary", "", `Sources & Citations (${sources.length})`));
      const ul = el("ul", "meta-list");
      for (const src of sources) {
        ul.appendChild(
          el("li", "", `${src.source_name} — ${src.section} [${src.publisher}, score ${src.relevance_score}]`)
        );
      }
      srcDetails.appendChild(ul);
      card.appendChild(srcDetails);
    }

    if (safety.disclaimer) {
      card.appendChild(el("p", "hint", safety.disclaimer));
    }

    const fbRow = el("div", "feedback-row");
    fbRow.appendChild(el("span", "", "Feedback:"));
    for (const [rating, label] of [
      ["helpful", "Helpful"],
      ["not_helpful", "Needs work"],
      ["safety_concern", "Flag safety"],
    ]) {
      const btn = el("button", "btn-feedback", label);
      btn.type = "button";
      btn.addEventListener("click", async () => {
        if (!state.activeSessionId || !state.activeOwnerToken) return;
        const r = await fetch(API_BASE + "/api/v1/feedback", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: `Bearer ${state.activeOwnerToken}`,
          },
          body: JSON.stringify({
            session_id: state.activeSessionId,
            response_id: meta.response_id || null,
            rating,
          }),
        });
        if (r.ok) {
          for (const sib of fbRow.querySelectorAll(".btn-feedback")) {
            sib.classList.remove("is-selected");
          }
          btn.classList.add("is-selected");
        }
      });
      fbRow.appendChild(btn);
    }
    card.appendChild(fbRow);
  }

  function renderQuestion(card, q) {
    const group = el("div", "choices");
    group.setAttribute("role", "group");
    group.setAttribute("aria-label", q.question);
    for (const o of q.options) {
      const btn = el("button", "choice", o.label);
      btn.type = "button";
      btn.addEventListener("click", () =>
        sendChatMessage(o.label, { question_id: q.id, value: o.value }));
      group.appendChild(btn);
    }
    card.appendChild(group);
  }

  async function sendChatMessage(rawText, answer) {
    const message = rawText.trim();
    if (!message || state.sending) return;
    state.sending = true;
    const sendBtn = document.getElementById("send-btn");
    const input = document.getElementById("chat-input");
    sendBtn.disabled = true;
    let pending = null;
    const controller = new AbortController();
    state.controller = controller;

    try {
      if (!state.activeSessionId || !state.activeOwnerToken) {
        await createNewSession(false);
      }
      for (const b of document.querySelectorAll(".choice")) b.disabled = true;
      appendUserBubble(message);
      input.value = "";
      pending = createAssistantCard();
      const { card, roleLabel, body } = pending;
      const shownAt = performance.now();

      const resp = await fetch(API_BASE + "/api/v1/chat/stream", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${state.activeOwnerToken}`,
        },
        body: JSON.stringify({
          session_id: state.activeSessionId,
          message,
          locale: "en-IN",
          structured_answer: answer || null,
        }),
        signal: controller.signal,
      });

      if (!resp.ok || !resp.body) {
        const err = await resp.json().catch(() => ({}));
        body.textContent = err.detail || `Request failed (${resp.status}).`;
        return;
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      let meta = {};
      let accumulated = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split("\n\n");
        buffer = events.pop() || "";
        for (const block of events) {
          const lines = block.split("\n");
          let eventName = "message";
          let dataRaw = "";
          for (const line of lines) {
            if (line.startsWith("event:")) eventName = line.slice(6).trim();
            if (line.startsWith("data:")) dataRaw += line.slice(5).trim();
          }
          if (!dataRaw) continue;
          let payload;
          try {
            payload = JSON.parse(dataRaw);
          } catch {
            continue;
          }
          if (eventName === "metadata") {
            meta = payload;
            if (payload.safety && payload.safety.escalation_required) {
              roleLabel.textContent = "ADVAY — Emergency Safety Escalation";
            }
          } else if (eventName === "delta") {
            accumulated += payload.text || "";
          }
        }
      }

      const urgent = meta.safety && meta.safety.escalation_required;
      const wait = urgent ? 0 : 780 - (performance.now() - shownAt);
      if (wait > 0) await new Promise((r) => setTimeout(r, wait));
      if (controller.signal.aborted) return;
      body.textContent = accumulated || "No response text returned. Please try again.";
      decorateAssistantCard(card, meta);

      const entry = state.sessions.find((s) => s.session_id === state.activeSessionId);
      if (entry && (!entry.title || entry.title === "New conversation")) {
        entry.title = message.slice(0, 48);
        entry.updated_at = new Date().toISOString();
        saveStoredSessions();
      }
    } catch {
      if (!pending) pending = createAssistantCard();
      pending.body.textContent = "I couldn't reach ADVAY. Please send your message again.";
      for (const b of document.querySelectorAll(".choice")) b.disabled = false;
    } finally {
      state.sending = false;
      sendBtn.disabled = false;
      input.focus();
    }
  }

  async function resumeSession(entry) {
    if (state.controller) state.controller.abort();
    const resp = await fetch(`${API_BASE}/api/v1/sessions/${entry.session_id}`, {
      headers: { Authorization: `Bearer ${entry.owner_token}` },
    });
    if (!resp.ok) {
      alert("This session is no longer available or expired on the server.");
      state.sessions = state.sessions.filter((s) => s.session_id !== entry.session_id);
      saveStoredSessions();
      renderHistoryList();
      return;
    }
    const session = await resp.json();
    state.activeSessionId = entry.session_id;
    state.activeOwnerToken = entry.owner_token;
    document.getElementById("active-session-label").textContent =
      `Session ${session.session_id.slice(0, 8)} · ${session.title}`;
    const box = document.getElementById("chat-messages");
    clearNode(box);
    if (!session.messages || session.messages.length === 0) {
      resetChatView();
    } else {
      for (const m of session.messages) {
        if (m.role === "user") {
          appendUserBubble(m.content);
        } else {
          const { card, roleLabel, body } = createAssistantCard();
          body.textContent = m.content;
          if (m.status === "emergency_escalated") {
            card.classList.add("is-emergency");
            roleLabel.textContent = "ADVAY — Emergency Safety Escalation";
          }
        }
      }
    }
    const choices = {
      symptom_severity: ["mild", "moderate", "severe", "not_sure"],
      symptom_duration: ["today", "1-2 days", "3-7 days", "more than a week", "not_sure"],
      symptom_subject: ["self", "other"],
      additional_symptoms: ["none", "not_sure"],
    };
    const id = session.pending_question;
    if (choices[id] && box.lastElementChild) {
      renderQuestion(box.lastElementChild.firstElementChild, {
        id,
        question: "Answer choices",
        options: choices[id].map((v) => ({ value: v, label: v.replace("_", " ") })),
      });
    }
    switchView("assistant");
  }

  function renderHistoryList() {
    const container = document.getElementById("history-list");
    clearNode(container);
    if (state.sessions.length === 0) {
      container.appendChild(el("p", "muted-text", "No saved browser sessions yet. Start a conversation to create one."));
      return;
    }
    for (const entry of state.sessions) {
      const item = el("div", "history-item");
      const info = el("div");
      info.appendChild(el("div", "history-title", entry.title || "Untitled conversation"));
      info.appendChild(el("div", "history-meta", `ID ${entry.session_id.slice(0, 8)} · Updated ${String(entry.updated_at || "").slice(0, 19).replace("T", " ")}`));
      const actions = el("div", "history-actions");

      const resumeBtn = el("button", "btn btn-outline", "Resume");
      resumeBtn.type = "button";
      resumeBtn.addEventListener("click", () => resumeSession(entry));

      const renameBtn = el("button", "btn btn-ghost", "Rename");
      renameBtn.type = "button";
      renameBtn.addEventListener("click", async () => {
        const nextTitle = prompt("Rename conversation:", entry.title || "");
        if (!nextTitle || !nextTitle.trim()) return;
        const r = await fetch(`${API_BASE}/api/v1/sessions/${entry.session_id}`, {
          method: "PATCH",
          headers: {
            "Content-Type": "application/json",
            Authorization: `Bearer ${entry.owner_token}`,
          },
          body: JSON.stringify({ title: nextTitle.trim().slice(0, 80) }),
        });
        if (r.ok) {
          entry.title = nextTitle.trim().slice(0, 80);
          saveStoredSessions();
          renderHistoryList();
        }
      });

      const delBtn = el("button", "btn btn-ghost", "Delete");
      delBtn.type = "button";
      delBtn.addEventListener("click", async () => {
        await fetch(`${API_BASE}/api/v1/sessions/${entry.session_id}`, {
          method: "DELETE",
          headers: { Authorization: `Bearer ${entry.owner_token}` },
        }).catch(() => {});
        state.sessions = state.sessions.filter((s) => s.session_id !== entry.session_id);
        if (state.activeSessionId === entry.session_id) {
          state.activeSessionId = null;
          state.activeOwnerToken = null;
          resetChatView();
        }
        saveStoredSessions();
        renderHistoryList();
      });

      actions.appendChild(resumeBtn);
      actions.appendChild(renameBtn);
      actions.appendChild(delBtn);
      item.appendChild(info);
      item.appendChild(actions);
      container.appendChild(item);
    }
  }

  // Protected Research Workbench (preserved from v1.0)
  function setupResearchTabs() {
    const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
    function activate(target) {
      for (const tab of tabs) {
        const selected = tab === target;
        tab.setAttribute("aria-selected", String(selected));
        tab.tabIndex = selected ? 0 : -1;
        const panel = document.getElementById(tab.getAttribute("aria-controls"));
        if (panel) panel.hidden = !selected;
      }
    }
    for (const tab of tabs) {
      tab.addEventListener("click", () => activate(tab));
    }
  }

  function renderFormFields(task, specs) {
    const container = document.getElementById(`fields-${task}`);
    clearNode(container);
    for (const spec of specs) {
      const wrap = el("div", "field");
      const inputId = `${task}-${spec.name}`;
      const label = el("label", "", spec.name);
      label.setAttribute("for", inputId);
      wrap.appendChild(label);
      let input;
      if (spec.name === "gender" || spec.name === "sex_at_birth") {
        input = document.createElement("select");
        for (const v of ["", "F", "M"]) {
          const o = el("option", "", v === "" ? "Missing" : v);
          o.value = v;
          input.appendChild(o);
        }
      } else {
        input = document.createElement("input");
        input.type = "text";
      }
      input.id = inputId;
      input.name = spec.name;
      wrap.appendChild(input);
      if (spec.unit || spec.physical_bounds) {
        wrap.appendChild(
          el("span", "hint", `${spec.unit || ""} ${spec.physical_bounds ? `[${spec.physical_bounds[0]}, ${spec.physical_bounds[1]}]` : ""}`.trim())
        );
      }
      container.appendChild(wrap);
    }
  }

  function renderResearchPrediction(task, payload) {
    const box = document.getElementById(`result-${task}`);
    clearNode(box);
    box.appendChild(
      el(
        "div",
        "result-kpi",
        task === "acuity"
          ? `Experimental ESI Level: ${payload.prediction}`
          : `Experimental 24h Deterioration Class: ${payload.prediction}`
      )
    );
    box.appendChild(el("p", "hint", payload.disclaimer));
    for (const [cls, prob] of Object.entries(payload.probabilities || {})) {
      const row = el("div", "score-row");
      row.appendChild(el("span", "", task === "acuity" ? `ESI ${cls}` : `Class ${cls}`));
      const meter = document.createElement("meter");
      meter.className = "score-meter";
      meter.min = 0;
      meter.max = 1;
      meter.value = Number(prob) || 0;
      row.appendChild(meter);
      row.appendChild(el("span", "", `${(Number(prob) * 100).toFixed(1)}%`));
      box.appendChild(row);
    }
    if (payload.input_quality_flags && payload.input_quality_flags.length > 0) {
      const warn = el("div", "warning-box", `Input quality flags: ${payload.input_quality_flags.join(", ")}`);
      box.appendChild(warn);
    }
    const ul = el("ul", "meta-list");
    ul.appendChild(el("li", "", `Run ID: ${payload.run_id} (${payload.model_name})`));
    ul.appendChild(el("li", "", `Artifact SHA-256: ${String(payload.artifact_sha256 || "").slice(0, 16)}…`));
    box.appendChild(ul);
  }

  document.getElementById("auth-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const token = document.getElementById("api-token").value.trim();
    const feedback = document.getElementById("auth-feedback");
    if (!token) {
      feedback.textContent = "Enter ADVAY_API_TOKEN.";
      feedback.className = "status-msg is-error";
      return;
    }
    state.researchToken = token;
    const resp = await fetch(API_BASE + "/experimental/models", {
      headers: { Authorization: `Bearer ${state.researchToken}` },
    });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      feedback.textContent = err.detail || `Auth failed (${resp.status}).`;
      feedback.className = "status-msg is-error";
      return;
    }
    const data = await resp.json();
    state.researchModels = data.models || {};
    for (const task of ["acuity", "deterioration"]) {
      renderFormFields(task, state.researchModels[task]?.feature_specs || DEFAULT_SPECS[task]);
    }
    const metaBox = document.getElementById("models-metadata");
    clearNode(metaBox);
    for (const [task, info] of Object.entries(state.researchModels)) {
      const card = el("div", "model-card-item");
      card.appendChild(el("h3", "", `${task.toUpperCase()} — ${info.model_name}`));
      const ul = el("ul", "meta-list");
      ul.appendChild(el("li", "", `Run ID: ${info.run_id}`));
      ul.appendChild(el("li", "", `Dataset: ${info.dataset_card.dataset_id}`));
      ul.appendChild(el("li", "", `SHA-256: ${String(info.artifact_sha256).slice(0, 16)}…`));
      card.appendChild(ul);
      metaBox.appendChild(card);
    }
    feedback.textContent = `Authenticated. Loaded ${Object.keys(state.researchModels).length} protected bundle(s).`;
    feedback.className = "status-msg is-ok";
  });

  function bindResearchForm(task) {
    document.getElementById(`form-${task}`).addEventListener("submit", async (event) => {
      event.preventDefault();
      const out = document.getElementById(`result-${task}`);
      if (!state.researchToken) {
        clearNode(out);
        out.appendChild(el("p", "status-msg is-error", "Authenticate above first."));
        return;
      }
      const specs = state.researchModels[task]?.feature_specs || DEFAULT_SPECS[task];
      const features = {};
      for (const spec of specs) {
        const inp = document.getElementById(`${task}-${spec.name}`);
        if (!inp) continue;
        const raw = inp.value.trim();
        if (raw === "") continue;
        features[spec.name] = spec.dtype === "numeric" ? Number(raw) : raw;
      }
      const resp = await fetch(`${API_BASE}/experimental/predict/${task}`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${state.researchToken}`,
        },
        body: JSON.stringify({ features }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        clearNode(out);
        out.appendChild(el("p", "status-msg is-error", data.detail || `Error (${resp.status})`));
        return;
      }
      renderResearchPrediction(task, data);
    });
  }

  // Event bindings
  document.querySelector(".nav-list").addEventListener("click", (event) => {
    const view = event.target?.dataset?.view;
    if (view) switchView(view);
  });
  document.getElementById("new-chat-btn").addEventListener("click", () => createNewSession(true));
  document.getElementById("history-new-btn").addEventListener("click", () => createNewSession(true));

  document.getElementById("chat-form").addEventListener("submit", (event) => {
    event.preventDefault();
    sendChatMessage(document.getElementById("chat-input").value);
  });

  document.getElementById("chat-input").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      sendChatMessage(event.target.value);
    }
  });

  document.addEventListener("click", (event) => {
    const promptText = event.target?.dataset?.prompt;
    if (promptText) {
      sendChatMessage(promptText);
    }
    const presetKey = event.target?.dataset?.preset;
    if (presetKey && PRESETS[presetKey]) {
      const task = presetKey.startsWith("acuity") ? "acuity" : "deterioration";
      for (const [k, v] of Object.entries(PRESETS[presetKey])) {
        const inp = document.getElementById(`${task}-${k}`);
        if (inp) inp.value = String(v);
      }
    }
    const clearTask = event.target?.dataset?.clear;
    if (clearTask) {
      document.getElementById(`form-${clearTask}`)?.reset();
    }
  });

  setupResearchTabs();
  renderFormFields("acuity", DEFAULT_SPECS.acuity);
  renderFormFields("deterioration", DEFAULT_SPECS.deterioration);
  bindResearchForm("acuity");
  bindResearchForm("deterioration");
  refreshServiceHealth();
})();
