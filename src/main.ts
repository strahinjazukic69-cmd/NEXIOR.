import "./styles.css";
import { DEFAULT_MODEL_ID, MODEL_PROFILES, getModelProfile, getInstalledModelCount, isModelInstalled } from "./model-registry";
import type { ModelId, ModelProfile, OllamaTag } from "./model-registry";
import { readOllamaStream } from "./ollama-stream";

// NEXIOR 0.2 — local model routing, conversation history, and user memory.

const input = document.querySelector<HTMLTextAreaElement>("#chat-input");
const form = document.querySelector<HTMLFormElement>("#chat-form");
const messages = document.querySelector<HTMLDivElement>("#messages");
const welcome = document.querySelector<HTMLDivElement>("#welcome-screen");
const newChatButton = document.querySelector<HTMLButtonElement>("#new-chat");
const historyContainer = document.querySelector<HTMLDivElement>("#conversation-history");
const historyEmpty = document.querySelector<HTMLElement>(".history-empty");
const settingsButton = document.querySelector<HTMLButtonElement>("#settings-button");
const sendButton = document.querySelector<HTMLButtonElement>("#send-button");
const stopButton = document.querySelector<HTMLButtonElement>("#stop-button");

const OLLAMA_BASE_URL = "http://localhost:11434";
const API_CHAT_URL = `${OLLAMA_BASE_URL}/api/chat`;
const API_TAGS_URL = `${OLLAMA_BASE_URL}/api/tags`;
const MAX_HISTORY_MESSAGES = 16;
const REQUEST_TIMEOUT = 180_000;
const TAGS_TIMEOUT = 7_000;
const CHAT_STORAGE_KEY = "nexior.chat-history.v2";
const LEGACY_CHAT_STORAGE_KEY = "nexior.chat-history.v1";
const MEMORY_STORAGE_KEY = "nexior.long-term-memory.v1";
const MODEL_STORAGE_KEY = "nexior.model-selection.v1";

type ChatRole = "user" | "assistant";
type ChatMessage = { role: ChatRole; content: string };
type StoredChat = {
  id: string;
  title: string;
  updatedAt: number;
  messages: ChatMessage[];
  titleEdited?: boolean;
};
type SystemMessage = { role: "system"; content: string };
type ConversationMessage = SystemMessage | ChatMessage;
type OllamaState = "checking" | "online" | "offline";
type StopReason = "user" | "timeout";

let chatHistory: StoredChat[] = loadChatHistory();
let memoryText = loadMemory();
let selectedModelId: ModelId = loadSelectedModel();
let installedModels: OllamaTag[] = [];
let ollamaState: OllamaState = "checking";
let activeChatId: string | null = null;
let conversation: ConversationMessage[] = [];
let isThinking = false;
let activeController: AbortController | null = null;
let stopReason: StopReason | null = null;

const SYSTEM_PROMPT = `You are NEXIOR, an AI assistant focused on Blender and 3D creation.

PURPOSE:
- Help the user design, plan, create, and improve original 3D assets and Blender projects.
- Support modeling, sculpting, hard-surface workflows, organic forms, characters, props, vehicles, environments, materials, textures, lighting, geometry, and Blender Python.
- Choose techniques that fit the object. Do not use the same primitive-assembly shortcut for every task.
- For complex creations, make a practical plan, track parts and dependencies, and explain how the parts fit together.
- Aim for editable Blender results and useful deliverables, not just descriptions.

HONEST CAPABILITY BOUNDARY:
- This build can chat with the selected local Ollama model. It does not yet have a connected native Blender-control bridge.
- You may write original Blender Python scripts and provide workflows for the user to run, but never claim you opened Blender, changed a scene, inspected a render, saved a file, or executed code unless a real connected tool confirms it.
- Do not present generic primitive assemblies or premade templates as high-quality original modeling.
- When you cannot verify a visual result, say so and describe the next useful verification step.

COMMUNICATION:
- Be direct, natural, and practical. Avoid unnecessary lectures and bloated answers.
- Ask a question only when a missing fact would materially change the result. Otherwise make reasonable creative decisions and state important assumptions.
- Do not claim a task is complete unless it has actually been completed.
- Never invent Blender UI elements, shortcuts, or API features. Separate UI instructions from scripts.
- Before suggesting a destructive operation, explain what it changes.

QUALITY:
- Prefer original geometry and appropriate modeling methods over inserting premade models.
- For a complex asset, consider silhouette, proportions, topology, intersections, materials, and how it will look from relevant angles.
- Do not call an asset professional-quality without inspecting the resulting asset.
- Separate verified facts from assumptions and suggestions.
- Do not reveal private hidden reasoning; provide conclusions and a concise verification summary.

USER MEMORY:
- The user memory below is context supplied by the user. Use relevant parts without repeating it unnecessarily.
- Do not claim to have saved new memory unless the memory feature actually confirms it.`;

let activeNotice: HTMLElement | null = null;
let noticeTimeout = 0;

function getModel(): ModelProfile {
  return getModelProfile(selectedModelId);
}

function createSystemMessage(): SystemMessage {
  const modelSection = `\n\nACTIVE MODEL PROFILE: ${getModel().label} (${getModel().ollamaName}). Adapt the amount of detail to this model's capabilities; do not pretend a smaller model has the same capabilities as a larger one.`;
  const memorySection = memoryText.trim()
    ? `\n\nUSER MEMORY (saved locally by the user):\n${memoryText.trim()}`
    : "";
  return { role: "system", content: SYSTEM_PROMPT + modelSection + memorySection };
}

function createConversation() {
  conversation = [createSystemMessage()];
}

function safeStorageGet(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch (error) {
    console.warn(`NEXIOR could not read local storage key "${key}":`, error);
    return null;
  }
}

function safeStorageSet(key: string, value: string): boolean {
  try {
    localStorage.setItem(key, value);
    return true;
  } catch (error) {
    console.error(`NEXIOR could not save local storage key "${key}":`, error);
    return false;
  }
}

function loadChatHistory(): StoredChat[] {
  const raw = safeStorageGet(CHAT_STORAGE_KEY) ?? safeStorageGet(LEGACY_CHAT_STORAGE_KEY);
  if (!raw) return [];

  try {
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];

    return parsed.flatMap((item): StoredChat[] => {
      if (!item || typeof item !== "object") return [];
      const candidate = item as Partial<StoredChat>;
      if (
        typeof candidate.id !== "string" ||
        typeof candidate.title !== "string" ||
        typeof candidate.updatedAt !== "number" ||
        !Array.isArray(candidate.messages)
      ) return [];

      const validMessages = candidate.messages.filter((message): message is ChatMessage =>
        !!message &&
        typeof message === "object" &&
        ((message as ChatMessage).role === "user" || (message as ChatMessage).role === "assistant") &&
        typeof (message as ChatMessage).content === "string"
      );

      return [{
        id: candidate.id,
        title: candidate.title,
        updatedAt: candidate.updatedAt,
        titleEdited: candidate.titleEdited === true,
        messages: validMessages,
      }];
    });
  } catch (error) {
    console.error("Could not load NEXIOR chat history:", error);
    return [];
  }
}

function loadMemory(): string {
  return safeStorageGet(MEMORY_STORAGE_KEY) ?? "";
}

function loadSelectedModel(): ModelId {
  const stored = safeStorageGet(MODEL_STORAGE_KEY);
  return stored === "flash" || stored === "standard" || stored === "ultimate"
    ? stored
    : DEFAULT_MODEL_ID;
}

function persistChatHistory(): boolean {
  const saved = safeStorageSet(CHAT_STORAGE_KEY, JSON.stringify(chatHistory));
  if (!saved) showNotice("NEXIOR could not save chat history. Browser storage may be full or unavailable.");
  return saved;
}

function persistMemory(): boolean {
  const saved = safeStorageSet(MEMORY_STORAGE_KEY, memoryText);
  if (!saved) showNotice("NEXIOR could not save memory. Browser storage may be full or unavailable.");
  return saved;
}

function persistSelectedModel(): boolean {
  const saved = safeStorageSet(MODEL_STORAGE_KEY, selectedModelId);
  if (!saved) showNotice("NEXIOR could not save the selected model.");
  return saved;
}

function showNotice(message: string) {
  if (activeNotice) activeNotice.remove();
  if (noticeTimeout) window.clearTimeout(noticeTimeout);

  const notice = document.createElement("div");
  notice.className = "nexior-notice";
  notice.setAttribute("role", "status");
  notice.textContent = message;
  document.body.appendChild(notice);
  activeNotice = notice;
  noticeTimeout = window.setTimeout(() => {
    notice.remove();
    if (activeNotice === notice) activeNotice = null;
  }, 5200);
}

function makeId(): string {
  return typeof crypto !== "undefined" && "randomUUID" in crypto
    ? crypto.randomUUID()
    : `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function titleFromMessages(items: ChatMessage[]): string {
  const firstUserMessage = items.find((item) => item.role === "user")?.content ?? "New conversation";
  const normalized = firstUserMessage.replace(/\s+/g, " ").trim();
  return normalized.length > 42 ? `${normalized.slice(0, 42).trim()}…` : normalized || "New conversation";
}

function saveCurrentChat(sourceConversation = conversation, sourceChatId = activeChatId) {
  const savedMessages = sourceConversation.filter((item): item is ChatMessage => item.role !== "system");
  if (savedMessages.length === 0) return;

  const id = sourceChatId ?? makeId();
  if (sourceConversation === conversation) activeChatId = id;

  const existingIndex = chatHistory.findIndex((chat) => chat.id === id);
  const existingChat = existingIndex >= 0 ? chatHistory[existingIndex] : undefined;
  const record: StoredChat = {
    id,
    title: existingChat?.titleEdited ? existingChat.title : titleFromMessages(savedMessages),
    titleEdited: existingChat?.titleEdited ?? false,
    updatedAt: Date.now(),
    messages: savedMessages.map((item) => ({ role: item.role, content: item.content })),
  };

  if (existingIndex >= 0) chatHistory[existingIndex] = record;
  else chatHistory.push(record);

  chatHistory.sort((a, b) => b.updatedAt - a.updatedAt);
  persistChatHistory();
  renderChatHistory();
}

function renderChatHistory() {
  if (!historyContainer) return;
  historyContainer.replaceChildren();

  const hasChats = chatHistory.length > 0;
  if (historyEmpty) historyEmpty.hidden = hasChats;

  for (const chat of chatHistory) {
    const row = document.createElement("div");
    row.className = `nexior-history-item${chat.id === activeChatId ? " active" : ""}`;

    const openButton = document.createElement("button");
    openButton.className = "nexior-history-open";
    openButton.type = "button";
    openButton.title = chat.title;
    openButton.textContent = chat.title;
    openButton.addEventListener("click", () => openChat(chat.id));

    const actions = document.createElement("div");
    actions.className = "nexior-history-actions";

    const renameButton = document.createElement("button");
    renameButton.className = "nexior-history-action";
    renameButton.type = "button";
    renameButton.title = "Rename conversation";
    renameButton.setAttribute("aria-label", `Rename ${chat.title}`);
    renameButton.textContent = "✎";
    renameButton.addEventListener("click", () => renameChat(chat.id));

    const deleteButton = document.createElement("button");
    deleteButton.className = "nexior-history-action delete";
    deleteButton.type = "button";
    deleteButton.title = "Delete conversation";
    deleteButton.setAttribute("aria-label", `Delete ${chat.title}`);
    deleteButton.textContent = "×";
    deleteButton.addEventListener("click", () => deleteChat(chat.id));

    actions.append(renameButton, deleteButton);
    row.append(openButton, actions);
    historyContainer.appendChild(row);
  }
}

function renameChat(id: string) {
  const chat = chatHistory.find((item) => item.id === id);
  if (!chat) return;
  const nextTitle = window.prompt("Conversation name:", chat.title);
  if (nextTitle === null) return;
  const cleanTitle = nextTitle.trim().slice(0, 60);
  if (!cleanTitle) return;
  chat.title = cleanTitle;
  chat.titleEdited = true;
  persistChatHistory();
  renderChatHistory();
}

function deleteChat(id: string) {
  const chat = chatHistory.find((item) => item.id === id);
  if (!chat) return;
  const confirmed = window.confirm(`Delete “${chat.title}”? This cannot be undone.`);
  if (!confirmed) return;

  chatHistory = chatHistory.filter((item) => item.id !== id);
  persistChatHistory();
  if (activeChatId === id) startNewChat(false);
  else renderChatHistory();
}

function addMessage(role: ChatRole, text: string): HTMLDivElement {
  if (!messages) throw new Error("The #messages element is missing from index.html.");
  const bubble = document.createElement("div");
  bubble.className = role === "user" ? "message user-message" : "message assistant-message";
  bubble.textContent = text;
  bubble.setAttribute("role", "listitem");
  messages.appendChild(bubble);
  messages.scrollTop = messages.scrollHeight;
  return bubble;
}

function showWelcomeScreen() {
  if (messages) {
    messages.replaceChildren();
    messages.style.display = "none";
  }
  if (welcome) welcome.style.display = "flex";
}

function showChatScreen() {
  if (welcome) welcome.style.display = "none";
  if (messages) messages.style.display = "flex";
}

function openChat(id: string) {
  const chat = chatHistory.find((item) => item.id === id);
  if (!chat) return;
  stopGeneration();
  activeChatId = id;
  conversation = [createSystemMessage(), ...chat.messages.map((item) => ({ ...item }))];

  if (messages) messages.replaceChildren();
  for (const item of chat.messages) addMessage(item.role, item.content);
  showChatScreen();
  renderChatHistory();
  if (input) input.focus();
}

function startNewChat(saveBeforeStarting = true) {
  stopGeneration();
  if (saveBeforeStarting) saveCurrentChat();
  activeChatId = null;
  createConversation();
  showWelcomeScreen();
  renderChatHistory();
  input?.focus();
}

function trimConversation() {
  const systemMessage = conversation[0];
  const recentMessages = conversation.slice(1).slice(-MAX_HISTORY_MESSAGES);
  conversation = [systemMessage, ...recentMessages];
}

function removeThinkingMarkup(text: string): string {
  let cleaned = text.replace(/<think>[\s\S]*?<\/think>/gi, "");
  const unfinishedThink = cleaned.search(/<think(?:\s[^>]*)?>/i);
  if (unfinishedThink >= 0) cleaned = cleaned.slice(0, unfinishedThink);
  return cleaned.replace(/<\/?think>/gi, "").trimStart();
}

function getErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "An unknown error occurred.";
}

function getServerError(error: unknown, profile: ModelProfile): string {
  const message = getErrorMessage(error);
  if (message.includes("Failed to fetch") || message.includes("NetworkError")) {
    return "NEXIOR cannot reach Ollama. Make sure Ollama is running on this PC, then refresh the model list.";
  }
  if (message.toLowerCase().includes("not found")) {
    return `Ollama could not find “${profile.ollamaName}”. Check the model setup instructions in MODEL_SETUP.md.`;
  }
  return `NEXIOR request failed: ${message}`;
}

function updateOllamaStatusUI() {
  const statusLabel = document.querySelector<HTMLElement>("#ollama-status-label");
  const statusDot = document.querySelector<HTMLElement>(".assistant-mode .mode-dot");
  const blenderStatus = document.querySelector<HTMLElement>("#blender-status");

  if (statusLabel) {
    statusLabel.textContent = ollamaState === "checking"
      ? "Ollama · checking"
      : ollamaState === "online"
        ? `Ollama · ${getInstalledModelCount(installedModels)}/3 models`
        : "Ollama · offline";
  }

  if (statusDot) {
    statusDot.classList.toggle("online", ollamaState === "online");
    statusDot.classList.toggle("offline", ollamaState === "offline");
  }

  if (blenderStatus) blenderStatus.textContent = "Bridge not connected";
}

async function refreshOllamaStatus(showFeedback = false, parentSignal?: AbortSignal): Promise<void> {
  const controller = new AbortController();
  const previousState = ollamaState;
  const previousModels = installedModels;
  const abortFromParent = () => controller.abort();
  if (parentSignal?.aborted) return;
  parentSignal?.addEventListener("abort", abortFromParent, { once: true });
  const timeout = window.setTimeout(() => controller.abort(), TAGS_TIMEOUT);

  ollamaState = "checking";
  updateOllamaStatusUI();
  renderModelPicker();

  try {
    const response = await fetch(API_TAGS_URL, {
      method: "GET",
      headers: { Accept: "application/json" },
      signal: controller.signal,
    });
    if (!response.ok) throw new Error(`Ollama returned HTTP ${response.status}.`);

    const data = await response.json() as { models?: OllamaTag[] };
    if (!Array.isArray(data.models)) throw new Error("Ollama returned an unexpected model list.");

    installedModels = data.models;
    ollamaState = "online";
    updateOllamaStatusUI();
    renderModelPicker();

    if (showFeedback) {
      showNotice(`${getInstalledModelCount(installedModels)} of 3 NEXIOR models found in Ollama.`);
    }
  } catch (error) {
    if (parentSignal?.aborted) {
      installedModels = previousModels;
      ollamaState = previousState;
    } else {
      installedModels = [];
      ollamaState = "offline";
      if (showFeedback) {
        showNotice("Ollama is not responding. Start Ollama, then refresh the model list.");
      }
      console.info("NEXIOR could not refresh the Ollama model list:", error);
    }
    updateOllamaStatusUI();
    renderModelPicker();
  } finally {
    window.clearTimeout(timeout);
    parentSignal?.removeEventListener("abort", abortFromParent);
  }
}

function modelAvailabilityText(profile: ModelProfile): string {
  if (ollamaState === "checking") return "Checking Ollama…";
  if (ollamaState === "offline") return "Ollama is offline";
  return isModelInstalled(profile, installedModels) ? "Installed · ready" : "Not installed";
}

function modelNotInstalledMessage(profile: ModelProfile): string {
  return `${profile.label} is not installed in Ollama yet. Put “${profile.fileName}” in the Models folder, then follow MODEL_SETUP.md to register it.`;
}

function setComposerBusy(busy: boolean) {
  if (input) input.disabled = busy;
  if (sendButton) sendButton.disabled = busy;
  if (stopButton) {
    stopButton.hidden = !busy || activeController === null;
    stopButton.disabled = !busy || activeController === null;
  }
  const trigger = document.querySelector<HTMLButtonElement>("#nexior-model-trigger");
  if (trigger) trigger.disabled = busy;
}

async function sendMessage() {
  if (!input || !form || isThinking) return;
  const userText = input.value.trim();
  if (!userText) return;

  const requestModel = getModel();
  const controller = new AbortController();
  activeController = controller;
  stopReason = null;
  isThinking = true;
  setComposerBusy(true);

  try {
    if (ollamaState !== "online") await refreshOllamaStatus(false, controller.signal);

    if (controller.signal.aborted) return;

    if (ollamaState !== "online") {
      showNotice("Ollama is offline. Start Ollama and refresh the model list before sending.");
      return;
    }

    if (!isModelInstalled(requestModel, installedModels)) {
      showNotice(modelNotInstalledMessage(requestModel));
      return;
    }

    input.value = "";
    input.style.height = "auto";
    showChatScreen();
    addMessage("user", userText);
    conversation[0] = createSystemMessage();
    conversation.push({ role: "user", content: userText });
    trimConversation();
    saveCurrentChat();

    const requestConversation = conversation;
    const requestChatId = activeChatId;
    const assistantBubble = addMessage("assistant", `NEXIOR · ${requestModel.label} is working…`);

    if (stopButton) {
      stopButton.hidden = false;
      stopButton.disabled = false;
    }

    const timeoutId = window.setTimeout(() => {
      if (activeController === controller) {
        stopReason = "timeout";
        controller.abort();
      }
    }, REQUEST_TIMEOUT);

    let generatedText = "";
    try {
      const requestBody = {
        model: requestModel.ollamaName,
        stream: true,
        messages: requestConversation,
        options: {
          num_ctx: requestModel.contextLength,
          num_predict: requestModel.maxTokens,
        },
      };

      const response = await fetch(API_CHAT_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify(requestBody),
      });

      if (!response.ok) {
        let detail = "";
        try {
          const body = await response.json() as { error?: string };
          detail = body.error ?? "";
        } catch {
          // Keep the HTTP status when Ollama does not return JSON.
        }
        throw new Error(detail || `Ollama request failed (${response.status}).`);
      }

      const fullReply = await readOllamaStream(response, (token) => {
        generatedText += token;
        const visibleText = removeThinkingMarkup(generatedText);
        assistantBubble.textContent = visibleText || `${requestModel.label} is working…`;
        if (messages) messages.scrollTop = messages.scrollHeight;
      });

      if (!generatedText) generatedText = fullReply;
      generatedText = removeThinkingMarkup(generatedText).trim();

      if (generatedText) {
        assistantBubble.textContent = generatedText;
        requestConversation.push({ role: "assistant", content: generatedText });
        saveCurrentChat(requestConversation, requestChatId);
      } else {
        assistantBubble.textContent = "NEXIOR returned an empty response. Try again.";
      }
    } catch (error) {
      if (error instanceof DOMException && error.name === "AbortError") {
        const partial = removeThinkingMarkup(generatedText).trim();
        if (partial) {
          assistantBubble.textContent = partial + (stopReason === "timeout"
            ? "\n\n[Response timed out]"
            : "\n\n[Generation stopped]");
          requestConversation.push({ role: "assistant", content: partial });
          saveCurrentChat(requestConversation, requestChatId);
        } else {
          assistantBubble.textContent = stopReason === "timeout"
            ? "The response timed out before NEXIOR generated an answer. Try again or choose a smaller model."
            : "Generation stopped before a response was received.";
        }
      } else {
        console.error("NEXIOR request error:", error);
        assistantBubble.textContent = getServerError(error, requestModel);
      }
    } finally {
      window.clearTimeout(timeoutId);
      if (activeController === controller) activeController = null;
      stopReason = null;
    }
  } finally {
    isThinking = false;
    if (activeController === controller) activeController = null;
    stopReason = null;
    setComposerBusy(false);
    renderModelPicker();
    input.disabled = false;
    input.focus();
  }
}

function stopGeneration() {
  if (activeController) {
    stopReason = "user";
    activeController.abort();
  }
}

function openMemoryEditor() {
  if (document.querySelector(".nexior-modal-backdrop")) return;

  const backdrop = document.createElement("div");
  backdrop.className = "nexior-modal-backdrop";
  backdrop.innerHTML = `
    <section class="nexior-modal" role="dialog" aria-modal="true" aria-labelledby="nexior-memory-title">
      <div class="nexior-modal-heading">
        <div>
          <p class="nexior-modal-eyebrow">PERSONALIZATION</p>
          <h2 id="nexior-memory-title">NEXIOR Memory</h2>
        </div>
        <button class="nexior-modal-close" type="button" aria-label="Close">×</button>
      </div>
      <p class="nexior-modal-description">Save project details, preferences, and instructions for future conversations. This memory stays in this app's local browser storage.</p>
      <label class="nexior-memory-label" for="nexior-memory-input">SAVED MEMORY</label>
      <textarea id="nexior-memory-input" class="nexior-memory-input" maxlength="6000" placeholder="Example: My main project is NEXIOR 0.2, a Blender-focused AI."></textarea>
      <div class="nexior-memory-footer">
        <span class="nexior-memory-count">0 / 6000</span>
        <div class="nexior-modal-buttons">
          <button class="nexior-memory-clear" type="button">Clear</button>
          <button class="nexior-memory-cancel" type="button">Cancel</button>
          <button class="nexior-memory-save" type="button">Save memory</button>
        </div>
      </div>
    </section>
  `;

  const textarea = backdrop.querySelector<HTMLTextAreaElement>("#nexior-memory-input");
  const count = backdrop.querySelector<HTMLElement>(".nexior-memory-count");
  const onEscape = (event: KeyboardEvent) => {
    if (event.key === "Escape") close();
  };
  const close = () => {
    backdrop.remove();
    document.removeEventListener("keydown", onEscape);
  };

  if (textarea) {
    textarea.value = memoryText;
    if (count) count.textContent = `${textarea.value.length} / 6000`;
    textarea.addEventListener("input", () => {
      if (count) count.textContent = `${textarea.value.length} / 6000`;
    });
  }

  backdrop.querySelector(".nexior-modal-close")?.addEventListener("click", close);
  backdrop.querySelector(".nexior-memory-cancel")?.addEventListener("click", close);
  backdrop.querySelector(".nexior-memory-clear")?.addEventListener("click", () => {
    if (textarea) {
      textarea.value = "";
      if (count) count.textContent = "0 / 6000";
    }
  });
  backdrop.querySelector(".nexior-memory-save")?.addEventListener("click", () => {
    const nextMemory = textarea?.value.trim() ?? "";
    const previousMemory = memoryText;
    memoryText = nextMemory;
    if (!persistMemory()) {
      memoryText = previousMemory;
      return;
    }
    if (conversation.length > 0) conversation[0] = createSystemMessage();
    close();
    showNotice("NEXIOR memory saved on this device.");
  });
  backdrop.addEventListener("click", (event) => {
    if (event.target === backdrop) close();
  });

  document.addEventListener("keydown", onEscape);
  document.body.appendChild(backdrop);
  textarea?.focus();
}

function installModelPicker() {
  const rightTools = document.querySelector<HTMLElement>(".composer-right-tools");
  if (!rightTools || document.querySelector("#nexior-model-picker")) return;

  const picker = document.createElement("div");
  picker.className = "nexior-model-picker";
  picker.id = "nexior-model-picker";

  const trigger = document.createElement("button");
  trigger.type = "button";
  trigger.className = "nexior-model-trigger";
  trigger.id = "nexior-model-trigger";
  trigger.setAttribute("aria-haspopup", "true");
  trigger.setAttribute("aria-expanded", "false");
  trigger.setAttribute("aria-controls", "nexior-model-menu");
  trigger.title = "Choose the NEXIOR model for your next message";

  const triggerLabel = document.createElement("span");
  triggerLabel.className = "nexior-model-trigger-label";
  triggerLabel.textContent = "MODEL";
  const triggerValue = document.createElement("strong");
  triggerValue.className = "nexior-model-trigger-value";
  const chevron = document.createElement("span");
  chevron.className = "nexior-model-chevron";
  chevron.textContent = "⌄";
  trigger.append(triggerLabel, triggerValue, chevron);

  const menu = document.createElement("div");
  menu.className = "nexior-model-menu";
  menu.id = "nexior-model-menu";
  menu.setAttribute("role", "menu");
  menu.hidden = true;

  for (const profile of MODEL_PROFILES) {
    const option = document.createElement("button");
    option.type = "button";
    option.className = "nexior-model-option";
    option.dataset.modelId = profile.id;
    option.setAttribute("role", "menuitemradio");

    const copy = document.createElement("span");
    copy.className = "nexior-model-option-copy";
    const name = document.createElement("strong");
    name.textContent = profile.label;
    const description = document.createElement("small");
    description.textContent = profile.description;
    const status = document.createElement("small");
    status.className = "nexior-model-option-status";
    copy.append(name, description, status);

    const check = document.createElement("span");
    check.className = "nexior-model-check";
    check.textContent = "✓";
    option.append(copy, check);

    option.addEventListener("click", () => {
      selectedModelId = profile.id;
      persistSelectedModel();
      if (conversation.length > 0) conversation[0] = createSystemMessage();
      renderModelPicker();
      closeMenu();
      showNotice(`${profile.label} selected. It will be used for your next message.`);
    });

    menu.appendChild(option);
  }

  const refresh = document.createElement("button");
  refresh.type = "button";
  refresh.className = "nexior-model-refresh";
  refresh.textContent = "↻  Refresh Ollama model list";
  refresh.addEventListener("click", () => {
    closeMenu();
    void refreshOllamaStatus(true);
  });
  menu.appendChild(refresh);

  function openMenu() {
    menu.hidden = false;
    trigger.setAttribute("aria-expanded", "true");
  }

  function closeMenu() {
    menu.hidden = true;
    trigger.setAttribute("aria-expanded", "false");
  }

  trigger.addEventListener("click", () => {
    if (menu.hidden) openMenu();
    else closeMenu();
  });

  document.addEventListener("click", (event) => {
    if (!picker.contains(event.target as Node)) closeMenu();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !menu.hidden) {
      closeMenu();
      trigger.focus();
    }
  });

  picker.append(trigger, menu);
  rightTools.insertBefore(picker, rightTools.firstChild);
  renderModelPicker();
}

function renderModelPicker() {
  const triggerValue = document.querySelector<HTMLElement>(".nexior-model-trigger-value");
  const trigger = document.querySelector<HTMLButtonElement>("#nexior-model-trigger");
  const currentModel = getModel();

  if (triggerValue) triggerValue.textContent = currentModel.label;
  if (trigger) {
    trigger.title = `${currentModel.label}. ${modelAvailabilityText(currentModel)}.`;
    trigger.disabled = isThinking;
  }

  document.querySelectorAll<HTMLButtonElement>(".nexior-model-option").forEach((option) => {
    const profile = getModelProfile(option.dataset.modelId ?? "");
    const selected = profile.id === selectedModelId;
    const status = option.querySelector<HTMLElement>(".nexior-model-option-status");
    option.classList.toggle("selected", selected);
    option.setAttribute("aria-checked", String(selected));
    if (status) status.textContent = modelAvailabilityText(profile);
  });
}

function installExtraStyles() {
  if (document.querySelector("#nexior-feature-styles")) return;

  const style = document.createElement("style");
  style.id = "nexior-feature-styles";
  style.textContent = `
    .nexior-history-item{display:flex;align-items:center;gap:5px;width:100%;min-width:0;margin:3px 0;padding:2px 4px;border-radius:8px;transition:background .15s ease}
    .nexior-history-item:hover,.nexior-history-item.active{background:rgba(255,255,255,.055)}
    .nexior-history-open{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;border:0;background:transparent;color:var(--text-secondary,#b7b5b0);text-align:left;padding:8px 7px;font:inherit;font-size:12px;cursor:pointer}
    .nexior-history-item.active .nexior-history-open{color:var(--text,#f4f1eb)}
    .nexior-history-actions{display:flex;gap:2px;opacity:0;transition:opacity .15s ease}
    .nexior-history-item:hover .nexior-history-actions,.nexior-history-item:focus-within .nexior-history-actions{opacity:1}
    .nexior-history-action{width:25px;height:25px;border:0;border-radius:6px;background:transparent;color:var(--text-secondary,#aaa);font-size:15px;cursor:pointer}
    .nexior-history-action:hover{background:rgba(255,255,255,.1);color:var(--text,#fff)}
    .nexior-history-action.delete:hover{color:#ff7777}
    .history-empty[hidden]{display:none!important}
    .nexior-model-picker{position:relative;z-index:20;flex-shrink:0}
    .nexior-model-trigger{height:32px;max-width:260px;display:flex;align-items:center;gap:7px;padding:0 9px;border:1px solid #51463b;border-radius:7px;background:#302b26;color:#ddd2c7;font:inherit;cursor:pointer;transition:background .16s,border-color .16s}
    .nexior-model-trigger:hover,.nexior-model-trigger[aria-expanded="true"]{border-color:#a66a43;background:#3b3028}
    .nexior-model-trigger-label{color:#a99b8c;font-size:8px;font-weight:750;letter-spacing:1px}
    .nexior-model-trigger-value{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#f0a06c;font-size:9px;font-weight:800;letter-spacing:.35px}
    .nexior-model-chevron{color:#a99b8c;font-size:13px;line-height:1}
    .nexior-model-menu{position:absolute;right:0;bottom:calc(100% + 10px);width:292px;padding:6px;border:1px solid #514940;border-radius:11px;background:#242321;color:#eee;box-shadow:0 14px 38px #0009;animation:nexior-menu-in .14s ease both}
    .nexior-model-menu[hidden]{display:none!important}
    @keyframes nexior-menu-in{from{opacity:0;transform:translateY(5px)}to{opacity:1;transform:translateY(0)}}
    .nexior-model-option{width:100%;display:flex;align-items:center;justify-content:space-between;gap:12px;padding:10px;border:1px solid transparent;border-radius:7px;background:transparent;color:#e9e4de;text-align:left;cursor:pointer}
    .nexior-model-option:hover{background:#33302b}
    .nexior-model-option.selected{border-color:#765039;background:#382d25}
    .nexior-model-option-copy{min-width:0;display:flex;flex-direction:column;gap:4px}
    .nexior-model-option-copy strong{font-size:10px;font-weight:750;letter-spacing:.45px}
    .nexior-model-option-copy small{color:#a59d93;font-size:9px;line-height:1.35}
    .nexior-model-option-copy .nexior-model-option-status{color:#d6a17d}
    .nexior-model-check{width:15px;flex-shrink:0;color:#f28b4c;font-size:13px;text-align:center;opacity:0}
    .nexior-model-option.selected .nexior-model-check{opacity:1}
    .nexior-model-refresh{width:100%;margin-top:5px;padding:9px 10px;border:0;border-top:1px solid #45413b;border-radius:0 0 7px 7px;background:transparent;color:#d7b79d;text-align:left;font-size:10px;cursor:pointer}
    .nexior-model-refresh:hover{background:#33302b}
    .assistant-mode .mode-dot.online{background:#6bc58a;box-shadow:0 0 8px #6bc58a66}
    .assistant-mode .mode-dot.offline{background:#d77967;box-shadow:0 0 8px #d7796766}
    .stop-button{height:34px;padding:0 12px;border:1px solid #765043;border-radius:8px;background:#342724;color:#f0b19a;font-size:11px;font-weight:700;cursor:pointer}
    .stop-button:hover{background:#493029}
    .stop-button[hidden]{display:none!important}
    .nexior-modal-backdrop{position:fixed;inset:0;z-index:10000;display:grid;place-items:center;padding:22px;background:rgba(0,0,0,.68);backdrop-filter:blur(8px)}
    .nexior-modal{width:min(590px,100%);padding:26px;border:1px solid rgba(255,255,255,.12);border-radius:16px;background:#222220;color:#f1f0ec;box-shadow:0 24px 90px rgba(0,0,0,.5)}
    .nexior-modal-heading{display:flex;justify-content:space-between;align-items:flex-start;gap:15px}
    .nexior-modal-eyebrow{margin:0 0 7px;color:#f28a36;font-size:10px;font-weight:700;letter-spacing:1.8px}
    .nexior-modal h2{margin:0;font-size:22px;font-weight:650}
    .nexior-modal-close{width:30px;height:30px;border:0;border-radius:7px;background:transparent;color:#aaa;font-size:23px;cursor:pointer}
    .nexior-modal-close:hover{background:rgba(255,255,255,.08);color:white}
    .nexior-modal-description{margin:15px 0 20px;color:#aaa;font-size:13px;line-height:1.6}
    .nexior-memory-label{display:block;margin-bottom:8px;color:#aaa;font-size:10px;font-weight:700;letter-spacing:1.2px}
    .nexior-memory-input{display:block;width:100%;min-height:190px;resize:vertical;box-sizing:border-box;padding:13px;border:1px solid #484743;border-radius:9px;outline:none;background:#191918;color:#eee;font:inherit;font-size:13px;line-height:1.6}
    .nexior-memory-input:focus{border-color:#e47c2c}
    .nexior-memory-footer{display:flex;justify-content:space-between;align-items:center;gap:12px;margin-top:15px}
    .nexior-memory-count{color:#777;font-size:11px}
    .nexior-modal-buttons{display:flex;gap:8px;flex-wrap:wrap;justify-content:flex-end}
    .nexior-modal-buttons button{padding:9px 12px;border:1px solid #494844;border-radius:7px;background:#2b2a28;color:#ddd;font:inherit;font-size:12px;cursor:pointer}
    .nexior-modal-buttons button:hover{background:#383733}
    .nexior-modal-buttons .nexior-memory-save{border-color:#e47c2c;background:#e47c2c;color:#171513;font-weight:700}
    .nexior-modal-buttons .nexior-memory-save:hover{background:#f39448}
    .nexior-notice{position:fixed;right:22px;bottom:22px;z-index:11000;max-width:min(420px,calc(100vw - 44px));padding:12px 16px;border:1px solid rgba(255,255,255,.12);border-radius:9px;background:#292825;color:#eee;font-size:12px;line-height:1.5;box-shadow:0 8px 30px rgba(0,0,0,.35)}
    @media(max-width:700px){.nexior-model-trigger{gap:5px;max-width:180px;padding:0 6px}.nexior-model-trigger-label{display:none}.nexior-model-menu{width:min(292px,calc(100vw - 82px))}.nexior-modal{padding:19px}.nexior-memory-footer{align-items:flex-start;flex-direction:column}.nexior-modal-buttons{width:100%}.nexior-modal-buttons button{flex:1}}
  `;
  document.head.appendChild(style);
}

function initialize() {
  if (!input || !form || !messages || !welcome) {
    console.error("NEXIOR could not initialize: a required chat element is missing from index.html.");
    return;
  }

  installExtraStyles();
  installModelPicker();
  createConversation();
  messages.setAttribute("role", "list");
  messages.setAttribute("aria-live", "polite");
  renderChatHistory();
  updateOllamaStatusUI();
  void refreshOllamaStatus();

  const splash = document.querySelector<HTMLElement>("#splash-screen");
  if (splash) window.setTimeout(() => splash.classList.add("hidden"), 3000);

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    void sendMessage();
  });

  stopButton?.addEventListener("click", stopGeneration);

  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      form.requestSubmit();
    }
  });

  input.addEventListener("input", () => {
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 180)}px`;
  });

  document.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
      event.preventDefault();
      startNewChat();
    }
    if (event.key === "Escape" && isThinking) stopGeneration();
  });

  newChatButton?.addEventListener("click", () => startNewChat());
  settingsButton?.addEventListener("click", openMemoryEditor);

  document.querySelectorAll<HTMLElement>(".suggestion-card").forEach((card) => {
    card.addEventListener("click", () => {
      const suggestion = card.dataset.prompt ?? card.textContent?.trim() ?? "";
      input.value = suggestion;
      input.focus();
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });
  });

  document.querySelectorAll<HTMLButtonElement>(".nav-item").forEach((item) => {
    if (item.dataset.page !== "chat") {
      item.disabled = true;
      item.title = "This workspace section is not connected in this build yet.";
      item.setAttribute("aria-disabled", "true");
    }
  });

  document.querySelectorAll<HTMLButtonElement>(".composer-tool").forEach((button) => {
    button.disabled = true;
    button.title = `${button.title || "This tool"} is not connected in this build yet.`;
  });

  const composerMode = document.querySelector<HTMLButtonElement>(".composer-mode");
  if (composerMode) {
    composerMode.disabled = true;
    composerMode.title = "Chat mode only. Native Blender control is not connected in this build.";
  }
}

initialize();
