import { PipecatClient, RTVIEvent } from '@pipecat-ai/client-js';
import { SmallWebRTCTransport } from '@pipecat-ai/small-webrtc-transport';
import * as codePanel from './panels/code-panel.js';
import * as whiteboardPanel from './panels/whiteboard-panel.js';

const SERVER_URL = 'http://localhost:7860';

const ROUND_TYPE_PANEL = {
  dsa: codePanel,
  system_design: whiteboardPanel,
};

const setupScreen = document.getElementById('setup-screen');
const interviewScreen = document.getElementById('interview-screen');
const reportScreen = document.getElementById('report-screen');

const companyInput = document.getElementById('company');
const roundTypeSelect = document.getElementById('round-type');
const durationInput = document.getElementById('duration');
const startBtn = document.getElementById('start-btn');
const setupError = document.getElementById('setup-error');

const roundLabel = document.getElementById('round-label');
const timerEl = document.getElementById('timer');
const roomBody = document.getElementById('room-body');
const sidePanel = document.getElementById('side-panel');
const interviewerRing = document.getElementById('interviewer-ring');
const candidateRing = document.getElementById('candidate-ring');
const captionText = document.getElementById('caption-text');
const muteBtn = document.getElementById('mute-btn');
const transcriptToggleBtn = document.getElementById('transcript-toggle-btn');
const transcriptDrawer = document.getElementById('transcript-drawer');
const closeDrawerBtn = document.getElementById('close-drawer-btn');
const transcriptEl = document.getElementById('transcript');
const endEarlyBtn = document.getElementById('end-early-btn');

const reportContent = document.getElementById('report-content');
const restartBtn = document.getElementById('restart-btn');

let client = null;
let sessionId = null;
let deadline = null;
let timerHandle = null;
let activePanel = null;
let micEnabled = true;

function showScreen(screen) {
  for (const s of [setupScreen, interviewScreen, reportScreen]) s.hidden = true;
  screen.hidden = false;
}

async function loadRoundTypes() {
  const res = await fetch(`${SERVER_URL}/api/round_types`);
  const types = await res.json();
  roundTypeSelect.innerHTML = types
    .map((t) => `<option value="${t.value}">${t.label}</option>`)
    .join('');
}

function setCaption(text, speaker) {
  captionText.textContent = text;
  interviewerRing.classList.toggle('active', speaker === 'interviewer');
  candidateRing.classList.toggle('active', speaker === 'candidate');
}

function addTranscriptEntry(role, text) {
  const div = document.createElement('div');
  div.className = `msg ${role}`;
  div.innerHTML = `<span class="role">${role}</span>${escapeHtml(text)}`;
  transcriptEl.appendChild(div);
  transcriptEl.scrollTop = transcriptEl.scrollHeight;
}

function escapeHtml(str) {
  const div = document.createElement('div');
  div.textContent = str;
  return div.innerHTML;
}

function formatTime(totalSeconds) {
  const s = Math.max(0, Math.round(totalSeconds));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}:${r.toString().padStart(2, '0')}`;
}

function startTimer(minutes) {
  deadline = Date.now() + minutes * 60 * 1000;
  if (timerHandle) clearInterval(timerHandle);
  tickTimer();
  timerHandle = setInterval(tickTimer, 1000);
}

function tickTimer() {
  const secondsLeft = (deadline - Date.now()) / 1000;
  timerEl.textContent = formatTime(secondsLeft);
  timerEl.classList.toggle('low', secondsLeft <= 5 * 60);
  if (secondsLeft <= 0) clearInterval(timerHandle);
}

function mountPanelForRound(roundType) {
  unmountActivePanel();
  const panel = ROUND_TYPE_PANEL[roundType];
  if (!panel) {
    roomBody.classList.remove('split');
    sidePanel.hidden = true;
    return;
  }
  roomBody.classList.add('split');
  sidePanel.hidden = false;
  panel.mount(sidePanel);
  activePanel = panel;
}

function unmountActivePanel() {
  if (activePanel) {
    activePanel.destroy();
    activePanel = null;
  }
  sidePanel.innerHTML = '';
}

startBtn.addEventListener('click', async () => {
  const company = companyInput.value.trim();
  if (!company) {
    setupError.textContent = 'Please enter a company name.';
    return;
  }
  setupError.textContent = '';
  startBtn.disabled = true;
  startBtn.textContent = 'Starting...';

  try {
    const roundType = roundTypeSelect.value;
    const durationMinutes = Number(durationInput.value) || 45;

    client = new PipecatClient({
      transport: new SmallWebRTCTransport(),
      enableMic: true,
      enableCam: false,
      callbacks: {
        onConnected: () => {
          startBtn.disabled = false;
          startBtn.textContent = 'Start Interview';
          roundLabel.textContent = `${company} -- ${roundTypeSelect.selectedOptions[0].text}`;
          transcriptEl.innerHTML = '';
          transcriptDrawer.hidden = true;
          micEnabled = true;
          muteBtn.textContent = '🎤 Mute';
          muteBtn.classList.remove('muted');
          mountPanelForRound(roundType);
          startTimer(durationMinutes);
          showScreen(interviewScreen);
          setCaption('Connecting...', null);
        },
        onDisconnected: () => {
          if (timerHandle) clearInterval(timerHandle);
          unmountActivePanel();
          finishInterview();
        },
        onBotStartedSpeaking: () => {
          setCaption('Interviewer is speaking...', 'interviewer');
        },
        onBotStoppedSpeaking: () => {
          setCaption("Listening -- speak whenever you're ready.", null);
        },
        onUserStartedSpeaking: () => {
          setCaption('Listening to you...', 'candidate');
        },
        onUserTranscript: (data) => {
          if (data.final) addTranscriptEntry('candidate', data.text);
        },
        onBotTranscript: (data) => {
          addTranscriptEntry('interviewer', data.text);
          setCaption(data.text, 'interviewer');
        },
        onError: (error) => {
          console.error('Pipecat error:', error);
          setCaption('Something went wrong -- check the console.', null);
        },
        onServerMessage: (data) => {
          if (data?.type === 'question') activePanel?.showQuestion?.(data);
        },
      },
    });

    // PipecatClient does not auto-attach the bot's remote audio track --
    // the app has to listen for it and play it explicitly.
    client.on(RTVIEvent.TrackStarted, (track, participant) => {
      if (participant?.local || track.kind !== 'audio') return;
      const audio = document.createElement('audio');
      audio.autoplay = true;
      audio.srcObject = new MediaStream([track]);
      document.body.appendChild(audio);
    });

    const startResult = await client.startBot({
      endpoint: `${SERVER_URL}/start`,
      requestData: {
        transport: 'webrtc',
        enableDefaultIceServers: true,
        body: { company, round_type: roundType, duration_minutes: durationMinutes },
      },
    });
    sessionId = startResult?.sessionId ?? null;

    await client.connect(startResult);
  } catch (err) {
    console.error('Connection error:', err);
    setupError.textContent = 'Failed to start interview. Is the bot server running, and did you allow microphone access?';
    startBtn.disabled = false;
    startBtn.textContent = 'Start Interview';
  }
});

muteBtn.addEventListener('click', () => {
  if (!client) return;
  micEnabled = !micEnabled;
  client.enableMic(micEnabled);
  muteBtn.textContent = micEnabled ? '🎤 Mute' : '🔇 Unmute';
  muteBtn.classList.toggle('muted', !micEnabled);
});

transcriptToggleBtn.addEventListener('click', () => {
  transcriptDrawer.hidden = !transcriptDrawer.hidden;
});

closeDrawerBtn.addEventListener('click', () => {
  transcriptDrawer.hidden = true;
});

endEarlyBtn.addEventListener('click', async () => {
  if (!client) return;
  endEarlyBtn.disabled = true;
  setCaption('Ending interview and generating feedback (this can take a few minutes)...', null);
  await client.disconnect();
});

async function finishInterview() {
  setCaption('Interview complete. Generating your feedback report (this can take a few minutes)...', null);
  const reportMarkdown = await fetchReportWithRetry();
  reportContent.innerHTML = renderMarkdown(reportMarkdown || '_No report was generated._');
  showScreen(reportScreen);
  endEarlyBtn.disabled = false;
}

async function fetchReportWithRetry() {
  if (!sessionId) return null;
  // qwen3.5's thinking mode for the report can take 1-3+ minutes; poll for
  // up to ~8 minutes (96 attempts * 5s) before giving up.
  for (let attempt = 0; attempt < 96; attempt++) {
    try {
      const res = await fetch(`${SERVER_URL}/api/interview/report/${sessionId}`);
      if (res.ok) {
        const data = await res.json();
        return data.report_markdown;
      }
    } catch (err) {
      console.error('Report fetch error:', err);
    }
    await new Promise((r) => setTimeout(r, 5000));
  }
  return null;
}

restartBtn.addEventListener('click', () => {
  client = null;
  sessionId = null;
  companyInput.value = '';
  startBtn.disabled = false;
  startBtn.textContent = 'Start Interview';
  endEarlyBtn.disabled = false;
  showScreen(setupScreen);
});

// Minimal markdown -> HTML renderer (headings, bold/italic, lists, paragraphs).
function renderMarkdown(md) {
  const lines = md.split('\n');
  let html = '';
  let inList = false;

  const inline = (text) =>
    escapeHtml(text)
      .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
      .replace(/\*(.+?)\*/g, '<em>$1</em>')
      .replace(/`(.+?)`/g, '<code>$1</code>');

  for (const raw of lines) {
    const line = raw.trimEnd();
    const heading = line.match(/^(#{1,6})\s+(.*)/);
    const listItem = line.match(/^[-*]\s+(.*)/);

    if (heading) {
      if (inList) { html += '</ul>'; inList = false; }
      const level = heading[1].length;
      html += `<h${level}>${inline(heading[2])}</h${level}>`;
    } else if (listItem) {
      if (!inList) { html += '<ul>'; inList = true; }
      html += `<li>${inline(listItem[1])}</li>`;
    } else if (line.trim() === '') {
      if (inList) { html += '</ul>'; inList = false; }
    } else {
      if (inList) { html += '</ul>'; inList = false; }
      html += `<p>${inline(line)}</p>`;
    }
  }
  if (inList) html += '</ul>';
  return html;
}

loadRoundTypes();
