// Excalidraw whiteboard panel for LLD/HLD (system design) rounds -- a
// private scratchpad. Nothing drawn here is ever sent anywhere; it's purely
// for the candidate to sketch out their design while talking through it.
import React from 'react';
import { createRoot } from 'react-dom/client';
import { Excalidraw } from '@excalidraw/excalidraw';
import '@excalidraw/excalidraw/index.css';

let root = null;
let questionEl = null;

export function mount(container) {
  destroy();
  container.innerHTML = '';

  const outer = document.createElement('div');
  outer.className = 'whiteboard-panel-outer';

  questionEl = document.createElement('div');
  questionEl.className = 'whiteboard-panel-question';
  questionEl.hidden = true;
  outer.appendChild(questionEl);

  const wrapper = document.createElement('div');
  wrapper.className = 'whiteboard-panel';
  outer.appendChild(wrapper);

  container.appendChild(outer);

  root = createRoot(wrapper);
  root.render(React.createElement(Excalidraw, { theme: 'dark' }));
}

export function showQuestion(question) {
  if (!questionEl) return;
  if (!question) {
    questionEl.hidden = true;
    questionEl.textContent = '';
    return;
  }
  questionEl.hidden = false;
  questionEl.textContent = question.text;
}

export function destroy() {
  if (root) {
    root.unmount();
    root = null;
  }
  questionEl = null;
}
