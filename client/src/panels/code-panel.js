// CodeMirror 6 code panel for the DSA round -- a private scratchpad. Nothing
// typed here is ever sent anywhere; it's purely for the candidate to think
// out loud against while talking through their approach.
import { EditorView, basicSetup } from 'codemirror';
import { Compartment, EditorState } from '@codemirror/state';
import { python } from '@codemirror/lang-python';
import { javascript } from '@codemirror/lang-javascript';
import { java } from '@codemirror/lang-java';
import { cpp } from '@codemirror/lang-cpp';
import { oneDark } from '@codemirror/theme-one-dark';

const LANGUAGES = {
  python: { label: 'Python', extension: python, stub: 'def solve():\n    pass\n' },
  javascript: { label: 'JavaScript', extension: javascript, stub: 'function solve() {\n\n}\n' },
  java: { label: 'Java', extension: java, stub: 'class Solution {\n    void solve() {\n\n    }\n}\n' },
  cpp: { label: 'C++', extension: cpp, stub: 'void solve() {\n\n}\n' },
};

const languageCompartment = new Compartment();

let view = null;
let questionEl = null;

export function mount(container) {
  destroy();
  container.innerHTML = '';

  const wrapper = document.createElement('div');
  wrapper.className = 'code-panel';

  questionEl = document.createElement('div');
  questionEl.className = 'code-panel-question';
  questionEl.hidden = true;

  const toolbar = document.createElement('div');
  toolbar.className = 'code-panel-toolbar';
  const dots = document.createElement('div');
  dots.className = 'code-panel-dots';
  dots.innerHTML = '<span></span><span></span><span></span>';
  toolbar.appendChild(dots);
  const select = document.createElement('select');
  select.className = 'code-panel-lang';
  for (const [value, { label }] of Object.entries(LANGUAGES)) {
    const option = document.createElement('option');
    option.value = value;
    option.textContent = label;
    select.appendChild(option);
  }
  toolbar.appendChild(select);

  const editorHost = document.createElement('div');
  editorHost.className = 'code-panel-editor';

  wrapper.appendChild(questionEl);
  wrapper.appendChild(toolbar);
  wrapper.appendChild(editorHost);
  container.appendChild(wrapper);

  view = new EditorView({
    state: EditorState.create({
      doc: LANGUAGES.python.stub,
      extensions: [basicSetup, oneDark, languageCompartment.of(python())],
    }),
    parent: editorHost,
  });

  select.addEventListener('change', () => {
    const lang = LANGUAGES[select.value];
    view.dispatch({
      effects: languageCompartment.reconfigure(lang.extension()),
      changes: { from: 0, to: view.state.doc.length, insert: lang.stub },
    });
  });
}

export function showQuestion(question) {
  if (!questionEl) return;
  if (!question) {
    questionEl.hidden = true;
    questionEl.innerHTML = '';
    return;
  }
  questionEl.hidden = false;
  const link = question.source_url
    ? `<a href="${question.source_url}" target="_blank" rel="noopener noreferrer">Open &amp; submit on LeetCode &#8599;</a>`
    : '';
  questionEl.innerHTML = `<p class="code-panel-question-text">${escapeHtml(question.text)}</p>${link}`;
}

function escapeHtml(str) {
  const div = document.createElement('div');
  div.textContent = str;
  return div.innerHTML;
}

export function destroy() {
  if (view) {
    view.destroy();
    view = null;
  }
  questionEl = null;
}
