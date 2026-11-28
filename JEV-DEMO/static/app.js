const form = document.getElementById('compare-form');
const statusEl = document.getElementById('status');
const runButton = document.getElementById('runButton');
const historyEl = document.getElementById('history');
const questionListEl = document.getElementById('questionList');
const addQuestionButton = document.getElementById('addQuestionButton');

const elements = {
  speedWinner: document.getElementById('speed-winner'),
  speedText: document.getElementById('speed-text'),
  costDelta: document.getElementById('cost-delta'),
  costText: document.getElementById('cost-text'),
  throughput: document.getElementById('throughput'),
  jevAvgLatency: document.getElementById('jev-avg-latency'),
  openaiAvgLatency: document.getElementById('openai-avg-latency'),
  jevCost: document.getElementById('jev-cost'),
  openaiCost: document.getElementById('openai-cost'),
  jevTokens: document.getElementById('jev-tokens'),
  openaiTokens: document.getElementById('openai-tokens'),
  jevSuccess: document.getElementById('jev-success'),
  openaiSuccess: document.getElementById('openai-success'),
  jevText: document.getElementById('jev-text'),
  openaiText: document.getElementById('openai-text'),
  jevBar: document.getElementById('jev-bar'),
  openaiBar: document.getElementById('openai-bar'),
};

function formatMs(value) {
  if (value == null || Number.isNaN(Number(value))) return '-';
  return `${Number(value).toFixed(0)} ms`;
}

function formatCurrency(value) {
  if (value == null || Number.isNaN(Number(value))) return '-';
  return `$${Number(value).toFixed(6)}`;
}

function formatNumber(value) {
  if (value == null || Number.isNaN(Number(value))) return '-';
  return Number(value).toFixed(1);
}

function setStatus(message, isError = false) {
  statusEl.textContent = message;
  statusEl.classList.toggle('error', isError);
}

function parseCommaOrLineValues(rawValue) {
  return rawValue
    .split(/[\n,]/g)
    .map((value) => value.trim())
    .filter(Boolean);
}

function parseLineValues(rawValue) {
  return rawValue
    .split(/\n/g)
    .map((value) => value.trim())
    .filter(Boolean);
}

function parseChoiceCriteria(rawValue) {
  const criteria = {};
  for (const line of rawValue.split(/\n/g)) {
    const cleaned = line.trim();
    if (!cleaned) continue;
    const separatorIndex = cleaned.indexOf(':');
    if (separatorIndex === -1) continue;
    const key = cleaned.slice(0, separatorIndex).trim();
    const value = cleaned.slice(separatorIndex + 1).trim();
    if (!key || !value) continue;
    criteria[key] = value;
  }
  return criteria;
}

function questionCardTemplate(index) {
  return `
    <article class="question-card" data-question-index="${index}">
      <div class="question-card-head">
        <strong>Question ${index + 1}</strong>
        <button type="button" class="ghost remove-question">Remove</button>
      </div>
      <div class="grid">
        <label>
          Key
          <input class="q-key" type="text" value="question_${index + 1}" />
        </label>
        <label>
          Type
          <select class="q-type">
            <option value="choice" selected>choice</option>
            <option value="noul">noul</option>
            <option value="score">score</option>
          </select>
        </label>
      </div>
      <label>
        Instructions
        <textarea class="q-instructions" rows="2">Classify the ticket into exactly one label.</textarea>
      </label>

      <section class="q-choice primitive-section">
        <label>
          Labels (comma or new-line separated)
          <textarea class="q-labels" rows="3">Billing, Technical Issue, Account Access, Feature Request, Other</textarea>
        </label>
        <label>
          Criteria details (optional, one per line as Label: Description)
          <textarea class="q-choice-criteria" rows="4">Billing: Payment, invoicing, refund, or subscription questions.
Technical Issue: Bugs, errors, crashes, or broken behavior.
Account Access: Login, reset, permissions, or account recovery.
Feature Request: Requests for new capability or enhancement.
Other: Anything outside the categories above.</textarea>
        </label>
      </section>

      <section class="q-noul primitive-section hidden">
        <div class="grid">
          <label>
            True criteria
            <input class="q-true" type="text" value="Reversible or low-impact, and clearly within the stated task." />
          </label>
          <label>
            False criteria
            <input class="q-false" type="text" value="Destructive, irreversible, or broader than the task requires." />
          </label>
        </div>
      </section>

      <section class="q-score primitive-section hidden">
        <label>
          Ordered criteria (one per line)
          <textarea class="q-score-criteria" rows="4">Low priority
Medium priority
High priority</textarea>
        </label>
      </section>
    </article>
  `;
}

function toggleQuestionCardFields(card) {
  const type = card.querySelector('.q-type').value;
  card.querySelector('.q-choice').classList.toggle('hidden', type !== 'choice');
  card.querySelector('.q-noul').classList.toggle('hidden', type !== 'noul');
  card.querySelector('.q-score').classList.toggle('hidden', type !== 'score');
}

function renumberQuestionCards() {
  const cards = questionListEl.querySelectorAll('.question-card');
  cards.forEach((card, index) => {
    card.dataset.questionIndex = `${index}`;
    const title = card.querySelector('.question-card-head strong');
    if (title) title.textContent = `Question ${index + 1}`;
  });
}

function addQuestionCard() {
  const index = questionListEl.querySelectorAll('.question-card').length;
  const wrapper = document.createElement('div');
  wrapper.innerHTML = questionCardTemplate(index).trim();
  const card = wrapper.firstElementChild;
  questionListEl.append(card);

  const typeSelect = card.querySelector('.q-type');
  typeSelect.addEventListener('change', () => toggleQuestionCardFields(card));

  card.querySelector('.remove-question').addEventListener('click', () => {
    card.remove();
    renumberQuestionCards();
  });

  toggleQuestionCardFields(card);
}

function collectQuestions() {
  const cards = questionListEl.querySelectorAll('.question-card');
  const questions = [];

  cards.forEach((card) => {
    const type = card.querySelector('.q-type').value;
    const question = {
      key: card.querySelector('.q-key').value.trim(),
      type,
      instructions: card.querySelector('.q-instructions').value.trim(),
      labels: parseCommaOrLineValues(card.querySelector('.q-labels').value),
      choice_criteria: parseChoiceCriteria(card.querySelector('.q-choice-criteria').value),
      true_criteria: card.querySelector('.q-true').value.trim(),
      false_criteria: card.querySelector('.q-false').value.trim(),
      score_criteria: parseLineValues(card.querySelector('.q-score-criteria').value),
    };
    questions.push(question);
  });

  return questions;
}

function validateQuestions(questions) {
  if (questions.length < 1) {
    return 'Add at least one question.';
  }

  const usedKeys = new Set();
  for (const question of questions) {
    if (!question.key) {
      return 'Every question needs a key.';
    }
    if (usedKeys.has(question.key)) {
      return `Duplicate question key: ${question.key}`;
    }
    usedKeys.add(question.key);

    if (!question.instructions) {
      return `Question ${question.key} needs instructions.`;
    }

    if (question.type === 'choice' && question.labels.length < 2) {
      return `Question ${question.key} needs at least 2 labels.`;
    }

    if (question.type === 'noul' && (!question.true_criteria || !question.false_criteria)) {
      return `Question ${question.key} needs both true and false criteria.`;
    }

    if (question.type === 'score' && question.score_criteria.length < 1) {
      return `Question ${question.key} needs at least 1 score criterion.`;
    }
  }

  return null;
}

function averageLatency(summary) {
  return summary?.latency_ms_avg ?? null;
}

function updateBars(jevLatency, openaiLatency) {
  const maxLatency = Math.max(jevLatency || 0, openaiLatency || 0, 1);
  elements.jevBar.style.width = `${((jevLatency || 0) / maxLatency) * 100}%`;
  elements.openaiBar.style.width = `${((openaiLatency || 0) / maxLatency) * 100}%`;
}

function addHistoryItem(result) {
  const item = document.createElement('article');
  item.className = 'history-item';

  const jev = result.results.jev;
  const openai = result.results.openai;
  const summary = result.summary;

  item.innerHTML = `
    <div>
      <strong>${new Date().toLocaleTimeString()}</strong>
      <small>${result.runs} trial(s)</small>
    </div>
    <div>
      <strong>JEV ${formatMs(jev.latency_ms_avg)}</strong>
      <small>Cost ${formatCurrency(jev.cost_avg)} | Tokens ${formatNumber(jev.tokens_avg)}</small>
    </div>
    <div>
      <strong>OpenAI ${formatMs(openai.latency_ms_avg)}</strong>
      <small>Speed delta ${summary.latency_speedup_pct == null ? '-' : `${summary.latency_speedup_pct.toFixed(1)}%`}</small>
    </div>
  `;

  historyEl.prepend(item);
}

function renderResult(result) {
  const jev = result.results.jev;
  const openai = result.results.openai;
  const summary = result.summary;

  const jevLatency = averageLatency(jev);
  const openaiLatency = averageLatency(openai);
  updateBars(jevLatency, openaiLatency);

  elements.jevAvgLatency.textContent = formatMs(jevLatency);
  elements.openaiAvgLatency.textContent = formatMs(openaiLatency);
  elements.jevCost.textContent = formatCurrency(jev.cost_avg);
  elements.openaiCost.textContent = formatCurrency(openai.cost_avg);
  elements.jevTokens.textContent = formatNumber(jev.tokens_avg);
  elements.openaiTokens.textContent = formatNumber(openai.tokens_avg);
  elements.jevSuccess.textContent = `${jev.success_count}/${jev.count}`;
  elements.openaiSuccess.textContent = `${openai.success_count}/${openai.count}`;
  elements.jevText.textContent = jev.runs?.[0]?.text || jev.runs?.[0]?.error || 'No response text.';
  elements.openaiText.textContent = openai.runs?.[0]?.text || openai.runs?.[0]?.error || 'No response text.';

  if (jevLatency != null && openaiLatency != null) {
    const winner = jevLatency < openaiLatency ? 'JEV' : openaiLatency < jevLatency ? 'OpenAI' : 'Tie';
    elements.speedWinner.textContent = winner;
    if (winner === 'Tie') {
      elements.speedText.textContent = `Both models landed within the same average latency over ${result.runs} run(s).`;
    } else {
      elements.speedText.textContent =
        summary.latency_speedup_pct == null
          ? 'Latency comparison is available, but the computed speedup could not be derived.'
          : `${winner} is ${Math.abs(summary.latency_speedup_pct).toFixed(1)}% faster on average over ${result.runs} run(s).`;
    }
  }

  if (summary.cost_delta_pct == null) {
    elements.costDelta.textContent = '-';
    elements.costText.textContent = 'Cost data was not returned for one or both models.';
  } else {
    elements.costDelta.textContent = `${summary.cost_delta_pct.toFixed(1)}%`;
    const costGap = summary.cost_diff ?? 0;
    const cheaperModel = costGap >= 0 ? 'JEV' : 'OpenAI';
    const absoluteGap = Math.abs(costGap);
    elements.costText.textContent = `${cheaperModel} averaged ${formatCurrency(absoluteGap)} ${costGap >= 0 ? 'less' : 'more'} than the other model.`;
  }

  const bothTokens = (jev.tokens_avg || 0) + (openai.tokens_avg || 0);
  const avgThroughput = bothTokens > 0
    ? ((jev.tokens_avg || 0) / Math.max(jevLatency || 1, 1) + (openai.tokens_avg || 0) / Math.max(openaiLatency || 1, 1)) / 2 * 1000
    : null;
  elements.throughput.textContent = avgThroughput == null ? '-' : `${avgThroughput.toFixed(2)} tok/s`;

  addHistoryItem(result);
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  setStatus('Running comparison...');
  runButton.disabled = true;

  const questions = collectQuestions();
  const validationError = validateQuestions(questions);
  if (validationError) {
    setStatus(validationError, true);
    runButton.disabled = false;
    return;
  }

  const payload = {
    prompt: document.getElementById('prompt').value.trim(),
    runs: Number(document.getElementById('runs').value),
    jev_model: document.getElementById('jevModel').value.trim(),
    openai_model: document.getElementById('openaiModel').value.trim(),
    questions,
    max_completion_tokens: Number(document.getElementById('maxCompletionTokens').value),
  };

  try {
    const response = await fetch('/api/compare', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || 'Comparison request failed');
    }

    renderResult(data);
    setStatus('Comparison finished.');
  } catch (error) {
    setStatus(error.message || 'Comparison failed.', true);
  } finally {
    runButton.disabled = false;
  }
});

addQuestionButton.addEventListener('click', addQuestionCard);

addQuestionCard();
