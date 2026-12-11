/* Static storytelling UI. All empirical values come from data/aggregates.js. */
(() => {
  'use strict';
  const D = window.THESIS_DATA;
  if (!D) { document.getElementById('story').textContent = 'The local aggregate file could not be loaded. Please keep the complete dashboard folder together.'; return; }
  const titles = ['The question', 'The first four weeks', 'What predicts longevity?', 'Do extra features help?', 'How well can we predict?', 'What we learned'];
  const navLabels = ['Question', 'First 4 weeks', 'The signal', 'Extra features', 'Prediction', 'Findings'];
  const hashes = ['question', 'first-four-weeks', 'signal', 'extra-features', 'prediction', 'findings'];
  const modelNames = { F1_YEAR: 'Early chart + year', F3_YEAR: '+ audio characteristics', LEX_YEAR: '+ lyric summaries', H3_YEAR: 'Two-part companion' };
  // Plain-language labels map to the exact accepted specifications. H3 is separate.
  const modelGuide = {
    F1_YEAR: { label: 'Early chart + year', uses: 'Uses early chart appearances and controls for chart-entry year.' },
    F3_YEAR: { label: '+ Audio', uses: 'Adds audio and song characteristics to early chart appearances and entry year.' },
    LEX_YEAR: { label: '+ Lyric summaries', uses: 'Adds lyric summaries to the early-chart, entry-year and audio information.' },
    H3_YEAR: { label: 'Two-part companion', uses: 'Uses the lyric model’s information, separating any future presence from positive future duration.' }
  };
  const modelOrder = Object.keys(modelNames);
  const state = { stage: 0, mode: 'simple', guess: null, pattern: 'return', family: 'early', increment: 'F1_YEAR', model: 'F1_YEAR', metric: 'mae', evaluation: 'grouped', fold: 0 };
  const story = document.getElementById('story');
  const $ = (s) => document.querySelector(s);
  const f = (x, dp = 3) => Number(x).toFixed(dp);
  const num = (x) => Number(x).toLocaleString('en-GB');
  const tech = (html) => state.mode === 'technical' ? `<div class="technical">${html}</div>` : '';
  const btn = (id, text, action, value, active, cls = '') => `<button type="button" id="${id}" class="${cls}" data-action="${action}" data-value="${value}" aria-pressed="${active}">${text}</button>`;
  const sectionHead = (n, title, sub = '') => `<div class="stage-heading"><div><p class="eyebrow">${String(n).padStart(2, '0')} / ${titles[n - 1]}</p><h1 id="screen-title">${title}</h1>${sub ? `<p>${sub}</p>` : ''}</div><span class="stage-index" aria-hidden="true">${String(n).padStart(2, '0')}</span></div>`;
  const detail = (id, title, text) => `<details id="${id}" class="metric-detail"><summary>${title}</summary><p>${text}</p></details>`;
  function metricExplanation() {
    return state.metric === 'mae' ? 'MAE is the average size of a prediction error, in chart weeks. An MAE of 6.3 means predictions were off by about 6.3 chart appearances on average. It is not a promise about the error for an individual song.' : 'RMSE is also measured in chart weeks, but it gives extra weight to large mistakes. A model can improve its typical error while making bigger mistakes for a few songs, so the two measures can move in different directions.';
  }
  function barChart(items, maximum, highlighted, metric = 'mae', interactive = false) {
    const axis = Array.from({ length: 5 }, (_, i) => maximum * i / 4);
    return `<div class="bar-chart" role="${interactive ? 'group' : 'img'}" aria-label="${metric.toUpperCase()} comparison, in chart weeks. ${items.map(r => `${r.label}: ${f(r.value)}`).join('; ')}. Lower is better.">
      <div class="bar-axis">${axis.map(v => `<span>${Number.isInteger(v) ? v : f(v, 1)}</span>`).join('')}</div>
      ${items.map(r => `<${interactive ? 'button type="button" id="model-' + r.id + '" data-action="model" data-value="' + r.id + '" aria-pressed="' + (r.id === highlighted) + '"' : 'div'} class="bar-row${r.id === highlighted ? ' selected' : ''}${r.id === 'H3_YEAR' ? ' companion-row' : ''}"><span class="bar-label">${r.label}${r.sub ? `<small>${r.sub}</small>` : ''}</span><span class="bar-rail"><span class="bar-fill${r.benchmark ? ' benchmark' : ''}" style="width:${r.value / maximum * 100}%"></span></span><span class="bar-number">${f(r.value)}</span></${interactive ? 'button' : 'div'}>`).join('')}
      <div class="bar-unit">${metric === 'mae' ? 'Mean absolute error' : 'Root mean squared error'} · chart weeks <span>Lower = better</span></div>
    </div>`;
  }
  function intervalPlot(metric = 'mae') {
    const v = D.lexical[metric];
    const min = metric === 'mae' ? -0.08 : -0.30, max = metric === 'mae' ? 0.36 : 0.30;
    const pos = x => ((x - min) / (max - min) * 100);
    return `<div class="interval-plot" role="img" aria-label="95% bootstrap interval: ${f(v.low, 4)} to ${f(v.high, 4)} chart weeks; point estimate ${f(v.gain, 4)}. The interval includes zero.">
      <span class="interval-zero" style="left:${pos(0)}%"><span>Zero</span></span>
      <span class="interval-line" style="left:${pos(v.low)}%;width:${pos(v.high) - pos(v.low)}%"></span>
      <span class="interval-point" style="left:${pos(v.gain)}%"></span>
      <span class="interval-scale left">${f(min, 2)}</span><span class="interval-scale right">+${f(max, 2)} weeks</span>
    </div>${state.stage===3 ? `<p class="compact-interval-values">95% bootstrap interval: <strong>[${f(v.low,4)}, ${f(v.high,4)}] weeks</strong></p>` : `<div class="interval-summary"><div><strong>${f(v.gain, 4)}</strong><span>observed ${metric.toUpperCase()} gain · weeks</span></div><div><strong>[${f(v.low, 4)}, ${f(v.high, 4)}]</strong><span>95% bootstrap interval · weeks</span></div></div>`}<p class="plot-caption">Positive = lower error with lyric summaries. Zero = no improvement.</p>${state.mode==='technical'?`<p class="tiny-note">RMSE gain: ${f(D.lexical.rmse.gain,4)} weeks; 95% bootstrap interval [${f(D.lexical.rmse.low,4)}, ${f(D.lexical.rmse.high,4)}].</p>`:''}`;
  }
  function renderQuestion() {
    const choices = [
      ['early', 'Early chart performance', 'How often a song appears during its first four chart weeks'],
      ['audio', 'Audio characteristics', 'Properties such as energy, danceability or acousticness'],
      ['lyrics', 'Lyric characteristics', 'Summarised patterns derived from the lyrics']
    ];
    return `<section class="stage hero-grid" aria-labelledby="screen-title"><div class="hero"><span class="tag">Music × prediction</span><h1 id="screen-title">What happens<br>after a song<br><em>enters the chart?</em></h1><p class="lede">Once a song reaches the Spotify Global Top 200, can its first four weeks tell us how long it will keep coming back to the chart?</p><div class="kpis"><div class="kpi"><strong>${num(D.n)}</strong><span>eligible tracks</span></div><div class="kpi"><strong>4</strong><span>early weeks observed</span></div><div class="kpi"><strong>5–52</strong><span>future weeks predicted</span></div></div>${tech('Primary population: exact-ID-linked, outcome-eligible 550k-source tracks. One Spotify Global chart, 2017–2021. Every track has already entered the Top 200.')}</div><div class="guess-zone"><p class="eyebrow">Your starting intuition</p><h2>What do you think matters most for long-term chart persistence?</h2>${choices.map(([id, name, sub], i) => `<button type="button" id="guess-${id}" class="choice" data-action="guess" data-value="${id}" aria-pressed="${state.guess === id}"><span class="choice-no">0${i + 1}</span><span class="choice-copy"><strong>${name}</strong><small>${sub}</small></span><span class="choice-arrow" aria-hidden="true">↗</span></button>`).join('')}<div class="guess-feedback" role="status">${state.guess ? 'Your choice is saved for this visit. Let’s see what the data found.' : 'Choose a starting intuition, then start the story.'}</div><a class="lab-cta" href="chart-lab.html">Build your own chart journey <span aria-hidden="true">↗</span></a><span class="tiny-note">An interactive master’s research story · about 3–5 minutes</span></div></section>`;
  }
  function renderTimeline() {
    const early = [true, true, false, true];
    const future = Array.from({ length: 48 }, (_, i) => state.pattern === 'continuous' ? i < 11 : (i < 5 || (i >= 12 && i < 20)));
    return `<section class="stage" aria-labelledby="screen-title">${sectionHead(2, 'Observe four weeks. Count what follows.', 'A chart exit is not necessarily the end of the story.')}<div class="split"><div class="visual-surface"><div class="visual-topline"><strong>Confirmed chart entry →</strong><button type="button" id="replay" class="text-button replay" data-action="replay">Replay timeline ↻</button></div><div class="timeline-headings"><div><span class="overline">We observe</span><strong>Weeks 1–4</strong></div><span class="prediction-flag">Prediction<br>point</span><div><span class="overline">We predict</span><strong>Weeks 5–52</strong></div></div><div class="presence-timeline" role="img" aria-label="Illustrative chart presence. Three appearances during the first four weeks. ${state.pattern === 'return' ? 'In future weeks, a period of presence is followed by an absence and later presence again.' : 'In future weeks, a continuous period of presence is followed by absence.'}"><div class="early-window">${early.map((on, i) => `<div class="early-cell"><span class="presence-cell early-mark${on ? ' on' : ''}" style="--i:${i}"></span><span class="week-number">${i + 1}</span></div>`).join('')}</div><div class="prediction-line"></div><div class="future-window">${future.map((on, i) => `<span class="presence-cell future-mark${on ? ' on' : ''}" style="--i:${i}" title="Illustrative week ${i + 5}: ${on ? 'present' : 'absent'}"></span>`).join('')}</div></div><div class="timeline-ends"><span>Week 1</span><span>Week 5</span><span>Week 52</span></div><div class="window-labels"><div><strong>X = early appearances</strong><span>1 to 4 possible</span><small>Presence need not be continuous.</small></div><div><strong>Y52 = future appearances</strong><span>0 to 48 possible</span><small>A later return still counts.</small></div></div><div class="timeline-explain"><div class="legend"><span><i></i>Top-200 presence</span><span><i class="absence"></i>Absence</span></div></div><p class="tiny-note">Invented presence pattern, not an observed song. Timeline spacing is schematic.</p></div><aside class="timeline-aside"><h2 class="panel-title">What if the song disappears?</h2><div class="segmented" role="group" aria-label="Illustrative presence pattern">${btn('pattern-continuous', 'Continuous run', 'pattern', 'continuous', state.pattern === 'continuous')}${btn('pattern-return', 'Temporary disappearance', 'pattern', 'return', state.pattern === 'return')}</div><div class="context-note">${state.pattern === 'return' ? 'A later return still counts toward future chart presence. We count every future week with an appearance.' : 'Every future appearance counts during the window. The outcome is the total count, rather than how far the first continuous run lasts.'}</div><p class="support" style="margin-top:18px">The forecast starts after week four. It asks how many of the next 48 chart weeks will contain an appearance.</p>${tech('<strong>Fixed-window outcome:</strong> X counts Top-200 appearances in calendar weeks 1–4 and is categorical. Y52 counts appearances in calendar weeks 5–52, including re-entry. It is not time to first exit. Windows crossing unknown source weeks are excluded. L52 and Z are descriptive outcomes only, never predictors.')}</aside></div></section>`;
  }
  function familyEvidence() {
    if (state.family === 'early') return {
      title: 'The strongest signal is already on the chart.', body: 'The first four weeks capture observed chart response. After that information is known, the richer song-feature blocks change prediction error much less.',
      number: f(D.earlyVsMedianGain, 3), label: 'chart weeks lower MAE than the median benchmark', note: 'The MAE gain over predicting zero is modest. Early behaviour is more helpful for reducing the largest errors.',
      rows: [{ id: 'median', label: 'Median benchmark', sub: 'Predicts zero in every fold', value: D.benchmarks.median.mae, benchmark: true }, { id: 'F1_YEAR', label: state.mode === 'technical' ? 'F1_YEAR' : 'Early chart + year', value: D.grouped.F1_YEAR.mae }], selected: 'F1_YEAR'
    };
    if (state.family === 'audio') return {
      title: 'Audio adds a little after early behaviour.', body: 'Adding the selected audio and song descriptors lowers average absolute error only slightly. The measure that emphasises large mistakes gets slightly worse.',
      number: f(D.grouped.F1_YEAR.mae - D.grouped.F3_YEAR.mae, 3), label: 'chart weeks lower MAE after adding audio', note: 'This does not imply that audio characteristics are irrelevant to music success more generally.',
      rows: [{ id: 'F1_YEAR', label: 'Early chart + year', value: D.grouped.F1_YEAR.mae }, { id: 'F3_YEAR', label: '+ audio', value: D.grouped.F3_YEAR.mae }], selected: 'F3_YEAR'
    };
    return { title: 'A small lyric signal, with uncertainty.', body: 'Simple summaries of vocabulary, length, structure and repetition give a favourable point estimate. The uncertainty interval includes no improvement, and the advantage does not repeat in 2019.', number: f(D.lexical.mae.gain, 4), label: 'chart weeks lower MAE after adding lyrics', note: 'The evidence does not show a strong or consistent improvement.' };
  }
  function renderSignal() {
    const e = familyEvidence();
    return `<section class="stage" aria-labelledby="screen-title">${sectionHead(3, 'What carries the signal?', 'Explore each information family in the same comparison space.')}<div class="family-selector" role="group" aria-label="Feature family">${btn('family-early', 'Early chart behaviour', 'family', 'early', state.family === 'early')}${btn('family-audio', 'Audio characteristics', 'family', 'audio', state.family === 'audio')}${btn('family-lyrics', 'Lyric summaries', 'family', 'lyrics', state.family === 'lyrics')}</div><div class="split wide-chart"><div><h2 class="panel-title">${e.title}</h2><p class="support">${e.body}</p><div class="evidence-number">${e.number}</div><span class="evidence-label">${e.label}</span><div class="context-note">${e.note}</div>${tech(state.family === 'early' ? 'All five training-fold medians are zero. F1_YEAR includes categorical X and entry year; RMSE is 10.735 versus 14.164 chart weeks for the median benchmark. This is a predictive comparison, not a decomposition of variance or a causal feature effect.' : state.family === 'audio' ? 'F3_YEAR adds 12 accepted audio/song descriptors to F1_YEAR. RMSE changes from 10.735 to 10.837 chart weeks. Preprocessing is fitted within each training fold.' : 'LEX_YEAR adds seven lexical summaries to F3_YEAR. The interval uses 5,000 paired resamples of 276 protected components, conditional on fixed out-of-fold predictions; it excludes model-selection uncertainty.')}</div><div class="visual-surface"><div class="visual-topline"><strong>${state.family === 'lyrics' ? 'How certain is the MAE increment?' : 'Held-out average absolute error'}</strong><span>Grouped validation</span></div>${state.family === 'lyrics' ? intervalPlot() : barChart(e.rows, 8, e.selected)}<p class="plot-caption">${state.family === 'lyrics' ? 'The interval extends just below zero: there is no established uniform advantage.' : 'All compared tracks are evaluated on held-out folds. The axis starts at zero.'}</p>${state.family === 'lyrics' ? `<p class="tiny-note">MAE: ${f(D.grouped.F3_YEAR.mae)} → ${f(D.grouped.LEX_YEAR.mae)} chart weeks.</p>` : ''}</div></div></section>`;
  }
  function renderIncrement() {
    const m = state.increment, base = D.grouped.F1_YEAR, current = D.grouped[m];
    const notes = {
      F1_YEAR: ['Start with observed chart response.', 'The baseline model uses early chart appearances and chart-entry year. Now add a feature block to see how much changes.', 'No extra song-feature block has been added.'],
      F3_YEAR: ['Add audio. The change is small.', 'Average absolute error falls slightly, while RMSE becomes slightly higher. The two error measures tell a mixed story.', `≈ ${f(base.mae - current.mae, 2)} chart weeks lower MAE than early chart + year.`],
      LEX_YEAR: ['Add lyrics. A small, uncertain increment.', 'The seven lyric summaries lower MAE further, but the uncertainty interval includes zero improvement. Later-period checks do not show a stable advantage.', `${f(D.lexical.mae.gain, 4)} chart weeks lower MAE than the audio model.`]
    }[m];
    const order = modelOrder.slice(0, 3);
    return `<section class="stage" aria-labelledby="screen-title">${sectionHead(4, 'How much do extra features buy?', 'After four observed weeks, what more do song characteristics tell us?')}<div class="sequence" role="group" aria-label="Incremental feature configuration">${order.map((id, i) => btn('increment-' + id, [ 'Early chart + year', '+ Audio', '+ Lyric summaries'][i] + `<span>${state.mode === 'technical' ? id : ['Starting information', 'Add song descriptors', 'Add simple text summaries'][i]}</span>`, 'increment', id, m === id)).join('')}</div><div class="split wide-chart"><div><h2 class="panel-title">${notes[0]}</h2><p class="support">${notes[1]}</p><div class="big-stat"><strong>${f(current.mae)}</strong><span>chart weeks<br>average absolute error</span></div><div class="context-note">${notes[2]}</div>${tech('<strong>Principal sequence:</strong> F1_YEAR → F3_YEAR → LEX_YEAR, using the same outcome, estimator and frozen grouped folds. Every model includes pre-specified entry year. H3_YEAR is a separate two-part companion, not the next nested step.')}</div><div class="visual-surface"><div class="visual-topline"><strong>Each block, on the same error scale</strong><span>MAE · chart weeks</span></div>${barChart(order.map(id => ({id, label: state.mode === 'technical' ? id : modelNames[id], value:D.grouped[id].mae})), 8, m)}${m === 'LEX_YEAR' ? `<div class="mini-interval">${intervalPlot()}${tech('5,000 paired resamples; 276 protected components. These are 95% bootstrap intervals conditional on fixed out-of-fold predictions, not conventional regression confidence intervals.')}</div>` : `<div class="rule"></div><div class="rmse-inline"><span>RMSE · larger mistakes count more</span><strong>${f(base.rmse)}${m !== 'F1_YEAR' ? ' → ' + f(current.rmse) : ''}</strong></div><p class="plot-caption">${m === 'F3_YEAR' ? 'RMSE increases slightly when audio is added. A lower MAE does not mean every aspect of prediction improved.' : 'RMSE supplies a second perspective. In the next screen you can compare both measures and later entry years.'}</p>`}</div></div></section>`;
  }
  function evaluationRows() {
    const values = state.evaluation === 'grouped' ? D.grouped : D.temporal[state.evaluation];
    const items = modelOrder.map(id => ({ id, label: state.mode === 'technical' ? id : modelNames[id], sub: id === 'H3_YEAR' ? 'Companion analysis' : '', value: values[id][state.metric] }));
    if (state.evaluation === 'grouped') {
      const b = state.metric === 'mae' ? 'median' : 'mean';
      items.unshift({ id: 'benchmark', label: b === 'median' ? 'Median benchmark' : 'Mean benchmark', value: D.benchmarks[b][state.metric], benchmark: true });
    }
    return items;
  }
  function validationContent() {
    if (state.evaluation !== 'grouped') return `<div class="validation-box"><h3>Earlier entries → later entries</h3><div class="transfer-vis"><span><strong>2017–18</strong>Train · ${D.temporalN.train} tracks</span><b aria-hidden="true">→</b><span><strong>${state.evaluation}</strong>${state.evaluation === '2020' ? 'Stress test' : 'Validate'} · ${D.temporalN[state.evaluation]} tracks</span></div><p class="fold-caption">Retrospective transfer across entry years, using complete training outcomes.</p>${detail('validation-explainer', 'How is this different from deployment?', 'The fixed training cohort uses its complete future outcomes. This is not a rolling-origin simulation that restricts every training label to those already mature at each test prediction date. It tests retrospective transfer between entry-year cohorts.')}</div>`;
    return `<div class="validation-box"><h3>Train on some groups. Test on others.</h3><div class="fold-picker" role="group" aria-label="Illustrative cross-validation fold">${Array.from({length:5}, (_,i) => btn('fold-'+i, 'Fold '+(i+1), 'fold', i, state.fold === i)).join('')}</div><div class="fold-blocks" role="img" aria-label="Schematic fold ${state.fold+1}: one of five portions held out, four for training">${Array.from({length:5},(_,i)=>`<span class="${state.fold===i?'heldout':''}"></span>`).join('')}</div><p class="fold-caption">Navy = held out; grey = training. Groups stay together. Schematic, not group-size proportions.</p>${detail('validation-explainer', 'Why keep related tracks together?', 'A song should not be tested against closely related observations that effectively let the model recognise what it has learned. Known first-artist, duplicate-lyric and supported related-version groups stay on the same side of each split. Preprocessing learns from training tracks only. Full collaborator-network separation is not claimed.')}</div>`;
  }
  function hurdleContent() {
    if (state.model !== 'H3_YEAR' || state.evaluation !== 'grouped') return '';
    return `<details class="hurdle-details metric-detail" id="hurdle-details"><summary>Two parts: presence and positive duration</summary><p>Any future presence means Y52 &gt; 0, including direct continuation or later presence after an absence.</p><dl><dt>ROC-AUC</dt><dd>${f(D.h3.binary.roc_auc)}</dd><dt>PR-AUC</dt><dd>${f(D.h3.binary.pr_auc)}</dd><dt>Positive-duration MAE</dt><dd>${f(D.h3.positive.mae_positive_count,2)} chart weeks</dd><dt>Positive-duration RMSE</dt><dd>${f(D.h3.positive.rmse_positive_count,2)} chart weeks</dd><dt>Positive-duration population</dt><dd>${num(D.h3.positive.n_positive)} tracks</dd></dl><p>ROC-AUC describes how well tracks with future presence rank above those with none across thresholds. PR-AUC summarises precision and recall for future presence across thresholds.</p><p>Classification discrimination and count errors concern different tasks; they cannot be compared numerically. The combined expected-count errors are the values in the main chart.</p></details>`;
  }
  function renderPerformanceSimple() {
    const values = state.evaluation === 'grouped' ? D.grouped : D.temporal[state.evaluation];
    const current = values[state.model].mae;
    const scenarios = [
      ['grouped', 'Grouped validation', 'Related songs kept together'],
      ['2019', '2019 validation', 'Tested on a later period'],
      ['2020', '2020 stress test', 'A further time shift']
    ];
    const interpretation = state.evaluation === '2019'
      ? 'The early-chart model has the lowest error here. The small lyric advantage does not repeat.'
      : state.evaluation === '2020'
        ? 'Only 45 tracks: these point estimates are too limited for strong comparisons.'
        : 'The richer models change the error only slightly once early chart behaviour is known.';
    const fairness = state.evaluation === 'grouped'
      ? 'Tracks sharing a known first artist, exact lyrics or a supported related version were kept together across training and testing. This reduces leakage between closely connected observations.'
      : 'Models learned from 2017–2018 entrants and were evaluated on later entry cohorts. This is a retrospective transfer check using complete training outcomes, not a simulation of live deployment.';
    return `<section class="stage prediction-simple" aria-labelledby="screen-title">
      ${sectionHead(5, 'How accurate are these forecasts?')}
      <div class="prediction-headline"><div><span class="overline">${modelGuide[state.model].label} · average error</span><div class="simple-error"><span class="about">About</span><strong>${f(current,1)}</strong><span>chart weeks<small>of average error · lower is better</small></span></div></div><p>The prediction is typically several chart weeks away from the observed future presence.</p></div>
      <div class="scenario-grid" role="group" aria-label="Choose an evaluation scenario">${scenarios.map(([id,label,sub]) => btn('evaluation-'+id, `<strong>${label}</strong><span>${sub}</span>`, 'evaluation', id, state.evaluation===id, 'scenario-button')).join('')}</div>
      <div class="prediction-bottom"><div class="visual-surface simple-comparison"><div class="visual-topline"><strong>Compare average error (MAE)</strong><span>Click a model to highlight it</span></div>${barChart(modelOrder.map(id=>({id,label:modelGuide[id].label,sub:id==='H3_YEAR'?'Separate companion analysis':'',value:values[id].mae})),8,state.model,'mae',true)}</div>
      <aside class="simple-reading"><p class="model-uses" id="model-uses"><strong>${modelGuide[state.model].label}</strong>${modelGuide[state.model].uses}</p><p class="simple-interpretation${state.evaluation==='2020'?' caution':''}">${interpretation}</p>
      ${detail('metric-explainer','What does this mean?','Average error (MAE) is the average absolute difference in chart weeks. Individual errors vary; useful early signals do not make exact future duration certain.')}
      ${detail('validation-explainer','How did we make the test fair?',fairness)}</aside></div>
    </section>`;
  }
  function renderPerformance() {
    if (state.mode === 'simple') return renderPerformanceSimple();
    const m = state.model, metric = state.metric;
    const values = state.evaluation === 'grouped' ? D.grouped : D.temporal[state.evaluation];
    const n = state.evaluation === 'grouped' ? D.n : D.temporalN[state.evaluation];
    const interpretation = state.evaluation === '2019' ? 'The simple early-chart model has the lowest error here. The small grouped-validation lyric advantage does not repeat.' : state.evaluation === '2020' ? 'This cohort has only 45 tracks. These point estimates are too limited for strong comparative conclusions.' : 'The richer models differ only slightly. Lowest MAE does not establish a decisive overall winner.';
    return `<section class="stage" aria-labelledby="screen-title">${sectionHead(5, 'How far can the forecast go?', 'Compare held-out errors, then change the evaluation to test the story.')}<div class="performance-layout"><div><div class="segmented evaluation-tabs" role="group" aria-label="Evaluation design">${btn('evaluation-grouped', 'Grouped validation', 'evaluation', 'grouped', state.evaluation==='grouped')}${btn('evaluation-2019', '2019 validation', 'evaluation', '2019', state.evaluation==='2019')}${btn('evaluation-2020', '2020 stress test', 'evaluation', '2020', state.evaluation==='2020')}</div><div class="visual-surface"><div class="performance-tools"><label class="select-label" for="model-select">Highlight model <select id="model-select">${modelOrder.map(id=>`<option value="${id}"${m===id?' selected':''}>${state.mode==='technical'?id:modelNames[id]}</option>`).join('')}</select></label><div class="segmented" role="group" aria-label="Error metric">${btn('metric-mae','MAE','metric','mae',metric==='mae')}${btn('metric-rmse','RMSE','metric','rmse',metric==='rmse')}</div></div><div class="visual-topline"><strong>${state.evaluation==='grouped'?'Protected grouped evaluation':state.evaluation==='2019'?'2019 validation':'2020 stress test'}</strong><span>${num(n)} tracks</span></div>${barChart(evaluationRows(), metric==='mae'?8:16, m, metric)}<p class="plot-caption">${state.evaluation==='grouped'?`Fold-local ${metric==='mae'?'median':'mean'} constant shown as a loss-appropriate reference. H3 is a separate companion analysis.`:'All models fitted on 628 entrants from 2017–2018. The chart starts at zero.'}</p></div>${tech(`<strong>Exact saved model comparison (chart weeks)</strong><table class="technical-table"><thead><tr><th>Model</th><th>MAE</th><th>RMSE</th></tr></thead><tbody>${modelOrder.map(id=>`<tr><td>${id}</td><td>${f(values[id].mae,6)}</td><td>${f(values[id].rmse,6)}</td></tr>`).join('')}</tbody></table>${state.evaluation==='grouped'?'Protected five-fold evaluation across 276 components. Preprocessing is fitted inside each training fold.':'Retrospective transfer, not real-time deployment validation. Unseen 2019/2020 year levels map to the fitted reference coding; no later-year coefficient is learned.'}`)}</div><aside class="performance-aside"><span class="overline">${state.mode==='technical'?m:modelNames[m]}</span><div class="big-stat perf-stat"><strong>${f(values[m][metric])}</strong><span>chart weeks<br>${metric==='mae'?'average absolute error':'root mean squared error'}</span></div><p class="support">${metric==='mae'?'The typical size of the errors is still several chart weeks. Exact duration remains uncertain.':'Large mistakes remain influential. This is why the MAE ranking alone is not enough.'}</p>${detail('metric-explainer','What does this mean?',metricExplanation())}<div class="context-note${state.evaluation==='2020'?' caution':''}">${interpretation}</div>${validationContent()}${hurdleContent()}</aside></div></section>`;
  }
  function renderFinal() {
    return `<section class="stage" aria-labelledby="screen-title">${sectionHead(6, 'What stays with us?', 'Can weeks 1–4 predict later chart persistence? Yes, to a meaningful but limited extent.')}<div class="final-grid"><div class="final-main"><h2>First, watch<br><em>what the chart does.</em><br>Then ask what<br>the song adds.</h2><p class="support">Early chart persistence is useful for post-entry forecasting, even though exact future duration remains uncertain.</p><div class="final-sample"><span><strong>${num(D.n)}</strong>eligible tracks</span><span><strong>4 weeks</strong>early observation</span><span><strong>5–52</strong>future window</span></div></div><ol class="takeaways"><li><span>01</span><div><h3>Early chart behaviour is the strongest signal.</h3><p>Among the examined information, observed early persistence carries most of the useful predictive signal.</p></div></li><li><span>02</span><div><h3>Audio adds relatively little.</h3><p>Its incremental held-out error change is small once early chart behaviour and entry year are known.</p></div></li><li><span>03</span><div><h3>Lyrics add a small, uncertain increment.</h3><p>The point estimate is favourable, but the interval includes zero and the advantage is not stable across temporal checks.</p></div></li></ol></div><div class="caveats"><div class="caveat"><strong>Not hit prediction</strong>Every song has already entered the Global Top 200.</div><div class="caveat"><strong>Prediction, not causation</strong>The models describe predictive relationships.</div><div class="caveat"><strong>CLV is conceptual</strong>No monetary customer lifetime value is estimated.</div></div>${tech('<strong>Scope:</strong> one global Spotify chart, 2017–2021, and a selectively linked feature/lyric population. The 550k publisher describes English-language and genre selection; historical lyric availability/version identity is not fully established. Source gaps are treated as unknown. Protected groups do not remove every collaborator dependency. Y26, a separate 160k population, related-version exclusions, nonlinear/text alternatives and count-form sensitivities do not overturn the main early-chart finding; they do not establish universal generalisation.')}<div class="final-links"><a href="https://github.com/chiranjivmadan/spotify-chart-longevity-thesis" target="_blank" rel="noopener noreferrer">Explore the research code ↗</a><a href="data/source-map.json" target="_blank" rel="noopener">View the evidence map ↗</a><span class="footprint-note">Chiranjiv Madan · MSc, University of Pisa</span></div></section>`;
  }
  const screens = [renderQuestion, renderTimeline, renderSignal, renderIncrement, renderPerformance, renderFinal];
  function announce(text) { $('#announcer').textContent = text; }
  function addTechnicalPerformanceContext() {
    if (state.stage !== 4 || state.mode !== 'technical') return;
    const aside = story.querySelector('.performance-aside');
    aside.querySelector('.overline').insertAdjacentHTML('afterend', `<p class="model-uses">${modelGuide[state.model].uses}</p>`);
    if (state.evaluation === 'grouped') {
      story.querySelector('.performance-layout > div > .technical').insertAdjacentHTML('beforeend', `<div class="benchmark-detail"><strong>Fold-local constant benchmarks (chart weeks)</strong><table class="technical-table"><thead><tr><th>Constant</th><th>MAE</th><th>RMSE</th></tr></thead><tbody><tr><td>Training-fold mean</td><td>${f(D.benchmarks.mean.mae)}</td><td>${f(D.benchmarks.mean.rmse)}</td></tr><tr><td>Training-fold median (zero)</td><td>${f(D.benchmarks.median.mae)}</td><td>${f(D.benchmarks.median.rmse)}</td></tr></tbody></table>The mean is the natural constant for squared error; the median is the natural constant for absolute error. All five training-fold medians are zero.</div>`);
    }
  }
  function render(moveFocus = false) {
    const currentId = document.activeElement && story.contains(document.activeElement) ? document.activeElement.id : null;
    story.innerHTML = screens[state.stage]();
    story.dataset.screen = String(state.stage + 1);
    story.dataset.mode = state.mode;
    addTechnicalPerformanceContext();
    $('#top-nav').innerHTML = navLabels.map((label,i)=>`<button type="button" data-stage="${i}" ${state.stage===i?'aria-current="step"':''}>${label}</button>`).join('');
    $('#progress-text').textContent = `${state.stage + 1} of 6`;
    $('#progress-dots').innerHTML = titles.map((_,i)=>`<span class="${i<=state.stage?'active':''}" aria-hidden="true"></span>`).join('');
    $('#mode-simple').setAttribute('aria-pressed', String(state.mode==='simple'));
    $('#mode-technical').setAttribute('aria-pressed', String(state.mode==='technical'));
    $('#back').disabled = state.stage===0;
    $('#next').innerHTML = state.stage===0?'Start story <span aria-hidden="true">→</span>':state.stage===5?'Restart <span aria-hidden="true">↻</span>':'Next <span aria-hidden="true">→</span>';
    if (moveFocus) { story.scrollTop=0; story.focus({preventScroll:true}); if (matchMedia('(max-width:999px)').matches) window.scrollTo({top:0,behavior:'instant'}); }
    else if(currentId) { const restored=document.getElementById(currentId); if(restored) restored.focus({preventScroll:true}); }
  }
  function go(stage) {
    state.stage=Math.max(0,Math.min(5,stage));
    history.replaceState(null,'','#'+hashes[state.stage]);
    render(true); announce(`Stage ${state.stage+1} of 6. ${titles[state.stage]}.`);
  }
  function restart() {
    Object.assign(state,{stage:0,mode:'simple',guess:null,pattern:'return',family:'early',increment:'F1_YEAR',model:'F1_YEAR',metric:'mae',evaluation:'grouped',fold:0});
    go(0); announce('Story restarted in Simple mode.');
  }
  document.addEventListener('click', (event) => {
    const b=event.target.closest('button'); if(!b||b.disabled) return;
    if(b.dataset.stage!==undefined){go(Number(b.dataset.stage));return;}
    if(b.dataset.mode){state.mode=b.dataset.mode;if(state.mode==='simple')state.metric='mae';render();announce(`${state.mode==='technical'?'Methods':'Story'} explanations enabled.`);return;}
    if(b.id==='next'){if(state.stage===5)restart();else go(state.stage+1);return;}
    if(b.id==='back'){go(state.stage-1);return;}
    if(b.id==='restart'){restart();return;}
    if(!b.dataset.action)return;
    const action=b.dataset.action;
    if(action==='replay'){render();announce('Illustrative timeline replayed.');return;}
    state[action]=action==='fold'?Number(b.dataset.value):b.dataset.value;
    render();
    const messages={guess:'Starting intuition saved. Let’s see what the data found.',pattern:state.pattern==='return'?'Temporary absence followed by later presence. Later appearances still count.':'Continuous illustrative future presence.',family:'Feature evidence updated.',increment:'Incremental model comparison updated.',evaluation:'Evaluation results updated.',metric:'Error measure updated.',fold:`Schematic fold ${state.fold+1} held out.`};
    announce(messages[action]||'Comparison updated.');
  });
  document.addEventListener('change',(e)=>{if(e.target.id==='model-select'){state.model=e.target.value;render();announce(`${modelNames[state.model]} highlighted.`);}});
  document.querySelector('.brand').addEventListener('click',(e)=>{e.preventDefault();go(0);});
  window.addEventListener('hashchange',()=>{const i=hashes.indexOf(location.hash.slice(1));if(i>=0)go(i);});
  document.addEventListener('keydown',(e)=>{if(e.altKey||e.ctrlKey||e.metaKey||e.shiftKey||e.target.closest('button,select,input,textarea,summary,a'))return;if(e.key==='ArrowRight'&&state.stage<5){e.preventDefault();go(state.stage+1);}if(e.key==='ArrowLeft'&&state.stage>0){e.preventDefault();go(state.stage-1);}});
  state.stage=Math.max(0,hashes.indexOf(location.hash.slice(1)));render();
})();