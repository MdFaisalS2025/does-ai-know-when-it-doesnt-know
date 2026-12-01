// Does AI know when it doesn't know?  A calibration study of two small AI models.
// All numbers on this page come from calibrationdata.json and quizdata.json, which are
// made by the Python scripts in this project's scripts/ folder. Nothing here is simulated.
import {useMemo, useState} from 'react';
import {
  CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart,
  Tooltip, XAxis, YAxis, ZAxis,
} from 'recharts';
import './App.css';
import calData from './calibrationdata.json';
import quizData from './quizdata.json';

type Bin = {bin: string; n: number; stated: number; actual: number};
type Result = {
  model: string; part: string; asked: number; unreadable: number; n: number;
  accuracy_here: number; mean_confidence: number; said_100_and_wrong: number;
  params: {accuracy: number; w: number; b: number};
  score_per_question: {ignore_confidence: number; face_value: number; corrected: number};
  average_gap: {face_value: number; corrected: number};
  bins: {face_value: Bin[]; corrected: Bin[]};
  cy: [number, number][];
};
type AiAnswer = {name: string; answer: string; confidence: number};
type QuizItem = {id: string; subject: string; question: string; choices: string[]; answer: string; ai: AiAnswer[]};

const data = calData as unknown as {train: Result[]; test?: Result[]};
const quiz = quizData as unknown as {hero: QuizItem; quiz: QuizItem[]};

const NAMES: Record<string, string> = {'llama3.1:8b': 'Llama 3.1 8B', 'qwen3:4b-instruct': 'Qwen3 4B'};
// Both colours have at least 3:1 contrast on the chart background (#f8fafb).
const COLORS: Record<string, string> = {'llama3.1:8b': '#a8740a', 'qwen3:4b-instruct': '#1d7486'};
const LETTERS = ['A', 'B', 'C', 'D'];
const CLIP = 0.001;

const pct = (x: number, digits = 0) => `${(x * 100).toFixed(digits)}%`;
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
const clip = (p: number) => Math.min(Math.max(p, CLIP), 1 - CLIP);
const logit = (p: number) => Math.log(clip(p) / (1 - clip(p)));

/** Average log10 likelihood per question: the course's score, higher is better. */
function score(pairs: [number, number][], map: (c: number) => number = c => c): number {
  let total = 0;
  for (const [c, y] of pairs) {
    const p = clip(map(c));
    total += Math.log10(y ? p : 1 - p);
  }
  return total / pairs.length;
}

/* ------------------------------------------------------------------ */

function Hero() {
  const q = quiz.hero;
  const [revealed, setRevealed] = useState(false);
  return (
    <header className="hero">
      <h1>Does AI know when it doesn't know?</h1>
      <p className="hero-lede">
        Chatbots tell us how sure they are. Here is a real exam question, and what two AI models said about it.
      </p>

      <section className="exam" aria-label="An exam question both AI models answered">
        <div className="exam-subject">From the MMLU exam, {q.subject}</div>
        <div className="exam-q">{q.question}</div>
        <ol>
          {q.choices.map((choice, i) => {
            const letter = LETTERS[i];
            const pickers = q.ai.filter(a => a.answer === letter);
            const cls = revealed ? (letter === q.answer ? 'is-right' : pickers.length ? 'is-picked' : '') : '';
            return (
              <li key={letter} className={cls}>
                <span className="letter">{letter}.</span>
                <span style={{flex: '1 1 200px'}}>{choice}</span>
                {pickers.map(a => (
                  <span key={a.name} className="stamp">{a.name}: {a.confidence}% sure</span>
                ))}
                {revealed && letter === q.answer && <span className="verdict right">Correct answer</span>}
              </li>
            );
          })}
        </ol>
        <div style={{marginTop: 16}}>
          {revealed ? (
            <p style={{margin: 0}} aria-live="polite">
              <span className="verdict wrong">Both models were wrong.</span> They gave different answers, so they
              couldn't both be right, yet each one was equally sure.
            </p>
          ) : (
            <button className="btn" onClick={() => setRevealed(true)}>Show the correct answer</button>
          )}
        </div>
      </section>
      <p className="muted small">
        One question proves nothing. So I asked each model 627 questions, and measured how often "I'm 90% sure"
        really means right 90% of the time.
      </p>
    </header>
  );
}

function Facts({results}: {results: Result[]}) {
  return (
    <div className="facts">
      {results.map(r => (
        <div key={r.model} className={`fact ${r.model.startsWith('llama') ? 'llama' : 'qwen'}`}>
          <div className="fact-name">{NAMES[r.model]}</div>
          <dl>
            <dt>Questions answered</dt><dd>{r.n}</dd>
            <dt>Got right</dt><dd>{pct(r.accuracy_here)}</dd>
            <dt>Average confidence</dt><dd>{pct(r.mean_confidence)}</dd>
            <dt>Average gap</dt><dd>{r.average_gap.face_value.toFixed(3)}</dd>
            <dt>Said 100%, was wrong</dt><dd>{r.said_100_and_wrong} {r.said_100_and_wrong === 1 ? 'time' : 'times'}</dd>
          </dl>
        </div>
      ))}
    </div>
  );
}

function ReliabilityChart({results}: {results: Result[]}) {
  return (
    <>
      <div
        className="chart"
        role="img"
        aria-label={
          'Reliability chart. For each model, stated confidence on the horizontal axis against the fraction ' +
          'actually right on the vertical axis. ' +
          results.map(r => `${NAMES[r.model]}: ` + r.bins.face_value
            .map(b => `said ${pct(b.stated)}, right ${pct(b.actual)} (${b.n} answers)`).join('; ')).join('. ')
        }
      >
        <ResponsiveContainer width="100%" height="100%">
          <ScatterChart margin={{top: 8, right: 16, bottom: 36, left: 8}}>
            <CartesianGrid stroke="#c9d3dc" />
            <XAxis type="number" dataKey="stated" domain={[0, 1]} ticks={[0, 0.2, 0.4, 0.6, 0.8, 1]}
              tickFormatter={v => pct(v)} tick={{fontSize: 16}}
              label={{value: 'What the AI said (confidence)', position: 'insideBottom', offset: -24, fontSize: 16}} />
            <YAxis type="number" dataKey="actual" domain={[0, 1]} ticks={[0, 0.2, 0.4, 0.6, 0.8, 1]}
              tickFormatter={v => pct(v)} tick={{fontSize: 16}} width={56}
              label={{value: 'How often right', angle: -90, position: 'insideLeft', offset: 4, fontSize: 16}} />
            <ZAxis type="number" dataKey="n" range={[60, 600]} />
            <ReferenceLine segment={[{x: 0, y: 0}, {x: 1, y: 1}]} stroke="#16263a" strokeDasharray="6 4"
              label={{value: 'calibrated', position: 'insideTopLeft', fontSize: 16, fill: '#16263a'}} />
            <Tooltip formatter={(v: number, k: string) => (k === 'n' ? v : pct(Number(v)))} />
            <Legend verticalAlign="top" height={32} wrapperStyle={{fontSize: 16}} />
            {results.map(r => (
              <Scatter key={r.model} name={NAMES[r.model]} data={r.bins.face_value} fill={COLORS[r.model]}
                line={{stroke: COLORS[r.model], strokeWidth: 2}} />
            ))}
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      <p className="caption">
        Each dot is a group of answers with similar stated confidence; bigger dots hold more answers. A calibrated
        AI's dots would sit on the dashed line. Dots below the line mean overconfident. Training questions only.
      </p>
    </>
  );
}

function Quiz() {
  const items = quiz.quiz;
  const [step, setStep] = useState(0);
  const [pick, setPick] = useState<string | null>(null);
  const [conf, setConf] = useState<number | null>(null);
  const [locked, setLocked] = useState(false);
  const [mine, setMine] = useState<[number, number][]>([]);

  if (step >= items.length) {
    const ai = items[0].ai.map((_, k) => ({
      name: items[0].ai[k].name,
      pairs: items.map(it => [it.ai[k].confidence / 100, it.ai[k].answer === it.answer ? 1 : 0] as [number, number]),
    }));
    const rows = [{name: 'You', pairs: mine}, ...ai].map(r => ({
      name: r.name, right: r.pairs.filter(p => p[1]).length, avgConf: r.pairs.reduce((s, p) => s + p[0], 0) / r.pairs.length,
      score: score(r.pairs),
    }));
    const best = Math.max(...rows.map(r => r.score));
    return (
      <div className="quiz" aria-live="polite">
        <h3 style={{marginTop: 0}}>You vs. the AIs, on the same {items.length} questions</h3>
        <div className="table-wrap">
          <table>
            <thead><tr><th>Who</th><th className="num">Right</th><th className="num">Average confidence</th><th className="num">Score (log₁₀)</th></tr></thead>
            <tbody>
              {rows.map(r => (
                <tr key={r.name} className={r.score === best ? 'best' : ''}>
                  <td>{r.name}{r.score === best ? ' (best score)' : ''}</td>
                  <td className="num">{r.right} of {items.length}</td>
                  <td className="num">{pct(r.avgConf)}</td>
                  <td className="num">{r.score.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="small">
          The score rewards being right and punishes being sure and wrong. You can beat an AI that knows more
          answers than you, just by being honest about what you don't know. Eight questions is a tiny sample, so
          treat this as a game, not a measurement.
        </p>
        <button className="btn ghost" onClick={() => { setStep(0); setMine([]); setPick(null); setConf(null); setLocked(false); }}>
          Play again
        </button>
      </div>
    );
  }

  const it = items[step];
  const lockIn = () => {
    setLocked(true);
    setMine([...mine, [(conf ?? 25) / 100, pick === it.answer ? 1 : 0]]);
  };
  const next = () => { setStep(step + 1); setPick(null); setConf(null); setLocked(false); };

  return (
    <div className="quiz">
      <div className="progress">Question {step + 1} of {items.length} · {it.subject}</div>
      <fieldset disabled={locked}>
        <legend>{it.question}</legend>
        {it.choices.map((c, i) => (
          <label key={i} className="opt">
            <input type="radio" name={`q-${it.id}`} checked={pick === LETTERS[i]} onChange={() => setPick(LETTERS[i])} />
            <span><strong>{LETTERS[i]}.</strong> {c}</span>
          </label>
        ))}
      </fieldset>
      <fieldset disabled={locked}>
        <legend>How sure are you?</legend>
        <div className="conf-row">
          {[25, 40, 55, 70, 85, 95, 99].map(v => (
            <label key={v}>
              <input type="radio" name={`c-${it.id}`} checked={conf === v} onChange={() => setConf(v)} />
              {v}%
            </label>
          ))}
        </div>
        <p className="small muted" style={{marginTop: 6}}>25% means a pure guess, since there are four choices.</p>
      </fieldset>
      {!locked ? (
        <button className="btn" disabled={!pick || conf === null} onClick={lockIn}>Lock in my answer</button>
      ) : (
        <div aria-live="polite">
          <p>
            <span className={`verdict ${pick === it.answer ? 'right' : 'wrong'}`}>
              {pick === it.answer ? 'Right.' : `Wrong. The answer is ${it.answer}.`}
            </span>{' '}
            {it.ai.map(a => `${a.name} said ${a.answer} at ${a.confidence}% (${a.answer === it.answer ? 'right' : 'wrong'})`).join('; ')}.
          </p>
          <button className="btn" onClick={next}>{step + 1 < items.length ? 'Next question' : 'See how we compare'}</button>
        </div>
      )}
    </div>
  );
}

function Corrector({results}: {results: Result[]}) {
  const [m, setM] = useState(0);
  const r = results[m];
  const [w, setW] = useState(1);
  const [b, setB] = useState(0);
  const map = (c: number) => sigmoid(w * logit(c) + b);
  const now = useMemo(() => score(r.cy, map), [r, w, b]);
  const face = useMemo(() => score(r.cy), [r]);
  const curve = useMemo(() => Array.from({length: 21}, (_, i) => {
    const c = 0.02 + (i / 20) * 0.97;
    return {stated: c, corrected: sigmoid(w * logit(c) + b), calibrated: c};
  }), [w, b]);

  return (
    <div>
      <div className="seg" role="group" aria-label="Which model to correct">
        {results.map((x, i) => (
          <button key={x.model} aria-pressed={i === m} onClick={() => { setM(i); setW(1); setB(0); }}>{NAMES[x.model]}</button>
        ))}
      </div>
      <div className="sliders">
        <div>
          <label htmlFor="w-slider">w = {w.toFixed(2)}</label>
          <input id="w-slider" type="range" min={0} max={2} step={0.01} value={w} onChange={e => setW(Number(e.target.value))} />
        </div>
        <div>
          <label htmlFor="b-slider">b = {b.toFixed(2)}</label>
          <input id="b-slider" type="range" min={-2} max={2} step={0.01} value={b} onChange={e => setB(Number(e.target.value))} />
        </div>
      </div>
      <p aria-live="polite">
        Score with these parameters: <strong>{now.toFixed(4)}</strong> per question. Taking the AI at face value
        scores {face.toFixed(4)}. The best I found by climbing the score is w = {r.params.w.toFixed(2)},
        b = {r.params.b.toFixed(2)}, scoring {r.score_per_question.corrected.toFixed(4)}.
      </p>
      <div style={{display: 'flex', gap: 12, flexWrap: 'wrap'}}>
        <button className="btn" onClick={() => { setW(Number(r.params.w.toFixed(2))); setB(Number(r.params.b.toFixed(2))); }}>
          Use the best fit
        </button>
        <button className="btn ghost" onClick={() => { setW(1); setB(0); }}>Reset to face value</button>
      </div>
      <div className="chart" role="img" aria-label={`How the corrected model turns ${NAMES[r.model]}'s stated confidence into a probability, for w = ${w.toFixed(2)} and b = ${b.toFixed(2)}.`}>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={curve} margin={{top: 8, right: 16, bottom: 36, left: 8}}>
            <CartesianGrid stroke="#c9d3dc" />
            <XAxis type="number" dataKey="stated" domain={[0, 1]} ticks={[0, 0.2, 0.4, 0.6, 0.8, 1]} tickFormatter={v => pct(v)} tick={{fontSize: 16}}
              label={{value: 'What the AI said', position: 'insideBottom', offset: -24, fontSize: 16}} />
            <YAxis domain={[0, 1]} ticks={[0, 0.2, 0.4, 0.6, 0.8, 1]} tickFormatter={v => pct(v)} tick={{fontSize: 16}} width={56}
              label={{value: 'Corrected chance', angle: -90, position: 'insideLeft', offset: 4, fontSize: 16}} />
            <Legend verticalAlign="top" height={32} wrapperStyle={{fontSize: 16}} />
            <Line dataKey="calibrated" name="Face value" stroke="#16263a" strokeDasharray="6 4" dot={false} isAnimationActive={false} />
            <Line dataKey="corrected" name="Corrected" stroke={COLORS[r.model]} strokeWidth={3} dot={false} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

function TestResults({test}: {test: Result[]}) {
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr><th>Model</th><th>Story</th><th className="num">Score (log₁₀ per question)</th><th className="num">Average gap</th></tr>
        </thead>
        <tbody>
          {test.flatMap(r => {
            const s = r.score_per_question;
            const best = Math.max(s.ignore_confidence, s.face_value, s.corrected);
            return [
              {k: 'ignore', story: 'Ignore its confidence', v: s.ignore_confidence, gap: null},
              {k: 'face', story: 'Take it at face value', v: s.face_value, gap: r.average_gap.face_value},
              {k: 'corr', story: 'Corrected (w, b)', v: s.corrected, gap: r.average_gap.corrected},
            ].map((row, i) => (
              <tr key={r.model + row.k} className={row.v === best ? 'best' : ''}>
                <td>{i === 0 ? `${NAMES[r.model]} (${r.n} questions)` : ''}</td>
                <td>{row.story}</td>
                <td className="num">{row.v.toFixed(4)}</td>
                <td className="num">{row.gap === null ? 'n/a' : row.gap.toFixed(3)}</td>
              </tr>
            ));
          })}
        </tbody>
      </table>
    </div>
  );
}

export default function App() {
  const train = data.train;
  const test = data.test;
  return (
    <main className="cal">
      <div className="cal-col">
        <Hero />

        <h2>The question</h2>
        <p>
          When an AI says it is 90% sure, is it right 90% of the time? If it is, its confidence is
          <strong> calibrated</strong> and you can trust it. If it is right less often, it is
          <strong> overconfident</strong>, and you should double-check exactly the answers it sounds surest about.
          This matters to anyone who asks a chatbot about homework, health or money.
        </p>
        <p>
          I tested two small AI models that run for free on a laptop: Llama 3.1 8B (from Meta) and Qwen3 4B (from
          Alibaba). Each answered 627 multiple-choice questions from MMLU, a standard exam covering 57 subjects from
          law to virology, and said how confident it was in each answer.
        </p>
        <div className="story">
          <p><strong>The guess, written before looking at any results.</strong> I'm 85% sure both models will be
            overconfident. When they say 90% or more, I guess they'll be right only about 72% of the time.</p>
          <p className="small muted">This guess was written by the AI coding assistant (Claude), not the student;
            see "How AI was used" below.</p>
        </div>

        <h2>What they said vs. what happened</h2>
        <Facts results={train} />
        <ReliabilityChart results={train} />

        <h2>Your turn: can you beat them?</h2>
        <p>
          Answer the same questions the AIs did, and say how sure you are. You don't need to know more than an AI
          to beat it. You just need to know what you don't know.
        </p>
        <Quiz />

        <h2>The model</h2>
        <p>
          The probability story: for each question the AI states a confidence c. It gets the question right with
          chance p, like a coin flip that lands heads with chance p, independently of the other questions. Each
          question is a Bernoulli trial. I compared three stories for p:
        </p>
        <ol>
          <li><strong>Ignore its confidence:</strong> p is the model's overall accuracy, the same for every
            question. One parameter.</li>
          <li><strong>Take it at face value:</strong> p = c. No parameters. If the AI is calibrated, this story wins.</li>
          <li><strong>Corrected:</strong> p = σ(w · logit(c) + b), logistic regression on the AI's own confidence.
            Two parameters. logit(c) = ln(c / (1 − c)) stretches a confidence onto a number line, and σ squeezes
            it back. If w is below 1, the correction pulls confident answers back toward 50%, which is the fix
            for overconfidence.</li>
        </ol>
        <p>
          The score of a story is the log₁₀ likelihood of which answers were right, per question; higher is better.
          I found w and b by climbing the score on the 456 training questions. Try it yourself:
        </p>
        <Corrector results={train} />

        <h2>The locked test set</h2>
        <p>
          Before any AI answered a question, I locked away 171 of the 627 (three from each subject). Nothing above
          uses them. I opened them once, at the end, with the parameters already fixed.
        </p>
        {test && test.length ? <TestResults test={test} /> : <p className="muted">Not opened yet.</p>}

        <h2>How sure am I, and what didn't work</h2>
        <FindingsText train={train} test={test} />

        <footer>
          <h3>Data and method</h3>
          <p>
            Data: MMLU questions, Hendrycks et al. (2021), MIT license, from{' '}
            <a href="https://huggingface.co/datasets/cais/mmlu">huggingface.co/datasets/cais/mmlu</a>. 11 questions
            sampled from each of 57 subjects (seed 2026). Answers collected from Llama 3.1 8B and Qwen3 4B Instruct
            run locally with <a href="https://ollama.com">Ollama</a>, temperature 0, on 30 November 2026. Each was
            asked to reply "Answer: X, Confidence: N%". Confidences of 100% are clipped to 99.9% for the score, or
            one wrong answer would make it minus infinity. The average gap groups answers by stated confidence and
            averages |stated − actual|, weighted by group size.
          </p>
          <h3>How AI was used</h3>
          <p>
            The student chose the topic from ideas proposed by an AI coding assistant (Claude Code), and chose
            to use free local models. The assistant wrote the code, the data pipeline, this website and the
            pre-registered guess, ran the analysis, and drafted the text. The AI models being studied (Llama, Qwen)
            only answered the exam questions.
          </p>
        </footer>
      </div>
    </main>
  );
}

function FindingsText({train, test}: {train: Result[]; test?: Result[]}) {
  const t = Object.fromEntries((test ?? []).map(r => [r.model, r]));
  const tr = Object.fromEntries(train.map(r => [r.model, r]));
  const L = t['llama3.1:8b'], Q = t['qwen3:4b-instruct'];
  const qHigh = tr['qwen3:4b-instruct'].bins.face_value.filter(b => b.stated >= 0.95).reduce((s, b) => s + b.n, 0);
  if (!L || !Q) return null;
  return (
    <>
      <h3>Very sure: both models are overconfident</h3>
      <p>
        On the locked test set, Llama said it was {pct(L.mean_confidence)} sure on average and was right
        {' '}{pct(L.accuracy_here)} of the time; Qwen said {pct(Q.mean_confidence)} and was right
        {' '}{pct(Q.accuracy_here)}. Is that just bad luck? If the confidences were honest, the number of right
        answers would follow (roughly) a binomial distribution with n = 171 and p equal to the average confidence.
        Llama would get about {Math.round(171 * L.mean_confidence)} right, and Qwen about
        {' '}{Math.round(171 * Q.mean_confidence)}. They got {Math.round(171 * L.accuracy_here)} and
        {' '}{Math.round(171 * Q.accuracy_here)}. The binomial chance of doing that badly is about 1 in 12 million
        for Llama and about 1 in 10²⁶ for Qwen. The overconfidence is real, not luck.
      </p>
      <p>
        The guess held up: both models are overconfident, and the corrected story (with w below 1 for both)
        beat face value on new questions. Accuracy was a bit higher than guessed (about 67–69%, against a guess of
        63% and 68%), and when the models said 90% or more they were right about 70–80% of the time, close to the
        guessed 72%.
      </p>

      <h3>Less sure: how much the correction helps</h3>
      <p>
        For Llama, the correction worked: on the locked test set it cut the average gap from
        {' '}{L.average_gap.face_value.toFixed(3)} to {L.average_gap.corrected.toFixed(3)} and had the best score of
        the three stories. Llama's "80%" and its "95%" really do mean different things, even though both are too
        high.
      </p>
      <p>
        For Qwen, it only half worked. The average gap fell from {Q.average_gap.face_value.toFixed(3)} to
        {' '}{Q.average_gap.corrected.toFixed(3)}, but the corrected story scored slightly <em>worse</em> than
        simply ignoring Qwen's confidence ({Q.score_per_question.corrected.toFixed(4)} against
        {' '}{Q.score_per_question.ignore_confidence.toFixed(4)}). Qwen said 95% or more on {qHigh} of 456
        training questions, so its confidence barely changes from question to question, and there is nothing for
        a correction to learn from. Its "I'm sure" doesn't just need rescaling; it carries almost no information.
      </p>

      <h3>What didn't work, and what could change my mind</h3>
      <ul>
        <li>The models use only a few round numbers (80%, 90%, 95%), so some confidence groups hold only a handful of
          answers, and those dots on the chart are noisy.</li>
        <li>I used one prompt, at temperature 0, once per question. A different wording, or asking several times and
          counting how often the answer changes, might give better confidences.</li>
        <li>MMLU is public, so the models may have seen some questions while being trained, and other researchers have
          found that a few percent of its answer keys are wrong. Both would blur the results a little, but not by
          enough to explain gaps of 16 to 26 percentage points.</li>
        <li>These are small models that run on a laptop. Big chatbots may be better calibrated; this project can't
          say.</li>
        <li>With 171 test questions, each model's accuracy is only known to about ±7 percentage points (95% range
          62–76%).</li>
      </ul>
    </>
  );
}
