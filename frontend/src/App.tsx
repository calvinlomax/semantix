import {useEffect, useRef, useState} from 'react'
import type {FormEvent} from 'react'
import {AnimatePresence, MotionConfig, motion, useReducedMotion} from 'motion/react'
import {ArrowDownRight, ArrowRight, ArrowUpRight, BarChart3, CalendarDays, Check, CheckCircle2, ChevronDown, ChevronRight, CircleHelp, Command, Copy, Flame, Info, Lightbulb, LoaderCircle, Orbit, Play, RefreshCw, Settings2, Share2, Sparkles, Target, Trophy, X, Zap} from 'lucide-react'
import SemanticMap from './components/SemanticMap'
import Modal from './components/Modal'
import {useGameStore} from './stores/gameStore'
import {calculateStats, shareText, utcDay} from './lib/stats'
import {useMovePreview} from './lib/useMovePreview'
import type {DailyCalendar, Difficulty, Game, Move} from './lib/types'

const wordText = (word: string) => word.replaceAll('_', ' ')
const score = (value: number) => Math.max(-1, Math.min(1, value)).toFixed(3)
const signedScore = (value: number) => `${value >= 0 ? '+' : ''}${value.toFixed(3)}`

function dateLabel(day: string) {
  return new Date(`${day}T12:00:00Z`).toLocaleDateString(undefined, {month: 'long', day: 'numeric', year: 'numeric', timeZone: 'UTC'})
}

function NextDaily({calendar}: {calendar: DailyCalendar | null}) {
  if (!calendar) return null
  const next = new Date(calendar.next_release_at)
  const local = new Intl.DateTimeFormat(undefined, {weekday: 'short', hour: 'numeric', minute: '2-digit', timeZoneName: 'short'}).format(next)
  return <span>Next puzzle opens <time dateTime={calendar.next_release_at}>{local}</time></span>
}

function ArchiveContent({calendar, busy, onPractice, error}: {calendar: DailyCalendar | null; busy: boolean; onPractice: (day: string) => void; error: string | null}) {
  if (!calendar) return <p>The archive is temporarily unavailable.</p>
  return <>
    <p className="modal-intro">Practice a puzzle from the past week. Practice runs stay out of your daily stats.</p>
    <ul className="archive-list">
      {calendar.archive_dates.map(day => <li key={day}>
        <button type="button" className="text-button" disabled={busy} onClick={() => onPractice(day)}>
          <time dateTime={day}>{dateLabel(day)}</time><span>Play <ArrowRight size={14}/></span>
        </button>
      </li>)}
    </ul>
    {error && <p className="move-error" role="alert">{error}</p>}
  </>
}

function Logo() {return <a className="brand" href="#" aria-label="Semantix home" onClick={event => event.preventDefault()}><span className="brand-mark"><Orbit size={28} strokeWidth={1.4}/></span><span>semantix<span className="brand-period">.</span></span></a>}
function Completion({game, onReplay, calendar}: {game: Game; onReplay: () => void; calendar: DailyCalendar | null}) {
  const [copied, setCopied] = useState(false)
  const [shareError, setShareError] = useState(false)
  const {start, busy} = useGameStore()
  const won = game.status === 'won'
  const best = game.history.filter(move => move.delta >= 0.005).reduce<(typeof game.history)[number] | undefined>(
    (best, move) => !best || move.delta > best.delta ? move : best, undefined,
  )
  const text = shareText(game, window.location.origin + window.location.pathname)

  async function copy() {
    try {
      await navigator.clipboard.writeText(text)
      setCopied(true)
      setShareError(false)
    } catch {setShareError(true)}
  }

  async function share() {
    try {await navigator.share({text})}
    catch (error) {if (!(error instanceof DOMException && error.name === 'AbortError')) setShareError(true)}
  }

  return <motion.div className={`completion ${won ? 'completion-won' : ''}`} initial={{opacity: 0, y: 8}} animate={{opacity: 1, y: 0}}>
    <div className="completion-symbol">{won ? <Sparkles size={25}/> : <Orbit size={25}/>}</div>
    <div className="completion-main" role="status">
      <h2>{won ? 'You found your way.' : 'Out of moves.'}</h2>
      <p>{game.moves_used}/{game.move_limit} moves · {score(game.similarity)} similarity · goal {score(game.threshold)}{game.hints_used ? ' · Hint used' : ''}</p>
      {best && <p>Your biggest step was “{wordText(best.word)}” (+{best.delta.toFixed(3)} similarity).</p>}
    </div>
    <div className="completion-actions">
      <button className="primary-button" onClick={() => void copy()}>{copied ? <Check size={16}/> : <Copy size={16}/>} {copied ? 'Copied!' : 'Copy result'}</button>
      {typeof navigator.share === 'function' && <button className="text-button" onClick={() => void share()}><Share2 size={14}/> Share result</button>}
      <button className="text-button" onClick={onReplay}><Play size={14}/> Replay journey</button>
      <button className="text-button" disabled={busy} onClick={() => void start(game.mode, game.difficulty, true)}><RefreshCw size={14}/> {game.mode === 'daily' ? 'Practice this route' : 'Retry route'}</button>
      {game.mode === 'free' && <button className="text-button" disabled={busy} onClick={() => void start('free')}>New route <ArrowRight size={14}/></button>}
    </div>
    {game.example_route?.length ? <details className="route-reveal">
      <summary>Reveal an example route</summary>
      <p>{[game.start_word, ...game.example_route].map(wordText).join(' → ')}</p>
      <p>These moves build enough similarity to reach the goal. Momentum makes the order matter.</p>
    </details> : null}
    {game.mode === 'daily' && <p className="completion-note">{game.practice ? 'Practice run' : 'Daily result saved in this browser'} <span aria-hidden="true">·</span> <NextDaily calendar={calendar}/></p>}
    {shareError && <div className="share-fallback"><p>Copy your spoiler-free result.</p><textarea readOnly aria-label="Shareable result" value={text} onFocus={event => event.currentTarget.select()}/></div>}
  </motion.div>
}
function SetupPanel() {
  const {busy, setupError, initialize} = useGameStore()
  return <div className="setup-panel">
    <div className="setup-orbit"><Orbit size={54} strokeWidth={0.9}/><span/></div>
    <h2>{busy ? 'Loading the puzzle…' : 'The puzzle couldn’t load'}</h2>
    {setupError && <p className="setup-error" role="alert"><Info size={16}/><span>{setupError}</span></p>}
    {busy ? <LoaderCircle size={21} className="spin"/> : <button className="primary-button" onClick={initialize}><RefreshCw size={16}/> Try again</button>}
  </div>
}
function MoveFeedback({move, remaining}: {move: Move; remaining: number}) {
  const direction = move.delta > 0.005 ? 'Closer' : move.delta < -0.005 ? 'Farther away' : 'About the same'
  const rank = move.semantic?.rank
  return <div className="move-feedback">
    <strong className={direction === 'Closer' ? 'positive' : direction === 'Farther away' ? 'negative' : undefined}>
      {wordText(move.word)} · {direction}
    </strong>
    <span>{signedScore(move.delta)} similarity · {remaining} {remaining === 1 ? 'move' : 'moves'} left</span>
    {rank && <small>Word rank #{rank.toLocaleString()} · {move.semantic?.bucket}</small>}
    {move.normalization_message && <small className="normalization-message">{move.normalization_message}</small>}
    {direction !== 'Closer' && <small className="normalization-message">Try a different association with the destination.</small>}
  </div>
}
function MoveHistory({game}: {game: Game}) {
  const [expanded, setExpanded] = useState(true)
  return <section className="history-panel" aria-labelledby="history-heading"><div className="section-title"><h2 id="history-heading"><button className="history-toggle" aria-expanded={expanded} aria-controls="history-content" onClick={() => setExpanded(!expanded)}><ChevronDown size={15} className={expanded ? '' : 'collapsed'}/> Your journey <span>{game.history.length.toString().padStart(2, '0')}</span></button></h2><span className="history-caption">Every word takes you somewhere.</span></div>
    <div id="history-content" hidden={!expanded}>{game.history.length === 0 ? <div className="empty-history"><span className="empty-route"><span/><span/><span/></span><div>Your first move is a word away.<p>Try a word that connects {wordText(game.start_word)} to {wordText(game.target_word)}.</p></div></div> : <div className="history-scroll"><table className="history-table"><thead><tr><th>MOVE</th><th>WORD</th><th>SIMILARITY</th><th>CHANGE</th><th className="efficiency-column">EFFICIENCY</th></tr></thead><tbody>{[...game.history].reverse().map(move => <motion.tr key={move.number} initial={{opacity: 0, y: -5}} animate={{opacity: 1, y: 0}}><td><span className="move-number">{move.number.toString().padStart(2, '0')}</span></td><td className="history-word"><span>{move.word} {move.power_shot && <Zap size={12}/>}</span>{move.semantic && <small className="history-rank">#{move.semantic.rank.toLocaleString()} · {move.semantic.bucket}</small>}{move.normalization_message && <small className="history-normalization">Using “{move.resolved_word}”</small>}</td><td className="similarity-cell"><span>{score(move.similarity_before)}</span><ArrowRight size={11}/>{score(move.similarity_after)}</td><td><span className={`delta ${move.delta >= 0 ? 'positive' : 'negative'}`}>{move.delta >= 0 ? <ArrowUpRight size={14}/> : <ArrowDownRight size={14}/>} {move.delta >= 0 ? '+' : ''}{move.delta.toFixed(3)}</span></td><td className="efficiency-column mono">{move.efficiency.toFixed(2)}</td></motion.tr>)}</tbody></table></div>}</div>
  </section>
}
function StatsContent() {
  const {results, mode} = useGameStore()
  const rounds = results.filter(result => result.mode === mode)
  const stats = calculateStats(rounds)
  const metrics = [
    {value: stats.played, label: 'Played'},
    {value: `${stats.winPercentage}%`, label: 'Win rate'},
    {value: stats.averageMoves, label: 'Avg. winning moves'},
  ]
  if (mode === 'daily') metrics.push({value: stats.streak, label: 'Win streak'})
  return <>
    <p className="modal-intro">{mode === 'daily' ? 'Daily challenge' : 'Free play'}</p>
    <div className="stats-grid">{metrics.map(metric => <div key={metric.label}><strong>{metric.value}</strong><span>{metric.label}</span></div>)}</div>
    <div className="record-row"><span><Trophy size={16}/> Best win</span><strong>{stats.best ? `${stats.best} moves` : '—'}</strong></div>
    {mode === 'daily' && <div className="record-row"><span><Flame size={16}/> Longest win streak</span><strong>{stats.longestStreak} days</strong></div>}
    <h3 className="modal-section-title">Recent journeys</h3>
    {rounds.length ? <div className="recent-results">{rounds.slice(-8).reverse().map(result => <div key={result.id}>
      <span className={result.status === 'won' ? 'positive' : 'subtle'} title={result.status === 'won' ? 'Won' : 'Out of moves'}>
        {result.status === 'won' ? <CheckCircle2 size={15}/> : <Orbit size={15}/>}
      </span>
      <span>{result.daily_date ? dateLabel(result.daily_date) : new Date(result.completed_at).toLocaleDateString()}</span>
      <span className="mono">{result.moves} moves</span>
    </div>)}</div> : <p className="empty-stats">Your first completed journey will appear here.</p>}
    <p className="modal-footnote">Statistics are stored in this browser.{mode === 'daily' && ' Your first completed result counts for each daily puzzle.'}</p>
  </>
}
function HelpContent() {
  return <>
    <p className="modal-intro">If you’re going from “ocean” to “journey”, try “sail” as a first move.</p>
    <div className="help-example" aria-hidden="true"><span>ocean</span><ArrowRight size={17}/><span className="help-word">sail</span><ArrowRight size={17}/><span>journey</span></div>
    <ol className="help-steps">
      <li><div><h3>Choose a related word</h3><p>Your word pulls your position toward its meaning. You can repeat a word. The destination word itself is off limits.</p></div></li>
      <li><div><h3>Watch your position</h3><p>Part of the last move carries into the next. Higher similarity means your position is closer to the goal. Word rank describes how closely the word itself relates to the destination.</p></div></li>
      <li><div><h3>Reach the goal before you run out of moves</h3><p>The daily gives you six moves and one optional hint. The hint uses no moves and appears on your shared result.</p></div></li>
    </ol>
    <div className="info-callout"><Info size={18}/><p>The 2D and 3D maps approximate relationships between 300-dimensional word vectors. Use the similarity meter to judge progress.</p></div>
    <p className="modal-footnote">A new puzzle opens at midnight UTC. Move previews are available in daily practice and Free Play.</p>
  </>
}
function SettingsContent() {
  const {settings, updateSettings} = useGameStore()
  return <><label className="setting-row"><span><strong>Reduced motion</strong><small>Keep transitions and the semantic map still.</small></span><input type="checkbox" role="switch" checked={settings.reducedMotion} onChange={event => updateSettings({reducedMotion: event.target.checked})}/></label><label className="setting-row"><span><strong>Landmark labels</strong><small>Show nearby words on the semantic map.</small></span><input type="checkbox" role="switch" checked={settings.showLabels} onChange={event => updateSettings({showLabels: event.target.checked})}/></label><label className="setting-row"><span><strong>Free Play previews</strong><small>See where a word will move you before submitting.</small></span><input type="checkbox" role="switch" checked={settings.previewFree} onChange={event => updateSettings({previewFree: event.target.checked})}/></label><label className="setting-row"><span><strong>Daily practice previews</strong><small>Preview moves when practicing a daily puzzle.</small></span><input type="checkbox" role="switch" checked={settings.previewDaily} onChange={event => updateSettings({previewDaily: event.target.checked})}/></label><label className="setting-row"><span><strong>Follow player in 3D</strong><small>Move the camera with your position.</small></span><input type="checkbox" role="switch" checked={settings.followPlayer} onChange={event => updateSettings({followPlayer: event.target.checked})}/></label><div className="info-callout"><Info size={18}/><p>Your device’s reduced-motion preference is also respected. Settings are saved in this browser.</p></div></>
}
export default function App() {
  const {game, model, calendar, mode, difficulty, busy, error, hint, hintMessage, settings, initialize, refreshCalendar, openToday, practice, start, submit, getHint, dismissError} = useGameStore()
  const [dialog, setDialog] = useState<'help' | 'stats' | 'settings' | 'archive' | null>(null), [word, setWord] = useState(''), [power, setPower] = useState(false), [replayKey, setReplayKey] = useState(0)
  const input = useRef<HTMLInputElement>(null), prefersReduced = useReducedMotion()
  const practiceRun = Boolean(game?.practice)
  const previewsEnabled = game?.mode === 'daily' ? practiceRun && settings.previewDaily : settings.previewFree
  const previewState = useMovePreview(game, word, power, previewsEnabled && !busy && !dialog)
  useEffect(() => {void initialize()}, [initialize])
  useEffect(() => {
    function checkCalendar() {
      if (document.visibilityState === 'visible' && calendar?.today !== utcDay()) void refreshCalendar()
    }
    const timer = window.setInterval(checkCalendar, 15000)
    document.addEventListener('visibilitychange', checkCalendar)
    return () => {
      window.clearInterval(timer)
      document.removeEventListener('visibilitychange', checkCalendar)
    }
  }, [calendar?.today, refreshCalendar])
  useEffect(() => {setWord(''); setPower(false)}, [game?.id])
  useEffect(() => {
    if (game?.status !== 'playing' || dialog || !window.matchMedia('(min-width: 769px) and (pointer: fine)').matches) return
    const frame = requestAnimationFrame(() => input.current?.focus({preventScroll: true}))
    return () => cancelAnimationFrame(frame)
  }, [game?.id, game?.status, dialog])
  useEffect(() => {if (game && game.status !== 'playing') setReplayKey(value => value + 1)}, [game?.id, game?.status])
  async function move(event: FormEvent) {event.preventDefault(); if (!word.trim() || busy) return; if (await submit(word, power)) {setWord(''); setPower(false)} input.current?.focus({preventScroll: true})}
  function closeDialog() {setDialog(null)}
  const current = game?.history.at(-1)
  const progress = game ? Math.max(0, Math.min(100, (game.similarity - game.initial_similarity) / Math.max(0.001, game.threshold - game.initial_similarity) * 100)) : 0
  const dailyDate = game?.daily_date ?? calendar?.today ?? utcDay()
  const newerPuzzle = mode === 'daily' && calendar && dailyDate !== calendar.today
  return <MotionConfig reducedMotion={settings.reducedMotion || prefersReduced ? 'always' : 'user'}><div className="app-shell" data-reduced-motion={settings.reducedMotion || prefersReduced ? "true" : "false"}><header className="site-header"><Logo/><nav className="mode-selector" aria-label="Game mode"><button className={mode === 'daily' ? 'active' : ''} aria-pressed={mode === 'daily'} disabled={busy} onClick={() => {if (mode !== 'daily') void start('daily'); else if (practiceRun || newerPuzzle) void openToday()}}><span className="tab-dot"/> Daily challenge</button><button className={mode === 'free' ? 'active' : ''} aria-pressed={mode === 'free'} disabled={busy} onClick={() => {if (mode !== 'free') void start('free')}}>Free play</button></nav><div className="header-actions"><button className="icon-button" aria-label="Puzzle archive" title="Puzzle archive" onClick={() => {dismissError(); setDialog('archive')}}><CalendarDays size={19}/></button><button className="icon-button" aria-label="How to play" title="How to play" onClick={() => setDialog('help')}><CircleHelp size={19}/></button><button className="icon-button" aria-label="Statistics" title="Statistics" onClick={() => setDialog('stats')}><BarChart3 size={19}/></button><button className="icon-button" aria-label="Settings" title="Settings" onClick={() => setDialog('settings')}><Settings2 size={19}/></button></div></header>
    <main><section className="page-intro"><div>
      <h1>{mode === 'free' ? 'Free play' : practiceRun ? 'Daily practice' : 'Daily challenge'}</h1>
      <p>Play words that pull you closer to the destination. Reach the similarity goal before your moves run out.</p>
    </div></section>
    {(newerPuzzle || practiceRun) && <div className="daily-notice">
      <p>{practiceRun ? 'Practice runs stay out of daily stats.' : game?.status === 'playing' ? 'A new puzzle is available. You can finish this one first.' : 'A new daily puzzle is available.'}</p>
      <button className="text-button" type="button" disabled={busy} onClick={() => void openToday()}>Open today’s puzzle <ArrowRight size={14}/></button>
    </div>}
      <div className="game-meta"><div className="daily-badge">{mode === 'daily' ? <><span className="live-dot"/> <time className="date-label" dateTime={dailyDate}>{dateLabel(dailyDate)}</time></> : <><Sparkles size={13}/> FREE PLAY <span className="meta-divider">/</span><label className="difficulty-select"><span className="sr-only">Difficulty</span><select value={difficulty} disabled={busy} onChange={event => void start('free', event.target.value as Difficulty)}><option value="easy">Easy · 8 moves</option><option value="medium">Medium · 6 moves</option><option value="hard">Hard · 5 moves</option></select></label></>}</div><span className="level-tag">{game?.difficulty ?? difficulty}<span className="difficulty-bars"><i/><i className={(game?.difficulty ?? difficulty) !== 'easy' ? 'on' : ''}/><i className={(game?.difficulty ?? difficulty) === 'hard' ? 'on' : ''}/></span></span></div>
      <section className="game-board" aria-label="Semantix game"><div className="level-header"><div className="word-pair"><div className="word-card"><span className="eyebrow"><i className="key-dot key-start"/> STARTING WORD</span><strong>{game ? wordText(game.start_word) : 'A beginning'}</strong></div><span className="word-arrow"><ArrowRight size={22} strokeWidth={1}/></span><div className="word-card target-word"><span className="eyebrow"><Target size={11}/> YOUR DESTINATION</span><strong>{game ? wordText(game.target_word) : 'A discovery'}</strong></div></div><div className="moves-remaining"><span className="eyebrow">MOVES LEFT</span><div><strong>{game ? game.moves_remaining.toString().padStart(2, '0') : '—'}</strong><span>/ {game?.move_limit ?? '—'}</span></div><div className="move-dots">{Array.from({length: game?.move_limit ?? 6}, (_, i) => <i key={i} className={game && i < game.moves_used ? 'used' : ''}/>)}</div></div></div>
        <div className="proximity-bar"><div className="proximity-label"><span className="eyebrow">TARGET PROXIMITY</span><strong>{game?.feedback ?? 'Ready when you are'}{current && <span className={`proximity-delta ${current.delta >= 0 ? 'positive' : 'negative'}`}>{current.delta >= 0 ? <ArrowUpRight size={14}/> : <ArrowDownRight size={14}/>} {current.delta >= 0 ? '+' : ''}{current.delta.toFixed(3)}</span>}</strong></div><div className="proximity-meter"><div className="meter-track" role="meter" aria-label="Cosine similarity toward the target" aria-valuemin={-1} aria-valuemax={1} aria-valuenow={game?.similarity ?? 0} aria-valuetext={game ? `${score(game.similarity)} similarity; winning threshold ${score(game.threshold)}` : 'Loading'}><motion.div initial={false} animate={{width: `${progress}%`}} transition={{duration: 0.6}}/><span className="meter-target"><Target size={14}/></span></div><div className="meter-caption"><span>Starting point</span><span>Goal {game ? score(game.threshold) : '—'}</span></div></div><div className="similarity-value"><strong>{game ? score(game.similarity) : '—'}</strong><span>COSINE SIMILARITY</span></div></div>
        {game && <section className="input-section" aria-label={game.status === 'playing' ? 'Enter your next move' : 'Puzzle result'}>
          {game.status === 'playing' ? <>
            <div className="input-label"><label htmlFor="word-input">Where will your next word take you?</label></div>
            <form className={`word-form ${error ? 'has-error' : ''}`} onSubmit={move} aria-busy={busy}>
              <Command className="input-symbol" size={22} strokeWidth={1.3}/>
              <input id="word-input" ref={input} value={word} onChange={event => {
                setWord(event.target.value)
                if (error) dismissError()
              }} placeholder="Enter a related word" autoComplete="off" autoCapitalize="none" autoCorrect="off"
                inputMode="text" enterKeyHint="go" spellCheck={false} maxLength={64} readOnly={busy}
                aria-invalid={Boolean(error && dialog !== 'archive')} aria-describedby={error && dialog !== 'archive' ? 'move-error input-help' : 'input-help'}/>
              {word && <button className="clear-word icon-button" type="button" aria-label="Clear word" disabled={busy} onClick={() => {
                setWord('')
                dismissError()
                input.current?.focus({preventScroll: true})
              }}><X size={16}/></button>}
              <button className="submit-button" type="submit" aria-label="Make a move" disabled={busy || !word.trim()}>
                {busy ? <LoaderCircle className="spin" size={18}/> : <><span>Make a move</span><ArrowRight size={18}/></>}
              </button>
            </form>
            <div className="input-bottom">
              <p id="input-help">The destination word is off limits. Invalid words cost no moves.</p>
              <div className="input-options">
                {game.power_shots_remaining > 0 && <button className={`text-button ${power ? 'selected' : ''}`} aria-pressed={power} onClick={() => setPower(!power)}>
                  <Zap size={13}/> Power ({game.power_shots_remaining})
                </button>}
                <button className="hint-button" disabled={!game.hints_remaining || busy} onClick={() => void getHint()}>
                  <Lightbulb size={14}/> {game.hints_remaining ? 'Need a nudge?' : 'No hints left'}<span>{game.hints_remaining}</span>
                </button>
              </div>
            </div>
            {error && dialog !== 'archive' && <p className="move-error" id="move-error" role="alert"><Info size={15}/>{error}</p>}
            {previewsEnabled && word.trim() && !error && <div className={`preview-feedback ${previewState.error ? 'preview-unavailable' : ''}`} aria-live="polite">
              {previewState.pending ? <><LoaderCircle size={13} className="spin"/> Calculating preview…</> :
                previewState.preview ? <>
                  <span>Preview {signedScore(previewState.preview.delta)} similarity{previewState.preview.would_win ? ' · Reaches the goal' : ''}</span>
                  {previewState.preview.semantic && <small>Word rank #{previewState.preview.semantic.rank.toLocaleString()} · {previewState.preview.semantic.bucket}</small>}
                  {previewState.preview.normalization_message && <small>{previewState.preview.normalization_message}</small>}
                </> : previewState.error ? <><Info size={13}/><span>{previewState.error}</span></> : null}
            </div>}
            {hint && <p className="hint-message" role="status"><Lightbulb size={15}/> Consider the word <button disabled={busy} onClick={() => {
              setWord(wordText(hint))
              dismissError()
              input.current?.focus({preventScroll: true})
            }}>{wordText(hint)} <ChevronRight size={13}/></button>{hintMessage && <small>{hintMessage}</small>}</p>}
            <div role="status" aria-atomic="true">
              {current && <MoveFeedback move={current} remaining={game.moves_remaining}/>}
            </div>
            {(game.mode === 'free' || game.practice) && <div className="round-controls">
              <button className="text-button" disabled={busy} onClick={() => void start(game.mode, game.difficulty, true)}><RefreshCw size={13}/> Retry puzzle</button>
              {game.mode === 'free' && <button className="text-button" disabled={busy} onClick={() => void start('free')}><ArrowRight size={13}/> New Free Play puzzle</button>}
            </div>}
          </> : <Completion key={game.id} game={game} calendar={calendar} onReplay={() => {
            setReplayKey(value => value + 1)
            document.getElementById('game-map')?.scrollIntoView({block: 'nearest'})
          }}/>}
        </section>}
        <div id="game-map">
        {game ? <SemanticMap game={game} labels={settings.showLabels} reduced={!!(settings.reducedMotion || prefersReduced)} preview={previewState.preview} followPlayer={settings.followPlayer} replayKey={replayKey}/> : <SetupPanel/>}
        </div>
      </section>
      <p className="map-disclaimer"><Info size={12}/> Map positions are approximate. The similarity score determines your progress.</p>
      {game && <MoveHistory game={game}/>}
      {mode === 'daily' && game?.status === 'playing' && !practiceRun && <div className="bottom-note"><NextDaily calendar={calendar}/></div>}
    </main><footer><Logo/><span/><span className="engine-status"><span className={`status-dot ${model?.status === 'ready' && game ? 'ready' : ''}`}/>{model?.status === 'ready' && game ? 'Google Word2Vec · 300D' : 'Google Word2Vec'}</span></footer>
    <AnimatePresence>{dialog && <Modal title={dialog === 'help' ? 'How to play' : dialog === 'stats' ? 'Statistics' : dialog === 'archive' ? 'Puzzle archive' : 'Settings'} onClose={closeDialog}>
      {dialog === 'help' ? <HelpContent/> : dialog === 'stats' ? <StatsContent/> : dialog === 'settings' ? <SettingsContent/> :
        <ArchiveContent calendar={calendar} busy={busy} error={error} onPractice={day => void practice(day).then(opened => {if (opened) closeDialog()})}/>}
    </Modal>}</AnimatePresence>
    {error && dialog !== 'archive' && game?.status !== 'playing' && <div className="toast" role="alert"><Info size={15}/>{error}<button className="icon-button" onClick={dismissError} aria-label="Dismiss error"><X size={15}/></button></div>}
  </div></MotionConfig>
}
