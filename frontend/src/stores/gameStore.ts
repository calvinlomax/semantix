import {create} from 'zustand'
import {persist} from 'zustand/middleware'
import {api, ApiError} from '../lib/api'
import {addResult, utcDay} from '../lib/stats'
import type {CompletedGame, DailyCalendar, Difficulty, Game, ModelStatus, Mode} from '../lib/types'

export type Settings = {reducedMotion: boolean; showLabels: boolean; previewDaily: boolean; previewFree: boolean; followPlayer: boolean}
export const defaultSettings: Settings = {reducedMotion: false, showLabels: true, previewDaily: false, previewFree: true, followPlayer: false}

interface GameState {
  game: Game | null; model: ModelStatus | null; calendar: DailyCalendar | null
  mode: Mode; difficulty: Difficulty; busy: boolean; error: string | null; setupError: string | null
  hint: string | null; hintMessage: string | null; results: CompletedGame[]; settings: Settings
  activeGames: Partial<Record<Mode, string>>; savedDaily: Game | null
  initialize: () => Promise<void>; refreshCalendar: () => Promise<void>
  start: (mode?: Mode, difficulty?: Difficulty, retry?: boolean) => Promise<void>
  openToday: () => Promise<void>; practice: (day: string) => Promise<boolean>
  submit: (word: string, power?: boolean) => Promise<boolean>; getHint: () => Promise<void>
  dismissError: () => void; updateSettings: (settings: Partial<Settings>) => void
}

const message = (error: unknown) => error instanceof Error ? error.message : 'Something went wrong. Please try again.'
const expired = (error: unknown) => error instanceof ApiError && error.code === 'game_expired'
const officialDaily = (game: Game) => game.mode === 'daily' && !game.practice
const dailySessionKey = 'semantix-official-session'
const dailyResultKey = 'semantix-official-result'

function readShared<T>(key: string): T | null {
  try {return JSON.parse(localStorage.getItem(key) ?? 'null') as T | null}
  catch {return null}
}

function writeShared(key: string, value: unknown) {
  try {localStorage.setItem(key, JSON.stringify(value))}
  catch { /* Browsers can disable local storage. */ }
}

async function loadDaily(state: GameState, today: string, resume: boolean) {
  const load = async () => {
    const id = readShared<string>(dailySessionKey) ?? state.activeGames.daily
    const saved = readShared<Game>(dailyResultKey) ?? state.savedDaily
    if (id) {
      try {
        const game = await api.history(id)
        if (officialDaily(game) && resume && game.daily_date !== today && game.status === 'playing' && (game.moves_used > 0 || game.hints_used)) {
          return game
        }
        if (saved?.daily_date === today) return saved
        if (officialDaily(game) && game.daily_date === today) {
          writeShared(dailySessionKey, game.id)
          return game
        }
      } catch (error) {
        if (!expired(error) && saved?.daily_date !== today) throw error
      }
    }
    if (saved?.daily_date === today) return saved
    const game = await api.daily()
    writeShared(dailySessionKey, game.id)
    return game
  }
  // Serialize first entry in browsers that support Web Locks so two tabs open the same run.
  return globalThis.navigator?.locks ? navigator.locks.request(dailySessionKey, load) : load()
}

function committed(state: GameState, game: Game) {
  const completedDaily = officialDaily(game) && game.status !== 'playing'
  const saved = completedDaily ? readShared<Game>(dailyResultKey) ?? state.savedDaily : state.savedDaily
  const firstDailyResult = completedDaily && (!saved?.daily_date || (game.daily_date && game.daily_date > saved.daily_date))
  if (firstDailyResult) writeShared(dailyResultKey, game)
  const results = saved ? addResult(state.results, saved) : state.results
  return {
    game, mode: game.mode,
    hint: game.last_hint?.word ?? null, hintMessage: game.last_hint?.normalization_message ?? null,
    results: addResult(results, game),
    activeGames: game.practice ? state.activeGames : {...state.activeGames, [game.mode]: game.id},
    savedDaily: firstDailyResult ? game : saved,
  }
}

export const useGameStore = create<GameState>()(persist((set, get) => ({
  game: null, model: null, calendar: null, mode: 'daily', difficulty: 'medium', busy: false, error: null, setupError: null,
  results: [], settings: defaultSettings, activeGames: {}, savedDaily: null, hint: null, hintMessage: null,
  refreshCalendar: async () => {
    try {set({calendar: await api.calendar()})}
    catch { /* Keep the last published calendar until the connection returns. */ }
  },
  initialize: async () => {
    if (get().busy) return
    set({busy: true, error: null, setupError: null})
    try {
      const [model, calendar] = await Promise.all([api.status(), api.calendar()])
      set({model, calendar})
      const state = get()
      let game: Game | undefined
      if (state.mode === 'free' && state.activeGames.free) {
        try {game = await api.history(state.activeGames.free)}
        catch (error) {if (!expired(error)) throw error}
      }
      if (!game) game = state.mode === 'daily' ? await loadDaily(state, calendar.today, true) : await api.newGame(state.difficulty)
      set(state => ({...committed(state, game), model: {...model, status: 'ready'}}))
    } catch (error) {set({setupError: message(error)})}
    finally {set({busy: false})}
  },
  start: async (mode = get().mode, difficulty = get().difficulty, retry = false) => {
    const previous = get().game
    if (get().busy) return
    set({busy: true, error: null, setupError: null})
    try {
      let game: Game | undefined
      if (retry && previous) {
        try {game = await api.newGame(difficulty, previous.id)}
        catch (error) {
          if (!expired(error) || !previous.daily_date || previous.daily_date === get().calendar?.today) throw error
          game = await api.practice(previous.daily_date)
        }
      } else if (mode === 'daily') {
        game = await loadDaily(get(), get().calendar?.today ?? utcDay(), true)
      } else if (previous?.mode !== 'free' && get().activeGames.free) {
        try {game = await api.history(get().activeGames.free!)}
        catch (error) {if (!expired(error)) throw error}
      }
      game ??= await api.newGame(difficulty)
      set(state => ({...committed(state, game), difficulty: game.mode === 'free' ? game.difficulty : state.difficulty}))
    } catch (error) {set({error: previous ? message(error) : null, setupError: previous ? null : message(error)})}
    finally {set({busy: false})}
  },
  openToday: async () => {
    if (get().busy) return
    set({busy: true, error: null})
    try {
      const calendar = await api.calendar()
      const game = await loadDaily(get(), calendar.today, false)
      set(state => ({...committed(state, game), calendar}))
    } catch (error) {set({error: message(error)})}
    finally {set({busy: false})}
  },
  practice: async day => {
    if (get().busy) return false
    set({busy: true, error: null})
    try {
      const game = await api.practice(day)
      set(state => committed(state, game))
      return true
    } catch (error) {set({error: message(error)}); return false}
    finally {set({busy: false})}
  },
  submit: async (word, power = false) => {
    const game = get().game
    if (!game || game.status !== 'playing' || get().busy) return false
    set({busy: true, error: null})
    try {
      const updated = await api.move(game, word, power)
      set(state => committed(state, updated))
      return true
    } catch (error) {
      set({error: message(error)})
      if (error instanceof ApiError && ['connection_error', 'stale_game', 'request_conflict', 'game_complete'].includes(error.code)) {
        try {
          const updated = await api.history(game.id)
          set(state => committed(state, updated))
          const move = updated.history[game.moves_used]
          if (move?.word === word.trim() && move.power_shot === power) {
            set({error: null})
            return true
          }
        } catch { /* Keep the draft and error, so the player can retry. */ }
      }
      return false
    } finally {set({busy: false})}
  },
  getHint: async () => {
    const game = get().game
    if (!game || get().busy || !game.hints_remaining) return
    set({busy: true, error: null})
    try {
      const result = await api.hint(game)
      const updated = {...game, last_hint: result, hints_remaining: result.remaining, hints_used: (game.hints_used ?? 0) + 1}
      set(state => committed(state, updated))
    } catch (error) {
      set({error: message(error)})
      if (error instanceof ApiError && ['connection_error', 'stale_game', 'game_complete'].includes(error.code)) {
        try {
          const updated = await api.history(game.id)
          set(state => ({...committed(state, updated), error: updated.last_hint ? null : state.error}))
        } catch { /* Keep the error visible while the server is unreachable. */ }
      }
    }
    finally {set({busy: false})}
  },
  dismissError: () => set({error: null}),
  updateSettings: settings => set(state => ({settings: {...state.settings, ...settings}})),
}), {
  name: 'semantix-v1',
  partialize: state => ({mode: state.mode, difficulty: state.difficulty, results: state.results, settings: state.settings, activeGames: state.activeGames, savedDaily: state.savedDaily}),
  merge: (persisted, current) => {
    const saved = persisted as Partial<GameState> | undefined
    return {...current, ...saved, settings: {...defaultSettings, ...saved?.settings}}
  },
}))
