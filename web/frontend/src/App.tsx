import { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react'
import { useAddBooks } from './AddBooks'
import { api, ApiError, type Book, type Job, type ShelfFolder, type System, type Work } from './api'
import { pageFilter } from './bookStatus'
import { go, setTitleProgress, useRoute, useWork } from './hooks'
import { typesetPercent } from './jobText'
import { BookScreen } from './screens/BookScreen'
import { FolderScreen } from './screens/FolderScreen'
import { Home } from './screens/Home'
import { SettingsScreen } from './screens/SettingsScreen'
import { SetupScreen } from './screens/SetupScreen'
import { Rail } from './Rail'
import { Toasts, type Toast, type ToastAction, type Tone } from './Toasts'

type AppContext = {
  system: System | null
  refreshSystem: () => Promise<void>
  books: Book[]
  shelfFolders: ShelfFolder[]
  booksLoaded: boolean
  booksError: string
  booksLoading: boolean
  refreshBooks: () => Promise<void>
  work: Work
  job: Job | null // work.job
  receive: (state: Work) => void
  catchUp: (revision: number) => Promise<void>
  toast: (text: string, tone?: Tone, action?: ToastAction) => number // 알림 번호
  closeToast: (id: number) => void
  fail: (error: unknown) => void // 하려던 일이 실패한 까닭을 알린다 — 번역 AI를 연결해야 하면 가는 길도 붙인다
  adding: boolean // 만화를 넣는 중
  addBooks: (archives: boolean) => Promise<void> // 폴더나 압축 파일 고르기 창을 열어 만화 넣기 — 책장 폴더를 보고 있으면 그 폴더에
}

const AI_NEEDED = 428 // 번역 AI를 연결해야 할 수 있는 일 (web/server.py)
const LOGIN_ASKS = 15 // 로그인 상태를 모를 때 다시 물어보는 횟수

const Ctx = createContext<AppContext | null>(null)
export const useApp = () => useContext(Ctx)!

export function App() {
  const route = useRoute()
  const { work, connected, receive, catchUp } = useWork()
  const { job } = work
  const [system, setSystem] = useState<System | null>(null)
  const [shelf, setShelf] = useState<{ books: Book[]; folders: ShelfFolder[] } | null>(null)
  const [booksError, setBooksError] = useState('')
  const [booksLoading, setBooksLoading] = useState(false)
  const shelfActive = useRef(true)
  const shelfRequest = useRef(0)
  const shelfTrigger = useRef<{ jobKey: string; connected: boolean } | null>(null)
  const books = shelf?.books ?? []
  const shelfFolders = shelf?.folders ?? []
  const booksLoaded = shelf !== null
  const [toasts, setToasts] = useState<Toast[]>([])
  const [skipSetup, setSkipSetup] = useState(false)

  const toast = useCallback((text: string, tone: Tone = 'info', action?: ToastAction) => {
    const id = Date.now() + Math.random()
    // 같은 오류가 되풀이되면 쌓지 않고 새것 하나만 둔다
    setToasts((list) => [...list.filter((t) => tone !== 'error' || t.tone !== 'error' || t.text !== text), { id, text, tone, action }])
    return id
  }, [])
  const closeToast = useCallback((id: number) => setToasts((list) => list.filter((t) => t.id !== id)), [])

  const fail = useCallback(
    (error: unknown) => {
      const connect = error instanceof ApiError && error.status === AI_NEEDED
      toast((error as Error).message, 'error', connect ? { label: '연결하기', run: () => go('settings/translate') } : undefined)
    },
    [toast],
  )

  const [systemFailed, setSystemFailed] = useState(false)
  const refreshSystem = useCallback(async () => {
    try {
      setSystem(await api<System>('/api/system'))
    } catch (error) {
      setSystemFailed(true)
      toast((error as Error).message, 'error')
    }
  }, [toast])

  const refreshBooks = useCallback(async () => {
    if (!shelfActive.current) return
    const request = ++shelfRequest.current
    setBooksLoading(true)
    try {
      const latest = await api<{ books: Book[]; folders: ShelfFolder[] }>('/api/books')
      if (request !== shelfRequest.current) return
      setShelf({ books: latest.books, folders: latest.folders })
      setBooksError('')
    } catch (error) {
      if (request === shelfRequest.current) {
        setBooksError(error instanceof Error && error.message ? error.message : '알 수 없는 오류')
      }
    } finally {
      if (request === shelfRequest.current) setBooksLoading(false)
    }
  }, [])

  useEffect(() => {
    refreshSystem()
  }, [refreshSystem])
  // 로그인 상태는 프로그램이 켜진 뒤 몇 초 지나야 안다 — 모르는 동안 몇 번만 다시 묻는다. 처음 실행이면 그동안 화면이 기다리므로 자주 묻는다
  const firstRun = booksLoaded && !books.length && !shelfFolders.length
  const [loginAsked, setLoginAsked] = useState(0)
  const loginUnknown = !!system?.translation_found && system.translation_login === null
  const askingLogin = loginUnknown && loginAsked < LOGIN_ASKS
  useEffect(() => {
    if (!askingLogin) return
    const timer = window.setTimeout(() => refreshSystem().finally(() => setLoginAsked((asked) => asked + 1)), firstRun ? 1000 : 5000)
    return () => window.clearTimeout(timer)
  }, [askingLogin, loginAsked, firstRun, refreshSystem])
  useEffect(() => {
    shelfActive.current = true
    return () => {
      shelfActive.current = false
      ++shelfRequest.current
      shelfTrigger.current = null
    }
  }, [])

  // 작업이 시작되거나 끝날 때, 끊겼던 연결이 돌아올 때 책장 상태를 한 번 다시 읽는다 (쪽마다 다시 읽지는 않는다) — 두 변화가 함께 와도 한 번만 읽는다.
  const jobKey = job ? `${job.book_id}:${job.started_at}:${job.status}` : ''
  useEffect(() => {
    const previous = shelfTrigger.current
    shelfTrigger.current = { jobKey, connected }
    if (!previous || (jobKey && jobKey !== previous.jobKey) || (connected && !previous.connected)) {
      refreshBooks()
    }
  }, [jobKey, connected, refreshBooks])

  // 탐색기에서 책장 폴더나 원본을 바꾸고 돌아왔을 수 있다 — 책장과 폴더 화면은 창으로 돌아올 때 다시 읽는다 (책 화면은 스스로 한다)
  const onShelf = !route[0] || route[0] === 'folder' || route[0] === 'find'
  useEffect(() => {
    if (!onShelf) return
    const onReturn = () => document.visibilityState === 'visible' && refreshBooks()
    window.addEventListener('focus', onReturn)
    document.addEventListener('visibilitychange', onReturn)
    return () => {
      window.removeEventListener('focus', onReturn)
      document.removeEventListener('visibilitychange', onReturn)
    }
  }, [onShelf, refreshBooks])

  // 창 제목에 진행을 붙인다 — 다른 창을 보고 있어도 작업 표시줄에서 보이게
  const [dismissed, setDismissed] = useState('')
  const jobId = job ? `${job.book_id}:${job.started_at}` : ''
  useEffect(() => {
    const percent = job ? typesetPercent(job) : null
    setTitleProgress(job?.status === 'running' ? `(${percent !== null ? `${percent}%` : '진행 중'}) ` : '')
  }, [job])

  // 설정을 고쳐야 풀리는 알림(깨진 사전 등)은 그 책 화면 밖에서도 놓치지 않게 닫을 때까지 띄운다. 작업마다 한 번
  const told = useRef('')
  const fixable = job?.status === 'running' ? job.notices.find((notice) => notice.settings) : undefined
  const watching = route[0] === 'book' && route[1] === job?.book_id && route[2] !== 'page'
  useEffect(() => {
    if (!fixable || told.current === jobId) return
    told.current = jobId
    if (!watching) toast(fixable.message, 'error', { label: '설정 보기', run: () => go(`settings/${fixable.settings}`) })
  }, [fixable, jobId, watching, toast])

  // 고른 설정을 쓰지 못하는 것(깨진 설정 파일, 없어진 글꼴)도 닫을 때까지 띄운다. 같은 글은 한 번만 — 설정 화면은 스스로 보인다
  const warned = useRef(new Set<string>())
  const inSettings = route[0] === 'settings'
  useEffect(() => {
    for (const { message, settings } of system?.notices ?? []) {
      if (warned.current.has(message)) continue
      warned.current.add(message)
      if (!inSettings) toast(message, 'error', { label: '설정 보기', run: () => go(settings ? `settings/${settings}` : 'settings') })
    }
  }, [system, inSettings, toast])

  // 먹 기둥의 작업 표시는 그 책 화면 밖에서만 (책 화면에는 진행 띠가 있다)
  const showJob = !!job && dismissed !== jobId && !(route[0] === 'book' && route[1] === job.book_id)
  // 번역 AI가 하나도 없거나, 처음 실행인데(책장이 비어 있다) 아직 로그인한 AI가 없으면 연결부터 한다. 연결돼 있으면 바로 책장으로.
  // 로그인했는지 확인하는 동안에는 어느 화면도 먼저 보이지 않는다
  const checkingLogin = firstRun && askingLogin && !skipSetup
  const needsSetup = system !== null && !skipSetup && !checkingLogin && (!system.translation_found || (firstRun && !system.translation_login))
  const shownFolder = route[0] === 'folder' ? shelfFolders.find((folder) => folder.id === route[1]) ?? null : null
  const adder = useAddBooks({ toast, refreshBooks }, { folder: shownFolder, blocked: needsSetup || checkingLogin || !booksLoaded })
  const shelfFailure = booksError ? (
    <div className={booksLoaded ? 'notice warning' : 'notice error'} role={booksLoaded ? 'status' : 'alert'}>
      <span className="grow">
        {booksLoaded ? '책장 정보를 새로 받지 못했습니다. 기존 목록을 유지합니다.' : '책장을 불러오지 못했습니다.'} {booksError}
      </span>
      <button className="btn small" onClick={refreshBooks} disabled={booksLoading}>
        다시 시도
      </button>
    </div>
  ) : null

  let screen
  let showShelfRefreshError = false
  if (needsSetup) screen = <SetupScreen onSkip={() => setSkipSetup(true)} />
  else if (route[0] === 'book' && route[1])
    screen = (
      <BookScreen
        key={route[1]}
        id={route[1]}
        page={route[2] === 'page' ? Number(route[3]) || null : null}
        only={pageFilter(route[2] === 'page' ? route[4] : route[2] === 'only' ? route[3] : '')}
        resume={route[2] === 'read'}
      />
    )
  else if (route[0] === 'settings') screen = <SettingsScreen area={route[1] ?? ''} />
  else if (!booksLoaded || (firstRun && !system && !systemFailed)) screen = shelfFailure ?? <p role="status">책장을 불러오는 중…</p>
  else if (checkingLogin) screen = <p role="status">번역 AI에 로그인돼 있는지 확인하는 중…</p>
  else {
    showShelfRefreshError = true
    if (route[0] === 'folder' && route[1]) screen = <FolderScreen key={route[1]} id={route[1]} query={route[2] === 'find' ? route[3] ?? '' : ''} />
    else screen = <Home query={route[0] === 'find' ? route[1] ?? '' : ''} />
  }

  return (
    <Ctx.Provider value={{ system, refreshSystem, books, shelfFolders, booksLoaded, booksError, booksLoading, refreshBooks, work, job, receive, catchUp, toast, closeToast, fail, adding: adder.adding, addBooks: adder.pick }}>
      <a
        className="skip-link"
        href="#main"
        onClick={(e) => {
          e.preventDefault() // 주소의 #/… 경로를 바꾸지 않고 초점만 옮긴다
          document.getElementById('main')?.focus()
        }}
      >
        본문으로 바로 가기
      </a>
      {!connected && (
        <div className="banner" role="alert">
          딸깍 프로그램과 연결이 끊겼습니다. 딸깍을 실행한 창이 켜져 있는지 확인하세요. 다시 켜면 자동으로 연결됩니다.
        </div>
      )}
      <div className="app">
        <Rail route={route} job={showJob ? job : null} onDismiss={() => setDismissed(jobId)} guided={needsSetup} />
        <main className="main" id="main" tabIndex={-1}>
          {showShelfRefreshError && shelfFailure}
          {screen}
        </main>
      </div>
      {adder.layer}
      <Toasts list={toasts} onClose={closeToast} />
    </Ctx.Provider>
  )
}
