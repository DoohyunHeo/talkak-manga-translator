import { useCallback, useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from 'react'
import {
  api,
  pageUrl,
  post,
  type Book,
  type DictionaryAdd,
  type DictionaryGuess,
  type Job,
  type Line,
  type LineEdit,
  type PageLines,
} from '../api'
import { useApp } from '../App'
import { ConfirmDialog } from '../ConfirmDialog'
import { useDocumentTitle, useFocusTrap, useNavigationGuard } from '../hooks'
import { ChevronLeft, ChevronRight, CloseIcon, EditIcon, FilmIcon } from '../icons'

type Props = {
  book: Book
  index: number
  fresh: Map<string, number>
  onIndex: (index: number) => void
  onClose: () => void
}

/** 쪽을 보는 방식 — 번역본, 원본, 둘을 나란히. */
type Mode = 'translated' | 'original' | 'both'
const MODES: { id: Mode; label: string }[] = [
  { id: 'translated', label: '번역' },
  { id: 'original', label: '원본' },
  { id: 'both', label: '나란히' },
]
const MODE_KEY = 'reader.mode'
const STRIP_KEY = 'reader.strip'

/** 지난번 보기 방식 — 예전 '원본도 보기'를 켜 두었으면 나란히로 시작한다. */
function loadMode(): Mode {
  try {
    const saved = localStorage.getItem(MODE_KEY)
    if (saved === 'translated' || saved === 'original' || saved === 'both') return saved
    return localStorage.getItem('viewer.showOriginal') === '1' ? 'both' : 'translated'
  } catch {
    return 'translated'
  }
}

/** 쪽 띠를 펼칠지 — 처음에는 넓은 창에서만 펼친다. */
function loadStrip(): boolean {
  try {
    const saved = localStorage.getItem(STRIP_KEY)
    return saved === null ? window.innerWidth > 760 : saved === '1'
  } catch {
    return true
  }
}

function remember(key: string, value: string) {
  try {
    localStorage.setItem(key, value)
  } catch {
    // 저장하지 못해도 이번에 연 동안은 그대로 보인다
  }
}

const isTyping = (target: EventTarget | null) =>
  target instanceof HTMLElement && (target.isContentEditable || Boolean(target.closest('textarea, input, select')))

const isComposing = (e: KeyboardEvent) => e.isComposing || e.keyCode === 229

/** 고치기 칸에 적는 값 — 크기·각도는 적은 글 그대로(빈 값 = 자동), 기울여 쓰기는 자동·켬·끔. */
type Draft = {
  translation: string
  font: string
  size: string
  style: string
  weight: string
  slant: 'auto' | 'on' | 'off'
  angle: string
  offset: [number, number] | null
}

/** 사전에 넣을 항목 — old는 이 책에서 그 원문을 옮긴 표기(빈 값이면 책 대사는 그대로 둔다). */
type TermEntry = { source: string; target: string; old: string }

const TERM_SOURCE_MAX = 40 // 서버 사전 원문 길이 상한과 같다
const TERM_TARGET_MAX = 30

const STATUS_TEXT: Record<string, string> = { excluded: '번역 안 함', failed: '번역 못 함', pending: '번역 전' }

const slantKey = (value: boolean | null | undefined): Draft['slant'] => (value == null ? 'auto' : value ? 'on' : 'off')
const slantValue = (key: Draft['slant']) => (key === 'auto' ? null : key === 'on')

const sameOffset = (a: [number, number] | null, b: [number, number] | null) =>
  (a?.[0] ?? 0) === (b?.[0] ?? 0) && (a?.[1] ?? 0) === (b?.[1] ?? 0)

/** 글 상자를 옮긴 만큼 민 상자. */
const shifted = (box: Line['box'], offset: [number, number] | null): Line['box'] =>
  offset ? [box[0] + offset[0], box[1] + offset[1], box[2] + offset[0], box[3] + offset[1]] : box

/** 대사의 저장된 값에 아직 저장하지 않은 고침을 얹은 칸 값. */
function draftOf(line: Line, edit: LineEdit = {}): Draft {
  const size = 'size' in edit ? edit.size : line.size
  const angle = 'angle' in edit ? edit.angle : line.angle
  return {
    translation: edit.translation ?? line.translation,
    font: edit.font ?? line.font,
    size: size == null ? '' : String(size),
    style: edit.style ?? line.style,
    weight: edit.weight ?? line.weight,
    slant: slantKey('slant' in edit ? edit.slant : line.slant),
    angle: angle == null ? '' : String(angle),
    offset: 'offset' in edit ? (edit.offset ?? null) : line.offset,
  }
}

/** 빈 칸은 null(자동), 숫자가 아니거나 범위 밖이면 오류 글. */
function readNumber(text: string, [low, high]: [number, number], what: string, unit: string): number | null | string {
  if (!text.trim()) return null
  const value = Number(text)
  if (!Number.isFinite(value)) return `${what}는 숫자로 입력하세요.`
  if (value < low || value > high) return `${what}는 ${low}~${high}${unit} 사이로 입력하세요.`
  return value
}

/** 칸 값에서 저장된 값과 다른 칸만 고침으로 — 크기·각도가 올바르지 않으면 오류 글. */
function editOf(line: Line, draft: Draft, page: PageLines): LineEdit | string {
  const edit: LineEdit = {}
  const text = draft.translation.trim()
  if (text !== line.translation.trim()) edit.translation = text
  if (draft.font !== line.font) edit.font = draft.font
  if (draft.style !== line.style) edit.style = draft.style
  if (draft.weight !== line.weight) edit.weight = draft.weight
  const slant = slantValue(draft.slant)
  if (slant !== line.slant) edit.slant = slant
  const size = readNumber(draft.size, page.size_range, '글자 크기', 'px')
  if (typeof size === 'string') return size
  if (size !== line.size) edit.size = size === null ? null : Math.round(size)
  const angle = readNumber(draft.angle, page.angle_range, '회전 각도', '°')
  if (typeof angle === 'string') return angle
  if (angle !== line.angle) edit.angle = angle
  if (!sameOffset(draft.offset, line.offset)) edit.offset = draft.offset
  return edit
}

type RetypesetTicket = { bookId: string; startedAt: number; pages: string[] }
type RetypesetOutcome = { kind: 'written'; at: number } | { kind: 'failed'; message: string } | { kind: 'unconfirmed' }

function samePages(pages: string[], expected: string[]) {
  return pages.length === expected.length && new Set(pages).size === pages.length && new Set(expected).size === expected.length &&
    expected.every((name) => pages.includes(name))
}

function retypesetTicket(job: Job | null | undefined, bookId: string, name: string, previous: Job | null, expected: string[]): RetypesetTicket | null {
  if (!job || job.book_id !== bookId || job.mode !== 'retypeset' || !Number.isFinite(job.started_at) ||
      job.started_at <= 0 || !Array.isArray(job.pages) || !job.pages.includes(name) || !samePages(job.pages, expected) ||
      (previous && job.started_at <= previous.started_at)) return null
  return { bookId, startedAt: job.started_at, pages: [...job.pages] }
}

function matchesRetypeset(ticket: RetypesetTicket, job: Job | null | undefined): job is Job {
  return !!job && job.book_id === ticket.bookId && job.mode === 'retypeset' && job.started_at === ticket.startedAt &&
    Array.isArray(job.pages) && samePages(job.pages, ticket.pages)
}

function retypesetOutcome(ticket: RetypesetTicket, job: Job | null | undefined, name: string): RetypesetOutcome | null {
  if (!matchesRetypeset(ticket, job) || !ticket.pages.includes(name)) return null
  // 작업이 끝났다는 것만으로는 모자란다 — 옛 그림이 남아 있을 뿐일 수 있어 이 쪽을 쓴 시각을 본다
  let writtenAt = 0
  for (const receipt of Array.isArray(job.done_pages) ? job.done_pages : []) {
    if (receipt?.name === name && Number.isFinite(receipt.at) && receipt.at >= ticket.startedAt) {
      writtenAt = Math.max(writtenAt, receipt.at)
    }
  }
  if (writtenAt) return { kind: 'written', at: writtenAt }
  if (job.status === 'done') return { kind: 'unconfirmed' }
  if (job.status === 'stopped' || job.status === 'error' || job.status === 'incomplete') {
    return { kind: 'failed', message: job.message }
  }
  return null
}

type ReaderVisit = { key: string }
type ReaderRequest = {
  visit: ReaderVisit
  name: string
  index: number
  bookId: string
  fileVersion: number
  phase: 'saving' | 'rendering'
  ticket: RetypesetTicket | null
  controller: AbortController
  timer: number
}

const START_TIMEOUT = 30_000
const RENDER_TIMEOUT = 90_000
const REFRESH_TIMEOUT = 4_000

/** 읽기 — 어두운 바탕에 쪽(또는 원본과 나란히), 아래 쪽 띠, 오른쪽 대사 목록에서 번역을 고친다. */
export function Reader({ book, index, fresh, onIndex, onClose }: Props) {
  const { job, toast } = useApp()
  const pages = book.pages ?? []
  const page = pages[index]
  const [mode, setMode] = useState<Mode>(loadMode)
  const [strip, setStrip] = useState(loadStrip)
  const [panel, setPanel] = useState(false)
  const [ratio, setRatio] = useState(0.707)
  const [lineState, setLines] = useState<{ bookId: string; data: PageLines } | null>(null)
  const lines = lineState?.bookId === book.id ? lineState.data : null
  const [edits, setEdits] = useState<Record<string, LineEdit>>({})
  // 저장해 이 쪽을 다시 쓰는 동안의 고침 — 새 그림이 올 때까지 미리 보기를 그대로 둔다
  const [applying, setApplying] = useState<Record<string, LineEdit>>({})
  const [openId, setOpenId] = useState<string | null>(null)
  const [draft, setDraft] = useState<Draft | null>(null)
  const [draftError, setDraftError] = useState('')
  const request = useRef<ReaderRequest | null>(null)
  const [activity, setActivity] = useState<{ key: string; phase: ReaderRequest['phase'] } | null>(null)
  const [renderNeeded, setRenderNeeded] = useState<Set<string>>(() => new Set())
  const [receiptVersions, setReceiptVersions] = useState<Map<string, number>>(() => new Map())
  const [fileVersions, setFileVersions] = useState<Map<string, number>>(() => new Map())
  const [expiredSnapshot, setExpiredSnapshot] = useState<{ ticket: RetypesetTicket; version: number } | null>(null)
  const visit = useRef<ReaderVisit | null>(null)
  const probe = useRef<AbortController | null>(null)
  const loadSequence = useRef(0)
  const lineLoadAbort = useRef<AbortController | null>(null)
  const latestJob = useRef(job)
  const [leave, setLeave] = useState<null | (() => void)>(null)
  const closeRef = useRef<HTMLButtonElement>(null)
  const rootRef = useRef<HTMLDivElement>(null)
  const stripRef = useRef<HTMLElement>(null)
  const listRef = useRef<HTMLOListElement>(null)
  useFocusTrap(rootRef, !leave) // 확인 창이 떠 있는 동안은 그 창이 초점을 맡는다
  useDocumentTitle(page ? `${index + 1}쪽 — ${book.title}` : book.title)
  const name = page?.name ?? ''
  const pageKey = JSON.stringify([book.id, name])
  const busy = activity?.key === pageKey ? activity.phase : ''
  const needsRender = renderNeeded.has(pageKey)
  const receiptVersion = receiptVersions.get(pageKey)
  const fileVersion = Math.max(page?.version ?? 0, fileVersions.get(pageKey) ?? 0)
  const eventVersion = Math.max(fresh.get(name) ?? 0, receiptVersion ?? 0)
  const typeset = !!page && (page.typeset || fileVersion > 0 || eventVersion > 0)
  // 파일 버전은 1/1000초, 작업이 알리는 쪽 시각은 초
  const version = receiptVersion !== undefined || fileVersions.has(pageKey)
    ? (eventVersion * 1000 > fileVersion ? eventVersion : fileVersion)
    : fresh.get(name) ?? fileVersion
  const pending = Object.keys(edits).length
  const bookBusy = job?.status === 'running' && job.book_id === book.id &&
    !(expiredSnapshot && matchesRetypeset(expiredSnapshot.ticket, job) && expiredSnapshot.version === job.version)
  // 받아 둔 대사는 지금 쪽의 것일 때만 쓴다 — 쪽을 넘긴 직후에는 앞 쪽의 대사가 남아 있다
  const pageLines = lines && lines.page === name ? lines : null
  // 고치기 단추와 칸은 새 쪽의 대사를 받는 동안에도 앞 쪽 것으로 짐작해 그대로 둔다 — 넘길 때마다 닫혔다 열리지 않게
  const canEdit = typeset && !!lines?.has_page && !bookBusy
  const view: Mode = typeset ? mode : 'original'
  useLayoutEffect(() => { latestJob.current = job }, [job])

  useLayoutEffect(() => {
    const entered = { key: pageKey }
    visit.current = entered
    return () => {
      if (visit.current === entered) {
        visit.current = null
        const previous = lineLoadAbort.current
        lineLoadAbort.current = null
        previous?.abort()
      }
      probe.current?.abort()
    }
  }, [pageKey])

  useLayoutEffect(() => () => {
    const active = request.current
    request.current = null
    if (active) {
      window.clearTimeout(active.timer)
      active.controller.abort()
    }
  }, [])

  // 쪽 틀의 가로세로 비 — 대사집의 그림 크기나 받은 그림에서. 거의 같으면 그대로 두어 틀이 떨리지 않게 한다
  const fitRatio = useCallback((width: number, height: number) => {
    if (width > 0 && height > 0) setRatio((current) => (Math.abs(current - width / height) < 0.005 ? current : width / height))
  }, [])

  const loadLines = useCallback(async () => {
    const entered = visit.current
    if (!name || entered?.key !== pageKey) return
    const sequence = ++loadSequence.current
    const controller = new AbortController()
    const previous = lineLoadAbort.current
    lineLoadAbort.current = controller
    previous?.abort()
    const current = () => visit.current === entered && loadSequence.current === sequence && !controller.signal.aborted
    try {
      const data = await api<PageLines>(`/api/books/${book.id}/lines/${encodeURIComponent(name)}`, { signal: controller.signal })
      if (!current() || data.page !== name) return
      setLines({ bookId: book.id, data })
      fitRatio(data.size[0], data.size[1])
    } catch (error) {
      if (current() && (error as Error | null)?.name !== 'AbortError') {
        setLines((before) => (before?.bookId === book.id && before.data.page === name ? before : null))
      }
    } finally {
      if (lineLoadAbort.current === controller) lineLoadAbort.current = null
    }
  }, [book.id, name, pageKey, fitRatio])

  useEffect(() => {
    setEdits({})
    setApplying({})
    setOpenId(null)
    loadLines()
  }, [loadLines])

  const markRenderNeeded = useCallback((key: string, needed: boolean) => {
    setRenderNeeded((before) => {
      if (before.has(key) === needed) return before
      const after = new Set(before)
      if (needed) after.add(key)
      else after.delete(key)
      return after
    })
  }, [])

  const endRequest = useCallback((target: ReaderRequest) => {
    if (request.current !== target) return false
    request.current = null
    window.clearTimeout(target.timer)
    setActivity(null)
    if (visit.current?.key === target.visit.key) setApplying({})
    return true
  }, [])

  const refreshUnconfirmed = useCallback(async (target: ReaderRequest) => {
    if (visit.current !== target.visit) return
    const controller = new AbortController()
    probe.current?.abort()
    probe.current = controller
    const timer = window.setTimeout(() => controller.abort(), REFRESH_TIMEOUT)
    try {
      const state = await api<Book>(`/api/books/${target.bookId}`, { signal: controller.signal, cache: 'no-store' })
      if (controller.signal.aborted || visit.current !== target.visit || state.id !== target.bookId) return
      const result = state.pages?.find((p) => p.name === target.name)
      if (result?.typeset && Number.isFinite(result.version) && result.version > target.fileVersion) {
        // 더 새 그림이면 보여 주되, 다른 작업이 쓴 것일 수 있어 다시 쓰기가 끝난 것으로 보지는 않는다
        setFileVersions((before) =>
          new Map(before).set(target.visit.key, Math.max(before.get(target.visit.key) ?? 0, result.version)))
      }
    } catch {
      // 대체 조회에 실패했다면 작업 완료로 보지 않고 화면을 그대로 둔다.
    } finally {
      window.clearTimeout(timer)
      if (probe.current === controller) probe.current = null
    }
  }, [])

  const settleRender = useCallback((target: ReaderRequest, outcome: RetypesetOutcome) => {
    if (!endRequest(target)) return
    const current = latestJob.current
    if (outcome.kind === 'unconfirmed' && target.ticket && matchesRetypeset(target.ticket, current) && current.status === 'running') {
      // 화면의 기다림만 끝낸다 — 서버 작업은 그대로이고, 새 진행이 오면 다시 보인다
      setExpiredSnapshot({ ticket: target.ticket, version: current.version })
    }
    if (outcome.kind === 'written') {
      markRenderNeeded(target.visit.key, false)
      setReceiptVersions((before) =>
        new Map(before).set(target.visit.key, Math.max(before.get(target.visit.key) ?? 0, outcome.at)))
    }
    if (visit.current?.key === target.visit.key) loadLines()
    if (visit.current !== target.visit) return
    if (outcome.kind === 'written') {
      toast(`${target.index + 1}쪽을 다시 썼습니다.`)
    } else if (outcome.kind === 'failed') {
      toast(outcome.message || `${target.index + 1}쪽을 다시 쓰지 못했습니다.`, 'error')
    } else {
      toast(`${target.index + 1}쪽의 새 그림이 저장됐는지 확인하지 못했습니다.`, 'error')
      void refreshUnconfirmed(target)
    }
  }, [endRequest, loadLines, markRenderNeeded, refreshUnconfirmed, toast])

  // 여러 쪽을 다시 쓰면 이 쪽 차례가 늦게 올 수 있다 — 진행이 오는 동안은 계속 기다리고, 소식이 끊긴 뒤부터 시간을 잰다
  const waitForRender = useCallback((target: ReaderRequest) => {
    window.clearTimeout(target.timer)
    target.timer = window.setTimeout(() => settleRender(target, { kind: 'unconfirmed' }), RENDER_TIMEOUT)
  }, [settleRender])

  useEffect(() => {
    const target = request.current
    if (target?.phase !== 'rendering' || !target.ticket) return
    const outcome = retypesetOutcome(target.ticket, job, target.name)
    if (outcome) settleRender(target, outcome)
    else if (matchesRetypeset(target.ticket, job)) waitForRender(target)
  }, [job, settleRender, waitForRender])

  // 이 책의 작업이 끝났거나 이 쪽이 막 쓰였으면 대사를 다시 받는다 — 번역하는 동안 연 쪽도 끝나면 고칠 수 있게.
  // 쪽을 넘겼을 때는 위에서 받고, 다시 쓰던 쪽은 끝났을 때 받는다
  const settled = useRef({ name, bookBusy, typeset })
  useEffect(() => {
    const before = settled.current
    settled.current = { name, bookBusy, typeset }
    if (before.name !== name || busy === 'rendering') return
    if ((before.bookBusy && !bookBusy) || (!before.typeset && typeset)) loadLines()
  }, [name, bookBusy, typeset]) // eslint-disable-line react-hooks/exhaustive-deps

  // 저장하지 않은 고침 전부 — 확인한 고침에, 열어 둔 대사에 적은 것을 얹는다. 적은 값이 올바르지 않으면 오류 글
  const openLine = pageLines?.lines.find((line) => line.id === openId) ?? null
  // 열어 둔 대사를 끌어 옮기는 중인가 — 쪽 위 미리 보기가 따라 움직인다
  const dragged = !!(openLine && draft && !sameOffset(draft.offset, openLine.offset))
  const all = ((): Record<string, LineEdit> | string => {
    if (!openLine || !draft || !pageLines) return edits
    const edit = editOf(openLine, draft, pageLines)
    if (typeof edit === 'string') return edit
    const next = { ...edits }
    if (Object.keys(edit).length) next[openLine.id] = edit
    else delete next[openLine.id]
    return next
  })()
  const unsaved = typeof all === 'string' ? Math.max(1, pending) : Object.keys(all).length
  const typing = typeof all === 'string' || JSON.stringify(all) !== JSON.stringify(edits) // 적고 있는 대사가 아직 확인 전
  const unsavedRef = useRef(0)
  unsavedRef.current = unsaved

  // 고치기 칸을 닫으면 초점을 목록의 그 대사 줄로 돌려준다
  const returnTo = useRef<string | null>(null)
  useEffect(() => {
    if (openId || !returnTo.current) return
    rootRef.current?.querySelector<HTMLButtonElement>(`.line-item[data-line="${returnTo.current}"]`)?.focus()
    returnTo.current = null
  }, [openId])

  // 쪽에서 고른 대사가 목록에서도 보이게
  useEffect(() => {
    if (openId) listRef.current?.querySelector(`[data-item="${openId}"]`)?.scrollIntoView({ block: 'nearest' })
  }, [openId])

  // 쪽 띠에서 지금 쪽이 가운데 오게
  useEffect(() => {
    stripRef.current?.querySelector('[aria-current="page"]')?.scrollIntoView({ block: 'nearest', inline: 'center' })
  }, [index, strip])

  // 쪽을 넘기거나 닫기 전에 — 저장하지 않은 고침이 있으면 먼저 묻고, 저장 요청이 오가는 잠깐은 넘기지 않는다
  const guard = useCallback((action: () => void) => {
    if (request.current?.phase === 'saving' && request.current.visit === visit.current) return
    if (unsavedRef.current) setLeave(() => action)
    else action()
  }, [])

  // 뒤로 가기처럼 이 화면 밖에서 주소가 바뀔 때도 똑같이 묻는다 — 버리기로 하면 가려던 주소로 간다
  useNavigationGuard(
    useCallback((target: string) => {
      if (request.current?.phase === 'saving' && request.current.visit === visit.current) return false
      if (!unsavedRef.current) return true
      setLeave(() => () => window.location.replace(target))
      return false
    }, []),
  )

  // 새로 고침·창 닫기에는 브라우저가 묻게 한다
  const dirty = unsaved > 0
  useEffect(() => {
    if (!dirty) return
    const warn = (e: BeforeUnloadEvent) => {
      e.preventDefault()
      e.returnValue = ''
    }
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [dirty])

  useEffect(() => {
    closeRef.current?.focus()
    document.body.style.overflow = 'hidden'
    return () => {
      document.body.style.overflow = ''
    }
  }, [])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || isComposing(e) || isTyping(e.target) || leave) return
      if (e.key === 'Escape') {
        if (openId) setOpenId(null)
        else if (panel) setPanel(false)
        else guard(onClose)
      } else if (!e.altKey && !e.ctrlKey && !e.metaKey && !e.shiftKey) {
        if (e.key === 'ArrowRight' && index < pages.length - 1) guard(() => onIndex(index + 1))
        else if (e.key === 'ArrowLeft' && index > 0) guard(() => onIndex(index - 1))
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [index, pages.length, onClose, onIndex, openId, panel, guard, leave])

  if (!page) return null
  const original = pageUrl(book.id, page.name, 'original', 1600)
  const translated = pageUrl(book.id, page.name, 'translated', 1600, version)
  const skipped = pageLines?.lines.filter((line) => line.status !== 'translated').length ?? 0

  const badgeOf = (line: Line) =>
    !(line.id in edits) ? null : edits[line.id].translation === '' && line.status === 'translated' ? '원문' : '수정'

  // 다른 대사로 옮겨 가면 적던 것은 확인한 것으로 올린다 — 적은 값이 올바르지 않으면 그 대사에 머문다
  const open = (line: Line) => {
    setPanel(true)
    if (line.id === openId) return
    let staged = edits
    if (openId) {
      if (typeof all === 'string') {
        setDraftError(all)
        return
      }
      staged = all
      setEdits(all)
    }
    setOpenId(line.id)
    setDraft(draftOf(line, staged[line.id]))
    setDraftError('')
  }

  const chooseMode = (next: Mode) => {
    setMode(next)
    remember(MODE_KEY, next)
  }

  const toggleStrip = () => {
    const next = !strip
    setStrip(next)
    remember(STRIP_KEY, next ? '1' : '0')
  }

  const close = () => {
    returnTo.current = openId
    setOpenId(null)
  }

  // 고치기 칸을 닫을 때도 적던 것은 확인한 것으로 올린다 (아래 저장 줄에 남는다)
  const closePanel = () => {
    if (typeof all === 'string') {
      setDraftError(all)
      return
    }
    setEdits(all)
    setOpenId(null)
    setPanel(false)
  }

  // 확인한 고침은 쪽 위에 먼저 미리 보여 주고, 아래 줄의 버튼으로 저장해 이 쪽을 다시 쓴다
  const commit = () => {
    if (!openLine) return
    if (typeof all === 'string') {
      setDraftError(all)
      return
    }
    setEdits(all)
    close()
  }

  // 원문으로 두기 — 번역을 비워 '번역 제외'로 저장한다. 다시 쓰면 그 자리는 지우지 않아 원문 그림이 그대로 남는다
  const deleteLine = () => {
    if (!openLine) return
    setEdits({ ...edits, [openLine.id]: { translation: '' } })
    close()
  }

  // 고친 내용 버리기 — 확인한 고침을 모두 버리고, 열어 둔 대사에 적던 것도 저장된 값으로 돌린다
  const revert = () => {
    setEdits({})
    if (openLine) setDraft(draftOf(openLine))
    setDraftError('')
  }

  const beginRequest = (): ReaderRequest | null => {
    const entered = visit.current
    if (entered?.key !== pageKey || request.current || bookBusy) return null
    probe.current?.abort()
    const target: ReaderRequest = {
      visit: entered, bookId: book.id, name, index, fileVersion, phase: 'saving', ticket: null,
      controller: new AbortController(), timer: 0,
    }
    request.current = target
    setActivity({ key: pageKey, phase: 'saving' })
    target.timer = window.setTimeout(() => {
      // 응답을 그만 기다려도 서버가 이미 저장한 것은 남는다
      target.controller.abort()
      if (!endRequest(target) || visit.current !== entered) return
      toast('요청을 확인하는 데 시간이 오래 걸립니다. 저장 상태를 확인한 뒤 다시 시도하세요.', 'error')
      loadLines()
    }, START_TIMEOUT)
    return target
  }

  const watchRender = (target: ReaderRequest, accepted: Job | null | undefined, ticket: RetypesetTicket | null) => {
    if (request.current !== target) return
    if (!ticket) {
      settleRender(target, { kind: 'unconfirmed' })
      return
    }
    window.clearTimeout(target.timer)
    target.ticket = ticket
    target.phase = 'rendering'
    setActivity({ key: target.visit.key, phase: 'rendering' })
    const initial = retypesetOutcome(ticket, accepted, target.name)
    const latest = retypesetOutcome(ticket, latestJob.current, target.name)
    const outcome = latest?.kind === 'written' ? latest : initial?.kind === 'written' ? initial : latest ?? initial
    if (outcome) {
      settleRender(target, outcome)
    } else {
      waitForRender(target)
    }
  }

  const send = <T,>(target: ReaderRequest, path: string, method: 'POST' | 'PUT', body: unknown = {}) =>
    api<T>(path, { method, body: JSON.stringify(body), signal: target.controller.signal })

  // 저장하고 이 쪽 다시 쓰기 — 열어 둔 대사에 적던 것도 함께 저장한다
  const saveLines = async (target: ReaderRequest, edits: Record<string, LineEdit>, version: string) => {
    const saved = await send<Pick<PageLines, 'version'> | null>(
      target, `/api/books/${target.bookId}/lines/${encodeURIComponent(target.name)}`,
      'PUT', { edits, version, compact: true })
    if (!saved?.version) throw new Error('저장됐는지 확인하지 못했습니다. 고친 내용은 그대로 있으니 다시 저장하세요.')
    if (request.current === target) {
      markRenderNeeded(target.visit.key, true)
      if (visit.current === target.visit) setEdits({})
    }
    return saved.version
  }

  const saveAndRender = async () => {
    if (!pageLines) return
    if (typeof all === 'string') {
      setDraftError(all)
      return
    }
    const target = beginRequest()
    if (!target) return
    setOpenId(null)
    setEdits(all)
    setApplying(all)
    try {
      if (Object.keys(all).length) await saveLines(target, all, pageLines.version)
      if (request.current !== target) return
      if (visit.current !== target.visit) {
        endRequest(target)
        return
      }
      const previous = latestJob.current
      const accepted = await send<Job | null>(target, `/api/books/${target.bookId}/retypeset/${encodeURIComponent(target.name)}`, 'POST')
      watchRender(target, accepted, retypesetTicket(accepted, target.bookId, target.name, previous, [target.name]))
    } catch (e) {
      if (!endRequest(target) || visit.current !== target.visit) return
      toast((e as Error).message, 'error')
      loadLines()
    }
  }

  // 사전에 넣기 — 이 쪽에서 고친 대사(열린 대사 포함)를 먼저 저장한 뒤 사전에 넣으며 이 책 대사의 옛 표기를 바꾼다.
  // 서버가 대사가 바뀐 쪽과 이 쪽(고친 대사를 저장했으면)을 다시 쓴다. 실패하면 까닭 글을 돌려준다
  const addTerm = async (entry: TermEntry): Promise<string | null> => {
    if (!pageLines || !openLine || !draft) return null
    if (typeof all === 'string') return all
    const target = beginRequest()
    if (!target) return '다른 작업이 끝난 뒤 다시 시도하세요.'
    const next = all
    const saving = Object.keys(next).length > 0
    setApplying(next)
    try {
      const current = saving ? await saveLines(target, next, pageLines.version) : pageLines.version
      if (request.current !== target) return '저장됐는지 확인하지 못했습니다. 다시 열어 확인하세요.'
      if (visit.current !== target.visit) {
        endRequest(target)
        return null
      }
      const extra = saving || needsRender ? [target.name] : []
      const previous = latestJob.current
      const result = await send<DictionaryAdd>(target, '/api/dictionary', 'POST', {
        ...entry, book_id: target.bookId, version: current, pages: extra,
      })
      if (request.current !== target) return '사전에 저장됐는지 확인하지 못했습니다. 다시 열어 확인하세요.'
      const expected = [...new Set([...result.pages, ...extra])]
      const here = visit.current === target.visit
      if (here) close()
      const head = `사전에 추가했습니다 (${result.source} → ${result.target}).`
      const changed = result.lines ? `이 책 대사 ${result.lines}곳을 바꿨습니다. ` : ''
      const affectsHere = expected.includes(target.name)
      const ticket = expected.length && !result.retypeset_error
        ? retypesetTicket(result.job, target.bookId, affectsHere ? target.name : expected[0], previous, expected)
        : null
      if (affectsHere) markRenderNeeded(target.visit.key, true)
      if (result.retypeset_error) {
        if (here) toast(`${head} ${changed}다른 작업이 끝난 뒤 책 화면의 ‘글자만 다시 쓰기’를 누르면 그림에도 반영됩니다.`)
      } else if (here) {
        if (ticket && result.job?.status === 'running') {
          toast(`${head} ${changed}${ticket.pages.length}쪽을 다시 쓰는 중입니다.`)
        } else {
          toast(expected.length ? `${head} ${changed}`.trim() : `${head} 다음 번역부터 적용됩니다.`)
        }
      }
      if (affectsHere && !result.retypeset_error) {
        watchRender(target, result.job, ticket)
      } else if (endRequest(target) && visit.current?.key === target.visit.key) {
        loadLines()
      }
      return null
    } catch (e) {
      if (!endRequest(target)) return '요청 결과를 확인하지 못했습니다. 다시 열어 확인하세요.'
      if (visit.current === target.visit) loadLines()
      return (e as Error).message
    }
  }

  const editBar = !busy && (unsaved > 0 || needsRender) && (
    <div className="editbar" role="status">
      <span className="num">
        {unsaved
          ? typing
            ? `고친 대사 ${unsaved}개(입력 중인 대사 포함)를 저장하면 이 쪽만 다시 씁니다. 보통 몇 초 걸립니다.`
            : `고친 대사 ${unsaved}개를 쪽 위에 미리 보여 주고 있습니다. 저장하면 이 쪽만 다시 씁니다. 보통 몇 초 걸립니다.`
          : '번역은 저장했습니다. 이 쪽을 다시 써야 그림에 반영됩니다.'}
      </span>
      <div className="editbar-actions">
        {unsaved > 0 && (
          <button className="btn small" onClick={revert}>
            고친 내용 버리기
          </button>
        )}
        <button className="btn small primary" onClick={saveAndRender} aria-disabled={bookBusy || activity !== null}>
          {unsaved ? '저장하고 이 쪽 다시 쓰기' : '이 쪽 다시 쓰기'}
        </button>
      </div>
    </div>
  )

  return (
    <div ref={rootRef} className="reader" role="dialog" aria-modal="true" aria-label={`${index + 1}쪽 읽기`}>
      <header className="reader-top">
        <button className="btn ghost back" ref={closeRef} onClick={() => guard(onClose)} aria-label={`책 화면으로 — ${book.title}`}>
          <ChevronLeft />
          <span className="label">{book.title}</span>
        </button>
        <span className="where num">
          {index + 1} / {pages.length}쪽
        </span>
        <span className="spacer" />
        {typeset ? (
          <div className="seg" role="radiogroup" aria-label="보기">
            {MODES.map((m) => (
              <button key={m.id} type="button" role="radio" aria-checked={mode === m.id} onClick={() => chooseMode(m.id)}>
                {m.label}
              </button>
            ))}
          </div>
        ) : (
          <span className="note">번역본이 아직 없어 원본만 보입니다</span>
        )}
        {canEdit && (
          <button className="btn" aria-pressed={panel} aria-label="고치기" onClick={() => (panel ? closePanel() : setPanel(true))}>
            <EditIcon />
            <span className="label">고치기</span>
          </button>
        )}
        <button className="btn icon" aria-pressed={strip} aria-label="쪽 목록" onClick={toggleStrip}>
          <FilmIcon />
        </button>
      </header>

      <div className="reader-body">
        <div className="reader-stage">
          <button className="turn prev" aria-label="이전 쪽" onClick={() => guard(() => onIndex(index - 1))} disabled={index === 0}>
            <ChevronLeft size={28} />
          </button>
          <div className="stage-view">
            <div className={`pages ${view}`} style={{ ['--ratio' as string]: String(ratio) }}>
              {view === 'both' && (
                <div className="frame">
                  <img src={original} alt={`${index + 1}쪽 원본`} draggable={false} />
                  <span className="tag" aria-hidden="true">
                    원본
                  </span>
                </div>
              )}
              <div className="frame">
                <img
                  src={original}
                  alt={view === 'translated' || view === 'both' ? '' : `${index + 1}쪽 원본`}
                  draggable={false}
                  onLoad={(e) => fitRatio(e.currentTarget.naturalWidth, e.currentTarget.naturalHeight)}
                />
                {view !== 'original' && <img src={translated} alt={`${index + 1}쪽 번역본`} draggable={false} />}
                {view !== 'original' && pageLines && (
                  <div className="previews" aria-hidden="true">
                    {pageLines.lines
                      .filter((line) => line.id in edits || line.id in applying || (line.id === openId && dragged))
                      .map((line) => (
                        <Preview
                          key={line.id}
                          line={line}
                          edit={
                            line.id === openId && draft && dragged
                              ? { ...edits[line.id], translation: draft.translation, offset: draft.offset }
                              : (edits[line.id] ?? applying[line.id])
                          }
                          size={pageLines.size}
                          original={original}
                        />
                      ))}
                  </div>
                )}
                {view === 'both' && (
                  <span className="tag" aria-hidden="true">
                    번역
                  </span>
                )}
                {canEdit && pageLines && (
                  <div className="spots">
                    {pageLines.lines.map((line, i) => (
                      <Spot
                        key={line.id}
                        line={line}
                        number={i + 1}
                        size={pageLines.size}
                        badge={badgeOf(line)}
                        shown={panel}
                        active={line.id === openId}
                        offset={
                          view === 'original'
                            ? null // 원본에서는 원문 글자가 있는 자리
                            : line.id === openId && draft
                              ? draft.offset
                              : edits[line.id] && 'offset' in edits[line.id]
                                ? (edits[line.id].offset ?? null)
                                : line.offset
                        }
                        onMove={
                          view !== 'original' && line.id === openId && draft && line.status === 'translated'
                            ? (offset) => {
                                setDraft((current) => (current ? { ...current, offset } : current))
                                setDraftError('')
                              }
                            : undefined
                        }
                        onOpen={() => open(line)}
                      />
                    ))}
                  </div>
                )}
                {(busy || (bookBusy && job?.mode === 'retypeset' && job.pages.includes(name))) && (
                  <div className="rendering" role="status">
                    {busy === 'saving' ? '저장하는 중…' : '이 쪽을 다시 쓰는 중…'}
                  </div>
                )}
              </div>
            </div>
          </div>
          <button
            className="turn next"
            aria-label="다음 쪽"
            onClick={() => guard(() => onIndex(index + 1))}
            disabled={index >= pages.length - 1}
          >
            <ChevronRight size={28} />
          </button>
          {!panel && editBar && <div className="stage-foot">{editBar}</div>}
          {bookBusy && typeset && !busy && (
            <p className="stage-foot note">이 책을 작업하는 동안에는 고칠 수 없습니다. 끝난 뒤에 고치세요.</p>
          )}
        </div>

        {panel && canEdit && (
          <aside className="reader-panel" aria-label="대사 고치기">
            <div className="panel-top">
              <div className="panel-title">
                <b className="num">{pageLines ? `대사 ${pageLines.lines.length}개` : '대사'}</b>
                {skipped > 0 && <span className="num">번역하지 않은 글자 {skipped}곳</span>}
              </div>
              <button className="btn ghost small icon" aria-label="고치기 닫기" onClick={closePanel}>
                <CloseIcon size={16} />
              </button>
            </div>
            {!pageLines ? (
              <div className="line-list" aria-busy="true" />
            ) : pageLines.lines.length ? (
              <ol className="line-list" ref={listRef}>
                {pageLines.lines.map((line, i) => (
                  <li key={line.id} data-item={line.id} className={line.id === openId ? 'open' : undefined}>
                    {line.id === openId && draft ? (
                      <LineEditor
                        bookId={book.id}
                        line={line}
                        number={i + 1}
                        page={pageLines}
                        draft={draft}
                        error={draftError}
                        movable={view !== 'original'}
                        otherEdits={Object.keys(edits).filter((id) => id !== line.id).length}
                        onDraft={(patch) => {
                          setDraft((current) => (current ? { ...current, ...patch } : current))
                          setDraftError('')
                        }}
                        onCancel={close}
                        onCommit={commit}
                        onDelete={deleteLine}
                        onAddTerm={addTerm}
                      />
                    ) : (
                      <LineItem
                        line={line}
                        number={i + 1}
                        edit={edits[line.id]}
                        badge={badgeOf(line)}
                        disabled={!!busy}
                        onOpen={() => open(line)}
                      />
                    )}
                  </li>
                ))}
              </ol>
            ) : (
              <p className="panel-empty">이 쪽에서 찾은 글자가 없습니다.</p>
            )}
            {editBar && <div className="panel-foot">{editBar}</div>}
          </aside>
        )}
      </div>

      {strip && (
        <nav className="filmstrip" aria-label="쪽" ref={stripRef}>
          {pages.map((p, i) => {
            const done = p.typeset || fresh.has(p.name)
            return (
              <button
                key={p.name}
                className={`film${done ? '' : ' pending'}`}
                aria-current={i === index ? 'page' : undefined}
                aria-label={`${i + 1}쪽${done ? '' : ' (번역본 없음)'}`}
                onClick={() => i !== index && guard(() => onIndex(i))}
              >
                <img
                  src={pageUrl(book.id, p.name, done ? 'translated' : 'original', 120, done ? fresh.get(p.name) ?? p.version : 0)}
                  alt=""
                  loading="lazy"
                  decoding="async"
                  draggable={false}
                />
                <span className="num">{i + 1}</span>
              </button>
            )
          })}
        </nav>
      )}

      {leave && (
        <ConfirmDialog
          title="고친 대사를 저장하지 않고 넘어갈까요?"
          body={`고친 대사 ${Math.max(1, unsaved)}개가 사라집니다. 남기려면 ‘저장하고 이 쪽 다시 쓰기’를 누르세요.`}
          confirmLabel="버리고 넘어가기"
          danger
          onCancel={() => setLeave(null)}
          onConfirm={() => {
            const action = leave
            setLeave(null)
            unsavedRef.current = 0 // 아래에서 주소를 바꾸는 순간에는 이미 버린 것으로 본다
            setEdits({})
            setOpenId(null)
            action()
          }}
        />
      )}
    </div>
  )
}

function boxStyle(box: Line['box'], size: [number, number]) {
  const [x1, y1, x2, y2] = box
  const [w, h] = size
  return { left: `${(x1 / w) * 100}%`, top: `${(y1 / h) * 100}%`, width: `${((x2 - x1) / w) * 100}%`, height: `${((y2 - y1) / h) * 100}%` }
}

/** 쪽 위 대사 자리 — 고치기 칸을 열면 번호와 점선이 드러난다. badge는 저장하지 않은 고침 ('수정' 또는 번역을 지운 '원문'). */
function Spot(props: {
  line: Line
  number: number
  size: [number, number]
  badge: string | null
  shown: boolean
  active: boolean
  offset: [number, number] | null
  onMove?: (offset: [number, number] | null) => void // 있으면 끌거나 화살표 키로 글 자리를 옮긴다
  onOpen: () => void
}) {
  const { line, number, size, badge, shown, active, offset, onMove, onOpen } = props
  const drag = useRef<{ x: number; y: number; from: [number, number]; moved: boolean } | null>(null)
  const [dx, dy] = offset ?? [0, 0]
  // 글 상자가 쪽 밖으로 나가지 않게 막고, 제자리면 null
  const within = (x: number, y: number): [number, number] | null => {
    const nx = Math.round(Math.min(Math.max(x, -line.box[0]), size[0] - line.box[2]))
    const ny = Math.round(Math.min(Math.max(y, -line.box[1]), size[1] - line.box[3]))
    return nx || ny ? [nx, ny] : null
  }
  const where = line.kind === 'bubble' ? '말풍선' : '말풍선 밖 글자'
  const label = line.status === 'translated' ? line.translation : `번역하지 않은 글자: ${line.original}`
  const classes = ['spot', line.status, badge && 'edited', active && 'active', shown && 'shown', onMove && 'movable']
    .filter(Boolean)
    .join(' ')
  return (
    <button
      className={classes}
      style={boxStyle(shifted(line.box, offset), size)}
      onClick={() => {
        const wasDrag = drag.current?.moved
        drag.current = null
        if (!wasDrag) onOpen()
      }}
      onPointerDown={(e) => {
        if (!onMove || e.button !== 0) return
        e.currentTarget.setPointerCapture(e.pointerId)
        drag.current = { x: e.clientX, y: e.clientY, from: [dx, dy], moved: false }
      }}
      onPointerMove={(e) => {
        const start = drag.current
        const frame = e.currentTarget.offsetParent
        if (!start || !onMove || !frame) return
        if (!(e.buttons & 1)) {
          drag.current = null
          return
        }
        if (!start.moved && Math.hypot(e.clientX - start.x, e.clientY - start.y) < 4) return
        start.moved = true
        const scale = size[0] / frame.getBoundingClientRect().width
        onMove(within(start.from[0] + (e.clientX - start.x) * scale, start.from[1] + (e.clientY - start.y) * scale))
      }}
      onKeyDown={(e) => {
        if (isComposing(e.nativeEvent) || e.altKey || e.ctrlKey || e.metaKey) return
        const step = e.shiftKey ? 10 : 1
        const by = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[e.key]
        if (!onMove || !by) return
        e.preventDefault()
        e.stopPropagation()
        e.nativeEvent.stopPropagation()
        onMove(within(dx + by[0], dy + by[1]))
      }}
      data-line={line.id}
      aria-label={
        onMove
          ? `${number}번 ${where} — 끌거나 화살표 키로 글 자리를 옮깁니다`
          : `${number}번 ${where} 고치기 — ${label}`
      }
    >
      {shown && (
        <span className="spot-no num" aria-hidden="true">
          {number}
        </span>
      )}
      {badge && <span className="badge">{badge}</span>}
    </button>
  )
}

/** 대사 목록의 한 줄 — 번호, 자리, 원문, 지금 번역(고친 것이 있으면 그 글). */
function LineItem(props: { line: Line; number: number; edit?: LineEdit; badge: string | null; disabled: boolean; onOpen: () => void }) {
  const { line, number, edit, badge, disabled, onOpen } = props
  const text = (edit?.translation ?? line.translation).trim()
  return (
    <button className="line-item" data-line={line.id} onClick={onOpen} disabled={disabled}>
      <span className="line-no num">{number}</span>
      <span className="line-body">
        <span className="line-meta">
          {line.kind === 'bubble' ? '말풍선' : '말풍선 밖'}
          {line.status !== 'translated' && <em className="line-state">{STATUS_TEXT[line.status] ?? ''}</em>}
          {badge && <em className="line-badge">{badge}</em>}
        </span>
        {line.original && (
          <span className="line-original" lang="ja">
            {line.original}
          </span>
        )}
        <span className={`line-text${text ? '' : ' empty'}`}>{text || '원문 그대로 둡니다'}</span>
      </span>
    </button>
  )
}

/** 저장하기 전 고침을 쪽 위에 대략 보여 준다 — 번역을 지우면 그 자리의 원본 그림, 고친 글은 흰 바탕 위 글.
 * 글꼴·줄바꿈은 실제 식자와 다를 수 있고, 글자 크기는 정한 크기(없으면 지난번 그린 크기)를 쪽 폭에 맞춰 줄인다. */
function Preview({ line, edit, size, original }: { line: Line; edit: LineEdit; size: [number, number]; original: string }) {
  const text = edit.translation ?? line.translation
  const [w, h] = size
  if (!text.trim()) {
    const [x1, y1, x2, y2] = line.box
    const clip = `inset(${(y1 / h) * 100}% ${100 - (x2 / w) * 100}% ${100 - (y2 / h) * 100}% ${(x1 / w) * 100}%)`
    return <img className="preview-original" src={original} alt="" style={{ clipPath: clip }} draggable={false} />
  }
  // 말풍선은 테두리가 보이게 상자 안쪽에만 깐다
  const [x1, y1, x2, y2] = shifted(line.box, 'offset' in edit ? (edit.offset ?? null) : line.offset)
  const inset = line.kind === 'bubble' ? 0.12 : 0
  const box: Line['box'] = [x1 + (x2 - x1) * inset, y1 + (y2 - y1) * inset, x2 - (x2 - x1) * inset, y2 - (y2 - y1) * inset]
  const chosen = edit.size !== undefined ? edit.size : line.size // null = 자동
  const px = chosen ?? line.size_drawn ?? line.size_source
  const slant = edit.slant !== undefined ? edit.slant : line.slant
  return (
    <div
      className="preview-text"
      style={{ ...boxStyle(box, size), fontSize: `${(px / w) * 100}cqw`, fontStyle: slant ? 'italic' : undefined }}
    >
      <span>{text}</span>
    </div>
  )
}

/** 목록 안에서 펼쳐 고치는 칸 — 원문(드래그해 사전에 넣기), 번역, 글자 모양. */
function LineEditor(props: {
  bookId: string
  line: Line
  number: number
  page: PageLines
  draft: Draft
  error: string
  movable: boolean // 쪽 위에서 글 자리를 옮길 수 있는 보기인가 (원본만 볼 때는 아니다)
  otherEdits: number // 이 쪽에서 이 대사 말고 고쳐 둔 대사 수
  onDraft: (patch: Partial<Draft>) => void
  onCancel: () => void
  onCommit: () => void
  onDelete: () => void
  onAddTerm: (entry: TermEntry) => Promise<string | null>
}) {
  const { bookId, line, number, page, draft, error, movable, otherEdits, onDraft, onCancel, onCommit, onDelete, onAddTerm } = props
  const textRef = useRef<HTMLTextAreaElement>(null)
  const originalRef = useRef<HTMLParagraphElement>(null)
  // 원문에서 드래그해 고른 글자, 사전에 넣는 칸을 연 원문 (null = 대사 고치기)
  const [picked, setPicked] = useState('')
  const [adding, setAdding] = useState<string | null>(null)

  // 다른 대사를 열 때마다, 사전 칸을 닫을 때 번역 칸으로
  useEffect(() => {
    if (adding === null) textRef.current?.focus()
  }, [line.id, adding])

  useEffect(() => {
    setPicked('')
    setAdding(null)
  }, [line.id])

  // 원문 안을 고를 때만 고른 글자를 바꾼다 — 사전에 넣기 단추를 누르느라 다른 곳으로 옮겨 가도 고른 글자는 남는다
  useEffect(() => {
    const onSelection = () => {
      const el = originalRef.current
      const selection = document.getSelection()
      if (!el || !selection || selection.rangeCount === 0) return
      if (!el.contains(selection.getRangeAt(0).commonAncestorContainer)) return
      const text = selection.toString().replace(/\s+/g, '')
      setPicked(text.length <= TERM_SOURCE_MAX ? text : '')
    }
    document.addEventListener('selectionchange', onSelection)
    return () => document.removeEventListener('selectionchange', onSelection)
  }, [])

  const excluded = line.status !== 'translated'
  const styleName = (id: string) => page.styles.find((s) => s.id === id)?.label ?? id
  const lookStyle = draft.style || line.style_auto
  const weightFixed = lookStyle === 'narration' // 해설 글씨는 굵기를 따로 고르지 않는다
  const weightAuto = page.weights.find((w) => lookStyle === 'standard' && w.id === line.weight_auto)?.label
  // 글꼴을 자동으로 두면 쓰는 글꼴 — 지금 고른 글씨체와 굵기를 따른다 (대사의 굵기를 모르면 이름을 적지 않는다)
  const autoFont = page.style_fonts[lookStyle === 'standard' ? draft.weight || line.weight_auto : lookStyle]
  const allAuto =
    !draft.font && !draft.size && !draft.style && !draft.weight && draft.slant === 'auto' && !draft.angle &&
    !draft.offset && line.translation_auto == null
  const resetToAuto = () =>
    onDraft({
      font: '',
      size: '',
      style: '',
      weight: '',
      slant: 'auto',
      angle: '',
      offset: null,
      ...(line.translation_auto != null ? { translation: line.translation_auto } : {}),
    })
  const keys = (e: ReactKeyboardEvent) => {
    if (isComposing(e.nativeEvent)) return
    if (e.key === 'Escape') {
      e.preventDefault()
      onCancel()
    } else if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
      e.preventDefault()
      onCommit()
    }
  }

  if (adding !== null) {
    const own = editOf(line, draft, page)
    const unsaved = otherEdits + (typeof own === 'string' || Object.keys(own).length ? 1 : 0)
    return (
      <div className="line-editor" role="group" aria-label="사전에 추가">
        <TermForm bookId={bookId} source={adding} unsaved={unsaved} onCancel={() => setAdding(null)} onAdd={onAddTerm} />
      </div>
    )
  }

  return (
    <div className="line-editor" role="group" aria-label={`${number}번 대사 고치기`} onKeyDown={keys}>
      <div className="le-head">
        <div className="le-title">
          <span className="line-no num">{number}</span>
          <b>{line.kind === 'bubble' ? '말풍선' : '말풍선 밖 글자'}</b>
          {line.score != null && <span className="le-score num">탐지 점수 {line.score.toFixed(2)}</span>}
        </div>
        {line.note && <span className="le-note">{line.note}</span>}
      </div>
      <div className="le-field">
        <div className="le-label-row">
          <span className="le-label" id="line-original-label">
            원문
          </span>
          {picked ? (
            <button
              type="button"
              className="btn small le-pick"
              onMouseDown={(e) => e.preventDefault()} // 누르는 사이 고른 글자가 풀리지 않게
              onClick={() => setAdding(picked)}
            >
              <span lang="ja">{picked}</span> 사전에 추가
            </button>
          ) : (
            line.original && <span className="le-hint">드래그해서 선택하면 사전에 추가할 수 있습니다</span>
          )}
        </div>
        <p ref={originalRef} className="le-original" lang="ja" aria-labelledby="line-original-label">
          {line.original || '(읽은 글자가 없습니다)'}
        </p>
      </div>
      <div className="le-field">
        <label className="le-label" htmlFor="line-text">
          번역
        </label>
        <textarea
          ref={textRef}
          id="line-text"
          name="line-text"
          rows={3}
          value={draft.translation}
          onChange={(e) => onDraft({ translation: e.target.value })}
          placeholder={excluded ? '번역을 입력하면 이 글자도 지우고 한국어로 씁니다…' : '비워 두면 원문을 그대로 둡니다…'}
          aria-describedby="line-text-hint"
        />
        <span className="le-hint" id="line-text-hint">
          Enter나 Shift+Enter로 줄을 나누면 나눈 그대로 씁니다. 나누지 않으면 자동으로 나눕니다.
        </span>
      </div>
      <section className="le-look" aria-labelledby="line-look-label">
        <span className="le-label" id="line-look-label">
          글자 모양
        </span>
        <div className="le-grid">
          <label>
            글씨체
            <select name="line-style" value={draft.style} onChange={(e) => onDraft({ style: e.target.value })}>
              <option value="">자동 ({styleName(line.style_auto)})</option>
              {page.styles.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.label}
                </option>
              ))}
            </select>
          </label>
          <label title={weightFixed ? '해설 글씨는 굵기를 따로 고르지 않습니다' : undefined}>
            굵기
            <select
              name="line-weight"
              value={weightFixed ? '' : draft.weight}
              disabled={weightFixed}
              onChange={(e) => onDraft({ weight: e.target.value })}
            >
              <option value="">{weightAuto ? `자동 (${weightAuto})` : '자동'}</option>
              {page.weights.map((w) => (
                <option key={w.id} value={w.id}>
                  {w.label}
                </option>
              ))}
            </select>
          </label>
          <label>
            글꼴
            <select name="line-font" value={draft.font} onChange={(e) => onDraft({ font: e.target.value })}>
              <option value="">{autoFont ? `자동 (${page.font_labels?.[autoFont] ?? autoFont})` : '자동'}</option>
              {page.fonts.map((f) => (
                <option key={f} value={f}>
                  {page.font_labels?.[f] ? `${page.font_labels[f]} (윈도우 글꼴)` : f}
                </option>
              ))}
            </select>
          </label>
          <label>
            크기 (px)
            <input
              name="line-size"
              inputMode="numeric"
              value={draft.size}
              onChange={(e) => onDraft({ size: e.target.value })}
              placeholder={`자동 ${line.size_drawn ?? line.size_source}`}
              autoComplete="off"
            />
          </label>
          <div className="le-slant">
            <span id="line-slant-label">기울여 쓰기</span>
            <div className="le-seg" role="radiogroup" aria-labelledby="line-slant-label">
              {(['auto', 'on', 'off'] as const).map((key) => (
                <button key={key} type="button" role="radio" aria-checked={draft.slant === key} onClick={() => onDraft({ slant: key })}>
                  {key === 'auto' ? '자동' : key === 'on' ? '켬' : '끔'}
                </button>
              ))}
            </div>
          </div>
          <label>
            회전 (°)
            <input
              name="line-angle"
              inputMode="decimal"
              value={draft.angle}
              onChange={(e) => onDraft({ angle: e.target.value })}
              placeholder={`자동 ${line.angle_auto}`}
              autoComplete="off"
            />
          </label>
        </div>
      </section>
      <p className="le-hint le-move">
        {draft.offset
          ? `글 자리를 옮겼습니다 (가로 ${draft.offset[0]}, 세로 ${draft.offset[1]}).`
          : excluded
            ? '번역을 넣어 저장하면 글 자리도 옮길 수 있습니다.'
            : movable
              ? '쪽 위의 파란 상자를 끌면 글 자리를 옮깁니다. 화살표 키로 조금씩 옮길 수도 있습니다.'
              : '글 자리는 ‘번역’이나 ‘나란히’ 보기에서 옮길 수 있습니다.'}
        {draft.offset && (
          <button type="button" className="le-link" onClick={() => onDraft({ offset: null })}>
            제자리로
          </button>
        )}
      </p>
      {error && (
        <p className="le-error" role="alert">
          {error}
        </p>
      )}
      <div className="le-foot">
        {!excluded && (
          <button className="btn small ghost le-delete" onClick={onDelete} title="번역을 지우고, 다시 쓸 때 이 자리를 원문 그림 그대로 둡니다">
            원문으로 두기
          </button>
        )}
        <button
          className="btn small ghost"
          onClick={resetToAuto}
          disabled={allAuto}
          title="글자 모양을 모두 자동으로 돌리고, 고친 번역문은 처음 번역으로 되돌립니다"
        >
          자동으로 되돌리기
        </button>
        <span className="grow" />
        <button className="btn small ghost" onClick={onCancel}>
          취소
        </button>
        <button className="btn small primary" onClick={onCommit} title="쪽 위에 먼저 미리 보여 줍니다 (Ctrl+Enter)">
          확인
        </button>
      </div>
    </div>
  )
}

/** 사전에 넣는 칸 — 고른 원문과 새 표기, 이 책에서 그 원문을 옮긴 표기(서버가 짐작해 채우고, 고칠 수 있다)를 받는다.
 *  unsaved는 함께 저장할 이 쪽의 고친 대사 수. */
function TermForm(props: {
  bookId: string
  source: string
  unsaved: number
  onCancel: () => void
  onAdd: (entry: TermEntry) => Promise<string | null>
}) {
  const { bookId, unsaved, onCancel, onAdd } = props
  const [source, setSource] = useState(props.source)
  const [target, setTarget] = useState('')
  const [old, setOld] = useState('')
  const [guess, setGuess] = useState<DictionaryGuess | null>(null)
  const [error, setError] = useState('')
  const [saving, setSaving] = useState(false)
  const typed = useRef({ target: false, old: false }) // 적어 넣은 칸은 짐작으로 덮어쓰지 않는다
  const targetRef = useRef<HTMLInputElement>(null)
  const key = source.replace(/\s+/g, '')
  const word = target.trim()
  const before = old.trim()

  useEffect(() => {
    targetRef.current?.focus()
  }, [])

  // 원문·표기가 바뀌면 이 책이 그 원문을 어떻게 옮겼는지 다시 짐작한다 (사전에 이미 있으면 그 표기를 표기 칸에)
  useEffect(() => {
    if (!key) {
      setGuess(null)
      return
    }
    let alive = true
    const timer = window.setTimeout(async () => {
      try {
        const found = await post<DictionaryGuess>(`/api/books/${bookId}/dictionary/guess`, { source: key, target: word })
        if (!alive) return
        setGuess(found)
        if (!typed.current.old) setOld(found.old)
        if (!typed.current.target && found.current) setTarget(found.current)
      } catch {
        if (alive) setGuess(null)
      }
    }, 250)
    return () => {
      alive = false
      window.clearTimeout(timer)
    }
  }, [bookId, key, word])

  const submit = async () => {
    if (!key || !word || saving) return
    setSaving(true)
    setError('')
    const failed = await onAdd({ source: key, target: word, old: before === word ? '' : before })
    if (failed) {
      setError(failed)
      setSaving(false)
    }
  }

  // Esc는 대사 고치기로 돌아가고, Ctrl+Enter는 넣는다 — 대사 고치기 칸의 같은 키로 넘어가지 않게 여기서 멈춘다
  const keys = (e: ReactKeyboardEvent) => {
    if (isComposing(e.nativeEvent)) return
    if (e.key === 'Escape') {
      e.preventDefault()
      e.stopPropagation()
      onCancel()
    } else if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
      e.preventDefault()
      e.stopPropagation()
      submit()
    }
  }

  let status = ''
  if (guess && key) {
    if (guess.lines === 0) status = '이 책의 번역된 대사에는 이 원문이 단독으로 나오지 않습니다. 더 긴 단어의 일부라면 단어 전체를 선택하세요.'
    else if (before && !word) status = `이 원문이 나오는 대사 ${guess.lines}곳 — 표기를 입력하면 이 책의 ‘${before}’도 그 표기로 바꿉니다.`
    else if (before && before !== word) status = `바꿀 표기: ${before} → ${word} (이 원문이 나오는 대사 ${guess.lines}곳)`
    else if (before) status = `이 책은 이미 이 표기로 번역했습니다 (대사 ${guess.lines}곳).`
    else status = `이 원문이 나오는 대사 ${guess.lines}곳 — 이 책에서 쓴 표기를 입력하면 함께 바꿉니다.`
  }

  return (
    <form
      className="le-term"
      onSubmit={(e) => {
        e.preventDefault()
        submit()
      }}
      onKeyDown={keys}
    >
      <div className="le-head">
        <div className="le-title">
          <b>사전에 추가</b>
        </div>
      </div>
      <p className="le-hint">앞으로는 모든 책에서 이 원문을 이 표기로 번역합니다.</p>
      <label className="le-field">
        <span className="le-label">원문</span>
        <input name="term-source" lang="ja" value={source} maxLength={TERM_SOURCE_MAX} autoComplete="off" onChange={(e) => setSource(e.target.value)} />
      </label>
      <label className="le-field">
        <span className="le-label">표기</span>
        <input
          ref={targetRef}
          name="term-target"
          value={target}
          maxLength={TERM_TARGET_MAX}
          placeholder="예: 본도"
          autoComplete="off"
          onChange={(e) => {
            typed.current.target = true
            setTarget(e.target.value)
          }}
        />
      </label>
      <label className="le-field">
        <span className="le-label">이 책에서 쓴 표기</span>
        <input
          name="term-old"
          value={old}
          maxLength={TERM_TARGET_MAX}
          placeholder={guess ? '찾지 못했습니다 — 입력하면 함께 바꿉니다' : ''}
          autoComplete="off"
          aria-describedby="term-status"
          onChange={(e) => {
            typed.current.old = true
            setOld(e.target.value)
          }}
        />
      </label>
      <p className="le-hint le-status" id="term-status" aria-live="polite">
        {status}
        {guess?.current && guess.current !== word && ` 사전의 현재 표기: ${guess.current} — 추가하면 새 표기로 바뀝니다.`}
      </p>
      {error && (
        <p className="le-error" role="alert">
          {error}
        </p>
      )}
      <div className="le-foot">
        <span className="le-hint">{unsaved ? `이 쪽에서 고친 대사 ${unsaved}개도 함께 저장합니다` : 'Ctrl+Enter로도 추가할 수 있습니다'}</span>
        <span className="grow" />
        <button type="button" className="btn small ghost" onClick={onCancel}>
          취소
        </button>
        <button type="submit" className="btn small primary" disabled={!key || !word || saving}>
          {saving ? '추가하는 중…' : '사전에 추가'}
        </button>
      </div>
    </form>
  )
}
