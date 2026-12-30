import { useCallback, useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent as ReactKeyboardEvent, type PointerEvent as ReactPointerEvent } from 'react'
import {
  api,
  isPageMode,
  isWholeBook,
  pageUrl,
  post,
  type Book,
  type Direction,
  type DictionaryAdd,
  type DictionaryGuess,
  type Line,
  type LineEdit,
  type PageInfo,
  type PageLines,
  type PageMode,
} from '../api'
import { useApp } from '../App'
import { awaitsRedraw, filterLabel, PageFilters, unfinishedReason, type filterPages, type PageFilter } from '../bookStatus'
import { ConfirmDialog, Modal } from '../ConfirmDialog'
import { onRadioKey, useDocumentTitle, useFocusTrap, useNavigationGuard } from '../hooks'
import { CheckIcon, ChevronDown, ChevronLeft, ChevronRight, CloseIcon, EditIcon, FilmIcon, MinusIcon, PlusIcon } from '../icons'
import { MoreMenu } from '../MoreMenu'
import { Prose } from '../Prose'
import { useZoom, type Zoom } from '../zoom'

type Props = {
  book: Book
  index: number
  fresh: Map<string, number>
  only: PageFilter // 골라 보는 쪽 — 쪽 띠와 앞뒤 넘기기가 그 쪽들만 오간다
  found: ReturnType<typeof filterPages>
  onOnly: (only: PageFilter) => void
  next: { title: string; readable: boolean; open: () => void } | null // 같은 폴더의 다음 권 — readable은 완성한 쪽이 있는지
  onIndex: (index: number) => void
  onRefresh: () => Promise<void> // 책 상태를 다시 받는다
  onClose: () => void
}

/** 쪽을 보는 방식 — 번역본, 원본, 둘을 나란히. */
type Mode = 'translated' | 'original' | 'both'
const MODES: { id: Mode; label: string }[] = [
  { id: 'translated', label: '번역' },
  { id: 'original', label: '원본' },
  { id: 'both', label: '나란히' },
]
/** 쪽 크기 — 0 키는 쪽 전체 보기. */
const FITS: { id: Zoom; label: string; short: string }[] = [
  { id: 'page', label: '쪽 전체 보기', short: '전체' },
  { id: 'width', label: '폭에 맞춤', short: '폭' },
  { id: 'height', label: '높이에 맞춤', short: '높이' },
  { id: 1, label: '원래 크기 (100%)', short: '100%' },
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

/** 고치기 칸에 적는 값 — 크기·각도·폭은 적은 글 그대로(빈 값 = 자동), 기울여 쓰기는 자동·켬·끔. */
type Draft = {
  translation: string
  erase: boolean
  font: string
  size: string
  style: string
  weight: string
  slant: 'auto' | 'on' | 'off'
  angle: string
  offset: [number, number] | null
  direction: Direction
  width: string
  color: string
  rim: string
}

/** 사전에 넣을 항목 — old는 이 책에서 그 원문을 옮긴 표기(빈 값이면 책 대사는 그대로 둔다). */
type TermEntry = { source: string; target: string; old: string }

const TERM_SOURCE_MAX = 40 // 서버 사전 원문 길이 상한과 같다
const TERM_TARGET_MAX = 30

const STATUS_TEXT: Record<string, string> = { excluded: '번역 안 함', failed: '번역 못 함', pending: '번역 전' }
const UNANSWERED = ['failed', 'pending'] // 원문으로 두기로 정한 것이 아니라 아직 번역이 없는 대사

/** 고침까지 얹었을 때 이 자리에 할 일 — 번역을 쓴다, 글자만 지운다, 원문 그대로 둔다(직접 넣은 글은 뺀다), 아직 번역이 없다. */
function outcome(line: Line, edit: LineEdit = {}): 'write' | 'erase' | 'keep' | 'unanswered' {
  if (edit.erase ?? (line.erase && !edit.translation)) return 'erase'
  if ((edit.translation ?? line.translation).trim()) return 'write'
  return UNANSWERED.includes(line.status) && edit.translation === undefined ? 'unanswered' : 'keep'
}

/** 번역을 비워 원문으로 두는 고침 — 직접 넣은 글은 저장하면 빠진다. */
const keepEdit = (line: Line): LineEdit => (line.erase ? { translation: '', erase: false } : { translation: '' })

const slantKey = (value: boolean | null | undefined): Draft['slant'] => (value == null ? 'auto' : value ? 'on' : 'off')
const slantValue = (key: Draft['slant']) => (key === 'auto' ? null : key === 'on')

const sameOffset = (a: [number, number] | null, b: [number, number] | null) =>
  (a?.[0] ?? 0) === (b?.[0] ?? 0) && (a?.[1] ?? 0) === (b?.[1] ?? 0)

/** 글 상자를 옮긴 만큼 민 상자. */
const shifted = (box: Line['box'], offset: [number, number] | null): Line['box'] =>
  offset ? [box[0] + offset[0], box[1] + offset[1], box[2] + offset[0], box[3] + offset[1]] : box

/** 이 고침대로 쓰면 세로인가 — 자동이면 지난번에 자동으로 쓴 방향으로 본다. */
const isColumn = (line: Line, direction: Direction) =>
  (direction || (line.direction ? '' : line.direction_drawn)) === 'vertical'

/** 가로로 글을 쓸 상자 — 폭을 정했으면 지난번에 가로로 그린 자리(없으면 원문 자리)의 가운데에서 그 폭만큼. */
function textBox(line: Line, offset: [number, number] | null, width: number | null): Line['box'] {
  const drawn = line.direction_drawn === 'vertical' ? null : line.drawn_box
  const [x1, y1, x2, y2] = drawn
    ? shifted(drawn, [(offset?.[0] ?? 0) - (line.offset?.[0] ?? 0), (offset?.[1] ?? 0) - (line.offset?.[1] ?? 0)]) // 그린 자리에는 저장된 옮김이 들어 있다
    : shifted(line.box, offset)
  const half = (width ?? x2 - x1) / 2
  const middle = (x1 + x2) / 2
  return [middle - half, y1, middle + half, y2]
}

const SMALLEST = 16 // 자동으로 줄일 때 가장 작은 글자 크기 (px)

/** 색이 밝은가 — 그 색 글자 밑에 깔 바탕을 고른다. */
const isLight = (color: string) => {
  const [r, g, b] = [1, 3, 5].map((at) => parseInt(color.slice(at, at + 2), 16))
  return 0.299 * r + 0.587 * g + 0.114 * b > 150
}

/** 아직 저장하지 않은 새 대사인가 — 저장하면 서버가 다른 대사처럼 번호를 붙인다. */
const isNew = (id: string) => id.startsWith('+')

/** 쪽에 그린 자리에 새로 넣는 대사. */
const newLine = (id: string, box: Line['box']): Line => ({
  id, box, kind: 'freeform', original: '', translation: '', status: 'translated', note: null,
  font: '', size: null, size_drawn: null, size_source: 0, style: '', style_auto: 'standard', weight: '', weight_auto: '',
  translation_auto: null, slant: null, angle: null, angle_auto: 0, offset: null, direction: '', width: null, color: '', rim: '',
  drawn_box: null, direction_drawn: '', color_drawn: '', rim_drawn: '', score: null, added: true, erase: false, erased: '',
})

/** 대사의 저장된 값에 아직 저장하지 않은 고침을 얹은 칸 값. */
function draftOf(line: Line, edit: LineEdit = {}): Draft {
  const size = 'size' in edit ? edit.size : line.size
  const angle = 'angle' in edit ? edit.angle : line.angle
  const width = 'width' in edit ? edit.width : line.width
  return {
    translation: edit.translation ?? line.translation,
    erase: outcome(line, edit) === 'erase',
    font: edit.font ?? line.font,
    size: size == null ? '' : String(size),
    style: edit.style ?? line.style,
    weight: edit.weight ?? line.weight,
    slant: slantKey('slant' in edit ? edit.slant : line.slant),
    angle: angle == null ? '' : String(angle),
    offset: 'offset' in edit ? (edit.offset ?? null) : line.offset,
    direction: edit.direction ?? line.direction,
    width: width == null ? '' : String(width),
    color: edit.color ?? line.color,
    rim: edit.rim ?? line.rim,
  }
}

/** 빈 칸은 null(자동), 숫자가 아니거나 범위 밖이면 오류 글 — what은 조사까지 붙인 칸 이름. */
function readNumber(text: string, [low, high]: [number, number], what: string, unit: string): number | null | string {
  if (!text.trim()) return null
  const value = Number(text)
  if (!Number.isFinite(value)) return `${what} 숫자로 입력하세요.`
  if (value < low || value > high) return `${what} ${low}~${high}${unit} 사이로 입력하세요.`
  return value
}

/** 칸 값에서 저장된 값과 다른 칸만 고침으로 — 크기·각도·폭이 올바르지 않으면 오류 글. */
function editOf(line: Line, draft: Draft, page: PageLines): LineEdit | string {
  if (draft.erase) return line.erase ? {} : { erase: true } // 글자만 지우는 자리에는 번역도 글자 모양도 없다
  const edit: LineEdit = line.erase ? { erase: false } : {}
  const text = draft.translation.trim()
  if (text !== line.translation.trim()) edit.translation = text
  if (draft.font !== line.font) edit.font = draft.font
  if (draft.style !== line.style) edit.style = draft.style
  if (draft.weight !== line.weight) edit.weight = draft.weight
  const slant = slantValue(draft.slant)
  if (slant !== line.slant) edit.slant = slant
  const size = readNumber(draft.size, page.size_range, '글자 크기는', 'px')
  if (typeof size === 'string') return size
  if (size !== line.size) edit.size = size === null ? null : Math.round(size)
  const angle = readNumber(draft.angle, page.angle_range, '회전 각도는', '°')
  if (typeof angle === 'string') return angle
  if (angle !== line.angle) edit.angle = angle
  if (!sameOffset(draft.offset, line.offset)) edit.offset = draft.offset
  if (draft.direction !== line.direction) edit.direction = draft.direction
  const width = readNumber(draft.width, page.width_range, '글 상자 폭은', 'px')
  if (typeof width === 'string') {
    if (!isColumn(line, draft.direction)) return width // 세로로 쓰면 폭을 쓰지 않는다
  } else if (width !== line.width) edit.width = width === null ? null : Math.round(width)
  if (draft.color !== line.color) edit.color = draft.color
  if (draft.rim !== line.rim) edit.rim = draft.rim
  return edit
}

/** 저장 요청 하나 — 응답이 올 때까지 다른 쪽으로 넘기거나 또 저장하지 않는다. */
type SaveRequest = { name: string; index: number; controller: AbortController; timer: number }

/** 버린 고침 — 알림의 '되돌리기'로 다시 얹는다. after는 버린 뒤에 남은 고침. */
type Dropped = { name: string; edits: Record<string, LineEdit>; after: Record<string, LineEdit>; added: Line[]; openId: string | null; draft: Draft | null }

/** ‘이 쪽 다시 번역’에서 고르는 두 길. */
const PAGE_MODES: { id: PageMode; label: string; note: string }[] = [
  { id: 'retranslate', label: '번역만 다시 받기', note: '찾은 글과 읽은 원문은 그대로 두고 번역만 새로 받습니다. 번역을 직접 고친 대사는 그대로 둡니다.' },
  { id: 'reread', label: '글 찾기부터 다시 하기', note: '말풍선을 놓쳤거나 글자를 잘못 읽었을 때 고르세요. 이 쪽에서 직접 고친 내용도 새 번역으로 바뀝니다.' },
]

const LOCKED = '이 책을 번역하는 중에는 저장할 수 없습니다. 번역이 끝나거나 멈춘 뒤에 저장하세요.'
const TOO_LATE = '그사이 쪽을 넘겼거나 다른 대사를 고쳐서 되돌리지 못했습니다.'
const SAVE_TIMEOUT = 30_000
const NO_PAGES: PageInfo[] = []

/** 읽기 — 어두운 바탕에 쪽(또는 원본과 나란히), 아래 쪽 띠, 오른쪽 대사 목록에서 번역을 고친다. */
export function Reader({ book, index, fresh, only, found, onOnly, next, onIndex, onRefresh, onClose }: Props) {
  const { work, job, catchUp, toast, closeToast, fail } = useApp()
  const saveError = useRef(0) // 저장하지 못했다는 알림 — 다시 저장하면 거둔다
  const undoOffer = useRef(0) // 버린 고침을 되돌리는 알림 — 저장하거나 이 쪽을 떠나면 거둔다
  const pages = book.pages ?? NO_PAGES
  const page = pages[index]
  const [mode, setMode] = useState<Mode>(loadMode)
  const [strip, setStrip] = useState(loadStrip)
  // 번역하지 못한 대사가 남은 쪽을 골라 열었으면 바로 채울 수 있게 고치기 칸을 펴 둔다
  const [panel, setPanel] = useState(() => !!pages[index]?.failed_lines && !pages[index].typeset)
  const [ratio, setRatio] = useState(0.707)
  const [natural, setNatural] = useState(0) // 쪽 그림의 원래 폭 (px, 아직 모르면 0)
  const [lineState, setLines] = useState<{ bookId: string; data: PageLines } | null>(null)
  const lines = lineState?.bookId === book.id ? lineState.data : null
  const known = useRef<{ bookId: string; data: PageLines } | null>(null) // 마지막으로 받은 대사 — 번역하는 동안 잠시 비어도 남겨 둔다
  const [edits, setEdits] = useState<Record<string, LineEdit>>({})
  // 저장했지만 아직 그림에 들어가지 않은 고침 {쪽: 고침} — 새 그림이 올 때까지 쪽 위에 미리 보인다
  const [saved, setSaved] = useState<Record<string, Record<string, LineEdit>>>({})
  const [openId, setOpenId] = useState<string | null>(null)
  const [draft, setDraft] = useState<Draft | null>(null)
  const [draftError, setDraftError] = useState('')
  const [added, setAdded] = useState<Line[]>([]) // 새로 넣었지만 아직 저장하지 않은 대사
  const [drawing, setDrawing] = useState<string | null>(null) // 쪽 위에 자리를 그리는 중인 새 대사의 번호
  const [chosen, setChosen] = useState<Set<string> | null>(null) // 한꺼번에 바꾸려고 고른 대사들 (고르는 중이 아니면 null)
  const returnTo = useRef<string | null>(null) // 고치기 칸을 닫은 뒤 초점을 돌려줄 대사
  const chooseRef = useRef(false) // 여러 대사 고르기를 막 끝냈는가 — 초점을 그 단추로 돌려준다
  const restore = useRef((_: Dropped) => {})
  const request = useRef<SaveRequest | null>(null)
  const [saving, setSaving] = useState(false)
  // 다시 쓰기를 기다리는 쪽 — 이 화면에서 저장한 것만. 새 그림이 오거나 실패하면 알리고 뺀다
  const [awaited, setAwaited] = useState<Map<string, number>>(() => new Map())
  // 다시 번역하기를 기다리는 쪽 — 이 화면에서 시킨 것만. 끝나면 어떻게 됐는지 알리고 뺀다. revision은 시킨 때의 작업 상태 번호
  const [asked, setAsked] = useState<Map<string, { index: number; revision: number }>>(() => new Map())
  const [sending, setSending] = useState<string | null>(null) // 다시 번역해 달라는 요청이 오가는 중인 쪽
  const offers = useRef(new Map<string, number>()) // 쪽마다 다시 번역했다는 알림 — 되돌리거나 또 시키면 거둔다
  const [askingAgain, setAskingAgain] = useState(false) // 어떻게 다시 번역할지 묻는 창을 열었는지
  const visit = useRef<object | null>(null)
  const loadSequence = useRef(0)
  const lineLoadAbort = useRef<AbortController | null>(null)
  const [leave, setLeave] = useState<null | { run: () => void; stays: boolean }>(null) // stays: 이 쪽에 머물며 하려던 일
  const [endedAt, setEndedAt] = useState<string | null>(null) // 마지막 쪽에서 더 넘기려 해 다음 권을 안내하는 중 (그 쪽 이름)
  const stageRef = useRef<HTMLDivElement>(null)
  const rootRef = useRef<HTMLDivElement>(null)
  const stripRef = useRef<HTMLElement>(null)
  const listRef = useRef<HTMLOListElement>(null)
  useFocusTrap(rootRef, !leave && !askingAgain) // 확인 창이 떠 있는 동안은 그 창이 초점을 맡는다
  useDocumentTitle(page ? `${index + 1}쪽 — ${book.title}` : book.title)
  const name = page?.name ?? ''
  const zoom = useZoom(stageRef, name, natural, ratio)
  const typeset = !!page && (page.typeset || fresh.has(name))
  const noSource = book.status === 'missing' // 원고를 찾지 못해 번역본만 있다 — 다시 쓸 수 없으므로 고치지도 않는다
  const version = fresh.get(name) ?? page?.version ?? 0
  const pending = Object.keys(edits).length
  const mine = job?.book_id === book.id ? job : null
  const running = mine?.status === 'running'
  // 번역하는 동안에는 번역이 새로 쓰이므로 고칠 수 없다. 글자만 다시 쓰는 동안에는 번역이 그대로라 고칠 수 있다
  const locked = running && mine.mode !== 'retypeset'
  const waiting = work.queue.some((item) => item.book_id === book.id && (item.mode === 'edited' || (isWholeBook(item.mode) && !work.paused)))
  const queued = job?.status === 'running' && waiting // 지금 작업이 끝나면 고친 쪽을 다시 쓴다
  const edited = !!page && awaitsRedraw(page, mine)
  const redrawing = running && mine.pages.includes(name) && !fresh.has(name)
  // 다시 번역하려고 차례를 기다리거나 지금 다시 번역하는 중인 쪽인가
  const retranslating = (key: string) =>
    (running && isPageMode(mine.mode) && mine.pages.includes(key)) || work.queue.some((item) => item.book_id === book.id && item.pages.includes(key))
  const translatingAgain = running && isPageMode(mine.mode) && mine.pages.includes(name) && !fresh.has(name)
  const inQueue = work.queue.find((item) => item.book_id === book.id && item.pages.includes(name))
  const askedHere = translatingAgain || (!!inQueue && !inQueue.held) || sending === name || (asked.get(name)?.revision ?? 0) > work.revision
  // 받아 둔 대사는 지금 쪽의 것일 때만 쓴다 — 쪽을 넘긴 직후에는 앞 쪽의 대사가 남아 있다
  const pageLines = lines && lines.page === name ? lines : null
  if (pageLines?.has_page) known.current = lineState
  const shownLines = pageLines ? [...pageLines.lines, ...added] : []
  // 고치기 단추와 칸은 새 쪽의 대사를 받는 동안에도 앞 쪽 것으로 짐작해 그대로 둔다 — 넘길 때마다 닫혔다 열리지 않게
  // 번역하지 못한 대사가 남아 번역본이 아직 없는 쪽도 직접 채워 완성할 수 있다
  const fillable = !typeset && !!page && (page.failed_lines > 0 || page.translated)
  // 다시 번역하려는 쪽은 대사가 통째로 바뀌므로 끝날 때까지 고칠 수 없다
  const canEdit = (typeset || fillable) && !!lines?.has_page && !locked && !askedHere && !noSource
  const view: Mode = noSource ? 'translated' : typeset ? mode : 'original'

  useLayoutEffect(() => {
    const entered = {}
    visit.current = entered
    return () => {
      if (visit.current === entered) visit.current = null
      lineLoadAbort.current?.abort()
      lineLoadAbort.current = null
    }
  }, [book.id, name])

  useLayoutEffect(() => () => {
    restore.current = () => toast(TOO_LATE, 'error') // 읽기를 닫은 뒤에 누른 '되돌리기'
    const active = request.current
    request.current = null
    if (active) {
      window.clearTimeout(active.timer)
      active.controller.abort()
    }
  }, [toast])

  // 쪽 틀의 가로세로 비 — 서버가 준 그림 크기나 받은 그림에서. 거의 같으면 그대로 두어 틀이 떨리지 않게 한다
  const fitRatio = useCallback((width: number, height: number) => {
    if (width > 0 && height > 0) setRatio((current) => (Math.abs(current - width / height) < 0.005 ? current : width / height))
  }, [])

  const rebase = useRef((_: PageLines) => {}) // 같은 쪽의 대사를 다시 받으면 저장하지 않은 고침을 새 대사에 맞춘다
  const loadLines = useCallback(async () => {
    const entered = visit.current
    if (!name || !entered || noSource) return
    const sequence = ++loadSequence.current
    const controller = new AbortController()
    const previous = lineLoadAbort.current
    lineLoadAbort.current = controller
    previous?.abort()
    const current = () => visit.current === entered && loadSequence.current === sequence && !controller.signal.aborted
    try {
      const data = await api<PageLines>(`/api/books/${book.id}/lines/${encodeURIComponent(name)}`, { signal: controller.signal })
      if (!current() || data.page !== name) return
      rebase.current(data)
      setLines({ bookId: book.id, data })
      fitRatio(data.size[0], data.size[1])
      setNatural(data.size[0])
    } catch (error) {
      if (current() && (error as Error | null)?.name !== 'AbortError') {
        setLines((before) => (before?.bookId === book.id && before.data.page === name ? before : null))
      }
    } finally {
      if (lineLoadAbort.current === controller) lineLoadAbort.current = null
    }
  }, [book.id, name, noSource, fitRatio])

  useEffect(() => {
    setEdits({})
    setAdded([])
    setDrawing(null)
    setChosen(null)
    setOpenId(null)
    returnTo.current = null
    setEndedAt(null)
    return () => closeToast(undoOffer.current)
  }, [book.id, name, closeToast])

  // 원본을 잠시 찾지 못했다가 다시 찾았을 때도 새로 받는다 — 그때 고치던 것은 그대로 둔다
  useEffect(() => {
    loadLines()
  }, [loadLines])

  const endRequest = useCallback((target: SaveRequest) => {
    if (request.current !== target) return false
    request.current = null
    window.clearTimeout(target.timer)
    setSaving(false)
    return true
  }, [])

  // 다시 쓰기를 기다리던 쪽이 새로 그려졌는지, 쓰지 못하고 끝났는지 — 다른 쪽을 보고 있어도 알린다
  useEffect(() => {
    const settled: string[] = []
    for (const [key, at] of awaited) {
      const target = pages.find((p) => p.name === key)
      if (!target || !awaitsRedraw(target, mine)) {
        settled.push(key)
        if (target) toast(`${at + 1}쪽을 다시 썼습니다.`)
      } else if (mine && !running && !waiting && mine.pages.includes(key)) {
        settled.push(key)
        toast(`${at + 1}쪽을 다시 쓰지 못했습니다.${mine.message ? ` ${mine.message}` : ''}`, 'error')
      }
    }
    if (settled.length) setAwaited((before) => new Map([...before].filter(([key]) => !settled.includes(key))))
  }, [awaited, pages, mine, running, waiting, toast])

  const restorePage = useRef<(at: Pick<SaveRequest, 'name' | 'index'>) => void>(() => {}) // 알림의 ‘되돌리기’가 부른다
  const lastRevision = useRef(work.revision)
  // 다시 번역하기로 한 쪽이 끝났는지 — 결과 없이 대기열에서 빠졌거나 프로그램을 다시 켰으면(번호가 줄어든다) 알리지 않고 뺀다
  useEffect(() => {
    const restarted = work.revision < lastRevision.current
    lastRevision.current = work.revision
    const ended: string[] = []
    for (const [key, { index: at, revision }] of asked) {
      const result = work.page_results.find((item) => item.book_id === book.id && item.page === key && item.revision > revision)
      if (!result && !restarted && (work.revision < revision || retranslating(key))) continue
      ended.push(key)
      if (result?.ok) {
        const undo = result.kept ? { label: '되돌리기', run: () => restorePage.current({ name: key, index: at }) } : undefined
        offers.current.set(key, toast(`${at + 1}쪽을 다시 번역했습니다.`, 'info', undo))
      } else if (result) toast(`${at + 1}쪽을 다시 번역하지 못했습니다. ${result.message}`, 'error')
    }
    if (ended.length) setAsked((before) => new Map([...before].filter(([key]) => !ended.includes(key))))
  }) // 대기열과 작업이 바뀔 때마다 본다

  // 새 그림에 들어간 고침은 미리 보기에서 뺀다
  useEffect(() => {
    setSaved((before) => {
      const kept = Object.entries(before).filter(([key]) => pages.some((p) => p.name === key && awaitsRedraw(p, mine)))
      return kept.length === Object.keys(before).length ? before : Object.fromEntries(kept)
    })
  }, [pages, mine])

  // 이 책의 번역이 끝났거나 이 쪽이 막 쓰였으면 대사를 다시 받는다 — 번역하는 동안 연 쪽도 끝나면 고칠 수 있게, 다시 쓴
  // 쪽은 그린 크기를 새로 받게. 쪽을 넘겼을 때는 위에서 받는다
  const settled = useRef({ name, locked, version })
  useEffect(() => {
    const before = settled.current
    settled.current = { name, locked, version }
    if (before.name === name && ((before.locked && !locked) || before.version !== version)) loadLines()
  }, [name, locked, version, loadLines])

  // 저장하지 않은 고침 전부 — 확인한 고침에, 열어 둔 대사에 적은 것을 얹는다. 적은 값이 올바르지 않으면 오류 글
  const openLine = shownLines.find((line) => line.id === openId) ?? null
  // 열어 둔 대사의 자리·방향·폭·색이 미리 보이던 것(저장했거나 확인한 고침)과 달라졌는가 — 쪽 위 미리 보기가 따라 움직인다
  const typedWidth = Number(draft?.width) || null
  const openWidth = typedWidth && pageLines ? Math.min(Math.max(typedWidth, pageLines.width_range[0]), pageLines.width_range[1]) : typedWidth
  const previewed = openLine && draftOf(openLine, { ...saved[name]?.[openLine.id], ...edits[openLine.id] })
  const reshaped = !!(
    previewed &&
    draft &&
    (!sameOffset(draft.offset, previewed.offset) || (['erase', 'direction', 'width', 'color', 'rim'] as const).some((key) => draft[key] !== previewed[key]))
  )
  const all = ((): Record<string, LineEdit> | string => {
    if (!openLine || !draft || !pageLines) return edits
    const edit = editOf(openLine, draft, pageLines)
    if (typeof edit === 'string') return edit
    // 번역하지 못한 대사는 저장된 번역도 빈 글이다 — 원문으로 두기로 정한 것은 다시 열어도 그대로 남긴다
    if (UNANSWERED.includes(openLine.status) && !draft.erase && !draft.translation.trim() && edits[openLine.id]?.translation === '') edit.translation = ''
    const next = { ...edits }
    if (isNew(openLine.id) ? edit.translation || edit.erase : Object.keys(edit).length) next[openLine.id] = isNew(openLine.id) ? { ...edit, box: openLine.box } : edit
    else delete next[openLine.id]
    return next
  })()
  const unsaved = typeof all === 'string' ? Math.max(1, pending) : Object.keys(all).length
  const typing = typeof all === 'string' || JSON.stringify(all) !== JSON.stringify(edits) // 적고 있는 대사가 아직 확인 전
  const unsavedRef = useRef(0)
  unsavedRef.current = unsaved

  const clearEdits = () => {
    setEdits({})
    setAdded([])
    setDrawing(null)
    setChosen(null)
    setOpenId(null)
  }
  // 글을 새로 찾으면 대사의 번호가 달라진다 — 저장하지 않은 고침은 원문과 자리가 같은 대사로 옮기고, 그런 대사가 없으면 버린다.
  // 새 대사를 저장했는데 답만 받지 못했을 때도 이미 저장된 그 대사로 옮긴다 — 다시 저장해도 같은 대사가 둘이 되지 않게
  rebase.current = (data) => {
    const before = known.current?.bookId === book.id && known.current.data.page === name ? known.current.data : null
    if (!before || (!data.has_page && locked)) return // 번역하는 동안에는 새 대사가 올 때까지 기다린다
    const now = (line: Line) => data.lines.find((other) => other.original === line.original && String(other.box) === String(line.box))
    const storedId = (id: string) => {
      const box = String(added.find((line) => line.id === id)?.box)
      return data.lines.find((line) => line.added && String(line.box) === box && !before.lines.some((old) => old.added && String(old.box) === box))?.id
    }
    const line = before.lines.find(({ id }) => id === openId)
    const same = line && now(line)
    const typed = line && draft && JSON.stringify(editOf(line, draft, before)) !== '{}' // 열어 둔 대사에 적던 것이 있는가
    if (before.lines.some((old) => now(old)?.id !== old.id) || added.some(({ id }) => storedId(id))) {
      setSaved(({ [name]: _, ...rest }) => rest)
      setChosen(null)
      closeToast(undoOffer.current)
      const next: Record<string, LineEdit> = {}
      let lost = typed && !same && !(line.id in edits) ? 1 : 0
      for (const [id, edit] of Object.entries(edits)) {
        const old = before.lines.find((other) => other.id === id)
        const to = old ? now(old)?.id : isNew(id) ? (storedId(id) ?? id) : undefined
        const { box, ...rest } = edit
        if (to) next[to] = isNew(to) ? edit : rest
        else lost++
      }
      setEdits(next)
      setAdded((list) => list.filter(({ id }) => !storedId(id)))
      if (line) setOpenId(same?.id ?? null)
      else if (openId) setOpenId(storedId(openId) ?? openId)
      if (lost) toast(`이 쪽의 글을 새로 찾아, 저장하지 않은 고침 ${lost}개를 버렸습니다.`, 'error')
    }
    if (!line || !same || !draft) return
    const edit = editOf(line, draft, before)
    const translation = draft.translation === line.translation ? same.translation : draft.translation
    setDraft({ ...(typeof edit === 'string' ? draft : draftOf(same, edit)), translation }) // 고치지 않은 칸은 새 값으로
  }

  // 고치기 칸을 닫거나 저장을 마치면 초점을 목록의 그 대사 줄로 돌려준다
  useEffect(() => {
    if (openId || saving) return // 저장하는 동안에는 목록을 누를 수 없어 끝난 뒤에
    const root = rootRef.current
    const line = returnTo.current && root?.querySelector<HTMLElement>(`.line-item[data-line="${returnTo.current}"]`)
    // 그 줄이 없어졌거나(새 대사의 번호가 바뀜 · 뺌) 누른 단추가 사라졌으면 고치기 칸의 머리로, 칸도 닫혔으면 쪽으로
    if (returnTo.current || document.activeElement === document.body)
      (line || root?.querySelector<HTMLElement>('.panel-add') || stageRef.current)?.focus()
    returnTo.current = null
  }, [openId, saving])

  // 여러 대사 고르기를 시작하면 첫 줄로, 끝내면 그 단추로 초점을 옮긴다 — 누른 단추가 화면에서 사라진다
  const choosing = chosen !== null
  useEffect(() => {
    if (choosing) listRef.current?.querySelector<HTMLElement>('.line-item')?.focus()
    else if (chooseRef.current) rootRef.current?.querySelector<HTMLElement>('.panel-choose')?.focus()
    chooseRef.current = false
  }, [choosing])

  // 쪽에서 고른 대사가 목록에서도 보이게
  useEffect(() => {
    if (openId) listRef.current?.querySelector(`[data-item="${openId}"]`)?.scrollIntoView({ block: 'nearest' })
  }, [openId])

  // 목록에서 고른 대사가 확대한 쪽에서도 보이게
  useEffect(() => {
    if (openId) stageRef.current?.querySelector('.spot.active')?.scrollIntoView({ block: 'nearest', inline: 'nearest' })
  }, [openId])

  // 쪽 띠에서 지금 쪽이 가운데 오게
  useEffect(() => {
    stripRef.current?.querySelector('[aria-current="page"]')?.scrollIntoView({ block: 'nearest', inline: 'center' })
  }, [index, strip, only])

  // 쪽을 넘기거나 닫기 전에 — 저장하지 않은 고침이 있으면 먼저 묻고, 저장 요청이 오가는 잠깐은 넘기지 않는다
  const guard = useCallback((run: () => void, stays = false) => {
    if (request.current) return
    if (unsavedRef.current) setLeave({ run, stays })
    else run()
  }, [])

  // 한 쪽 앞으로 — 마지막 쪽에서는 다음 권을 먼저 알리고, 한 번 더 넘기면 다음 권을 연다
  const reach = only ? found[only] : null // 골라 보는 동안 오갈 쪽 — 지금 쪽은 방금 완성돼 빠졌을 수 있다
  const before = reach ? (reach.filter((at) => at < index).pop() ?? -1) : index - 1
  const after = reach ? (reach.find((at) => at > index) ?? -1) : index < pages.length - 1 ? index + 1 : -1
  const atEnd = after < 0
  const ended = atEnd && endedAt === name
  const forward = () => {
    if (!atEnd) guard(() => onIndex(after))
    else if (ended && !only && next?.readable) guard(next.open)
    else setEndedAt(name)
  }
  const back = () => before >= 0 && guard(() => onIndex(before))

  // 뒤로 가기처럼 이 화면 밖에서 주소가 바뀔 때도 똑같이 묻는다 — 버리기로 하면 가려던 주소로 간다
  useNavigationGuard(
    useCallback((target: string) => {
      const here = `#/book/${book.id}/page/${index + 1}`
      if (target === here || target.startsWith(`${here}/`)) return true // 같은 쪽에서 골라 보기만 바꾼다
      if (request.current) return false
      if (!unsavedRef.current) return true
      setLeave({ run: () => window.location.replace(target), stays: false })
      return false
    }, [book.id, index]),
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
    stageRef.current?.focus() // 화살표 키로 확대한 쪽을 바로 움직일 수 있게
    document.body.style.overflow = 'hidden'
    return () => {
      document.body.style.overflow = ''
    }
  }, [])

  useEffect(() => {
    // 초점을 Tab으로 옮겨 다니는 중인지 적어 둔다 — 그때만 쪽 자리에 초점 테두리를 보이고, Space가 단추를 누른다
    const root = rootRef.current
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Tab') root?.setAttribute('data-tabbed', '')
      // Ctrl+S는 글자를 넣는 칸에서도 저장한다 — 한글 자판에서도 듣게 글쇠의 자리로 가른다. 사전 칸에서는 적던 것이 사라지지 않게 듣지 않는다
      if (e.code === 'KeyS' && (e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey) {
        e.preventDefault()
        if (!leave && !askingAgain && unsaved && canEdit && !(e.target instanceof Element && e.target.closest('.le-term'))) saveAndRender()
        return
      }
      const onCheckbox = e.target instanceof HTMLInputElement && e.target.type === 'checkbox'
      if (e.defaultPrevented || isComposing(e) || (isTyping(e.target) && !(onCheckbox && e.key === 'Escape')) || leave || askingAgain) return
      if (e.key === 'Escape') {
        if (drawing) stopDrawing()
        else if (chosen) stopChoosing()
        else if (openId) cancel()
        else if (panel) setPanel(false)
        else if (ended) setEndedAt(null)
        else guard(onClose)
        return
      }
      if (e.altKey || e.ctrlKey || e.metaKey || (e.shiftKey && e.key !== '+' && e.key !== ' ')) return
      if (e.target instanceof Element && e.target.closest('.menu')) return // 열어 둔 메뉴가 다른 쪽을 가리키게 되지 않게
      if (chosen?.size && /^( |Page|Home|End|Arrow)/.test(e.key)) return // 골라 둔 대사를 쪽을 넘기다 잃지 않게
      if ([' ', 'PageDown', 'PageUp', 'Home', 'End'].includes(e.key) && e.target instanceof Element) {
        // 고치기 칸은 그 칸을 내리고, 알림의 단추는 그대로 눌리고, Tab으로 옮겨 간 단추에서 Space는 그 단추를 누른다. 마우스로 누른 단추에 초점이 남아
        // 있을 때는 읽기를 이어 간다
        if (e.target.closest('.reader-panel, .toasts')) return
        if (e.key === ' ' && e.target.closest('[data-tabbed] button')) return
      }
      const goForward = () => !(atEnd && e.repeat) && forward() // 누르고 있다가 다음 권까지 넘어가지 않게
      const read = (direction: 1 | -1) => {
        if (zoom.scrollPage(direction)) return
        if (direction > 0) goForward()
        else if (before >= 0) {
          guard(() => {
            zoom.landAtEnd()
            onIndex(before)
          })
        }
      }
      const turn: Record<string, () => unknown> = {
        ArrowRight: goForward,
        ArrowLeft: back,
        ' ': () => read(e.shiftKey ? -1 : 1),
        PageDown: () => read(1),
        PageUp: () => read(-1),
        Home: () => before >= 0 && guard(() => onIndex(reach?.[0] ?? 0)),
        End: () => !atEnd && guard(() => onIndex(reach?.at(-1) ?? pages.length - 1)),
        '+': zoom.zoomIn,
        '=': zoom.zoomIn, // 자판에서 + 자리의 글쇠
        '-': zoom.zoomOut,
        '0': () => zoom.choose('page'),
      }
      // 한글 자판에서도 듣게 글쇠의 자리로 가른다
      const action = e.code === 'KeyV' ? () => chooseMode(mode === 'original' ? 'translated' : 'original') : turn[e.key]
      if (!action) return
      e.preventDefault()
      action()
    }
    const onPointer = () => root?.removeAttribute('data-tabbed')
    window.addEventListener('keydown', onKey)
    window.addEventListener('pointerdown', onPointer, true)
    return () => {
      window.removeEventListener('keydown', onKey)
      window.removeEventListener('pointerdown', onPointer, true)
    }
  }) // 늘 지금 화면의 값으로 움직이게 그릴 때마다 새로 건다

  if (!page) return null
  // 크게 볼 때와 원고가 없을 때는 줄이지 않은 그림을 받는다 — 브라우저가 못 여는 TIFF는 늘 줄인 그림(JPG)으로
  const fileWidth = (zoom.sharp > 1600 || noSource) && !/\.tiff?$/i.test(name) ? 0 : 1600
  const original = pageUrl(book.id, page.name, 'original', fileWidth)
  const translated = pageUrl(book.id, page.name, 'translated', fileWidth, version)
  const skipped = pageLines?.lines.filter((line) => line.status !== 'translated' && !line.erase).length ?? 0
  // 지금 고친 것까지 저장해도 남는, 번역하지 못한 대사 수 — 모두 채우거나 원문으로 두어야 이 쪽을 쓸 수 있다
  const unanswered = (line: Line) => outcome(line, (typeof all === 'string' ? edits : all)[line.id]) === 'unanswered'
  const unansweredCount = pageLines?.lines.filter(unanswered).length ?? 0

  const badgeOf = (line: Line) => {
    const edit = edits[line.id]
    if (!edit) return null
    const next = outcome(line, edit)
    if (next === 'erase' && !line.erase) return '지우기'
    if (isNew(line.id)) return '추가'
    return next === 'keep' && (line.erase || line.status !== 'excluded') ? (line.added ? '빼기' : '원문') : '수정'
  }

  // 열어 둔 대사에 적던 것을 확인한 것으로 올리고 고침 전부를 돌려준다 — 적은 값이 올바르지 않으면 그 대사에 머물고 null.
  // 번역도 적지 않고 지우기로도 하지 않은 새 대사는 남기지 않는다
  const stage = () => {
    if (typeof all === 'string') {
      setDraftError(all)
      return null
    }
    setEdits(all)
    setAdded((before) => before.filter((line) => line.id in all))
    return all
  }

  // 다른 대사로 옮겨 가면 적던 것은 확인한 것으로 올린다
  const open = (line: Line) => {
    setPanel(true)
    const staged = line.id === openId ? null : stage()
    if (!staged) return
    setDrawing(null)
    setChosen(null)
    setOpenId(line.id)
    setDraft(draftOf(line, staged[line.id]))
    setDraftError('')
  }

  // 목록에서 바로 앞(-1)이나 뒤(1)의 대사로
  const step = (by: 1 | -1) => {
    const to = shownLines[shownLines.findIndex((line) => line.id === openId) + by]
    if (to) open(to)
  }

  // 빠진 대사 넣기 — 쪽 위에 원문의 자리를 그리면 새 대사가 목록 끝에 열린다. 이미 그린 새 대사는 자리만 다시 그린다
  const startDrawing = (id?: string) => {
    if (!id) {
      if (!stage()) return
      setChosen(null)
      setOpenId(null)
    }
    setDrawing(id ?? `+${1 + Math.max(0, ...added.map((line) => Number(line.id)))}`)
  }
  const stopDrawing = () => {
    setDrawing(null)
    rootRef.current?.querySelector<HTMLElement>(openId ? '#line-text' : '.panel-add')?.focus()
  }
  const finishDrawing = (box: Line['box']) => {
    if (!drawing) return
    if (drawing === openId) {
      setAdded((before) => before.map((line) => (line.id === drawing ? { ...line, box } : line)))
      stopDrawing()
      return
    }
    const line = newLine(drawing, box)
    setAdded((before) => [...before, line])
    setDrawing(null)
    setOpenId(line.id)
    setDraft(draftOf(line))
    setDraftError('')
  }

  // 버린 고침을 알림에서 되돌릴 수 있게 한다 — 그사이 쪽을 넘겼거나 다른 고침을 했으면 그것을 덮어쓰지 않는다
  restore.current = (dropped) => {
    if (dropped.name !== name || saving || typing || JSON.stringify(edits) !== JSON.stringify(dropped.after)) {
      toast(TOO_LATE, 'error')
      return
    }
    setEdits(dropped.edits)
    setAdded(dropped.added)
    setChosen(null)
    setOpenId(dropped.openId)
    setDraft(dropped.draft)
    setDraftError('')
    if (dropped.openId) setPanel(true)
  }
  const offerUndo = (text: string, after: Record<string, LineEdit>) => {
    const dropped = { name, edits, after, added, openId, draft }
    closeToast(undoOffer.current)
    undoOffer.current = toast(text, 'info', { label: '되돌리기', run: () => restore.current(dropped) })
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
    setDrawing(null)
    setOpenId(null)
  }

  // 고치기 칸을 닫을 때도 적던 것은 확인한 것으로 올린다 (아래 저장 줄에 남는다)
  const closePanel = () => {
    if (!stage()) return
    setDrawing(null)
    setChosen(null)
    setOpenId(null)
    setPanel(false)
  }

  // 확인한 고침은 쪽 위에 먼저 미리 보여 주고, 아래 줄의 버튼으로 저장해 이 쪽을 다시 쓴다
  const commit = () => {
    if (!openLine) return
    if (isNew(openLine.id) && !draft?.erase && !draft?.translation.trim()) setDraftError('이 자리에 쓸 번역을 입력하세요. 글자만 지우려면 ‘번역 없이 글자만 지우기’를 켜세요.')
    else if (stage()) close()
  }

  // 취소 — 이 대사에 적던 것만 버린다
  const cancel = () => {
    if (typing) offerUndo('입력하던 내용을 버렸습니다.', edits)
    setAdded((before) => before.filter((line) => line.id in edits))
    close()
  }

  // 원문으로 두기 — 번역을 비워 '번역 제외'로 저장한다. 다시 쓰면 그 자리는 지우지 않아 원문 그림이 그대로 남는다. 직접 넣은
  // 대사는 비워 저장하면 서버가 뺀다. 아직 저장하지 않은 새 대사는 여기서 바로 뺀다
  const deleteLine = () => {
    if (!openLine) return
    if (isNew(openLine.id)) {
      const { [openLine.id]: _, ...rest } = edits
      if (typing || openLine.id in edits) offerUndo('넣은 대사를 뺐습니다.', rest)
      setEdits(rest)
      setAdded((before) => before.filter((line) => line.id in rest))
    } else {
      const next = { ...edits, [openLine.id]: keepEdit(openLine) }
      if (typing || openLine.id in edits || openLine.added) offerUndo(openLine.added ? '넣은 대사를 뺐습니다.' : '원문으로 두었습니다.', next)
      setEdits(next)
    }
    close()
  }

  // 여러 대사 고르기 — 목록이나 쪽 위에서 고른 대사를 한꺼번에 원문으로 두거나 글자만 지운다
  const startChoosing = () => {
    if (!stage()) return
    setDrawing(null)
    setOpenId(null)
    setChosen(new Set())
  }
  const stopChoosing = () => {
    setChosen(null)
    chooseRef.current = true
  }
  const toggleChosen = (id: string) =>
    setChosen((before) => {
      const next = new Set(before)
      if (!next.delete(id)) next.add(id)
      return next
    })
  const changeChosen = (to: 'keep' | 'erase') => {
    const picked = shownLines.filter((line) => chosen?.has(line.id))
    const next = { ...edits }
    for (const line of picked) {
      // 저장된 그대로인 대사는 고침을 남기지 않는다. 아직 저장하지 않은 새 대사는 바로 뺀다
      const already = to === 'erase' ? line.erase : !line.erase && line.status === 'excluded'
      if (already || (to === 'keep' && isNew(line.id))) delete next[line.id]
      else next[line.id] = to === 'keep' ? keepEdit(line) : isNew(line.id) ? { erase: true, box: line.box } : { erase: true }
    }
    if (JSON.stringify(next) === JSON.stringify(edits)) toast(to === 'keep' ? '이미 원문으로 두는 글자입니다.' : '이미 글자만 지우는 자리입니다.')
    else offerUndo(to === 'keep' ? `대사 ${picked.length}개를 원문으로 두었습니다.` : `대사 ${picked.length}개를 글자만 지우게 했습니다.`, next)
    setEdits(next)
    setAdded((before) => before.filter((line) => line.id in next))
    stopChoosing()
  }

  // 고친 내용 버리기 — 확인한 고침을 모두 버리고, 열어 둔 대사에 적던 것도 저장된 값으로 돌린다
  const revert = () => {
    offerUndo('고친 내용을 버렸습니다.', {})
    setEdits({})
    setAdded([])
    setDrawing(null)
    if (openLine && isNew(openLine.id)) setOpenId(null)
    else if (openLine) setDraft(draftOf(openLine))
    setDraftError('')
    rootRef.current?.querySelector<HTMLElement>(!openLine || isNew(openLine.id) ? '.panel-add' : openLine.erase ? '.le-check input' : '#line-text')?.focus() // 누른 단추는 사라진다
  }

  const dropAndLeave = () => {
    setLeave(null)
    unsavedRef.current = 0 // 아래에서 주소를 바꾸는 순간에는 이미 버린 것으로 본다
    clearEdits()
    leave?.run()
  }

  const beginRequest = (at = { name, index }): SaveRequest | null => {
    if (request.current || locked) return null
    const target: SaveRequest = { ...at, controller: new AbortController(), timer: 0 }
    target.timer = window.setTimeout(() => {
      // 응답을 그만 기다려도 서버가 이미 저장한 것은 남는다
      target.controller.abort()
      if (!endRequest(target)) return
      toast('요청을 확인하는 데 시간이 오래 걸립니다. 저장 상태를 확인한 뒤 다시 시도하세요.', 'error')
      loadLines()
      onRefresh()
    }, SAVE_TIMEOUT)
    request.current = target
    setSaving(true)
    return target
  }

  const send = <T,>(target: SaveRequest, path: string, method: 'POST' | 'PUT', body: unknown = {}) =>
    api<T>(path, { method, body: JSON.stringify(body), signal: target.controller.signal })

  // 고친 대사를 저장한다 — 저장하면 서버가 이 쪽을 '다시 그려야 하는 쪽'으로 적어 두므로, 뒤이은 요청이 실패해도 남는다
  const saveLines = async (target: SaveRequest, changes: Record<string, LineEdit>, version: string) => {
    const result = await send<(Pick<PageLines, 'version'> & { left: number }) | null>(
      target, `/api/books/${book.id}/lines/${encodeURIComponent(target.name)}`,
      'PUT', { edits: changes, version, compact: true })
    if (!result?.version) throw new Error('저장됐는지 확인하지 못했습니다. 고친 내용은 그대로 있으니 다시 저장하세요.')
    setSaved((before) => {
      const merged = { ...before[target.name] }
      for (const [id, edit] of Object.entries(changes)) if (!isNew(id)) merged[id] = { ...merged[id], ...edit }
      // 넣은 대사를 빼면 뒤 대사들의 번호가 당겨지므로 옛 번호로 적어 둔 미리 보기를 버린다
      const renumbered = pageLines?.lines.some((line) => line.added && line.id in changes && outcome(line, changes[line.id]) === 'keep')
      return { ...before, [target.name]: renumbered ? {} : merged }
    })
    setEdits({})
    setAdded([])
    return result
  }

  // 다시 쓰기 요청까지 받아들여진 뒤 — 책과 작업 상태를 새로 받아 화면을 맞춘 다음 저장 중 표시를 거둔다
  const finishRequest = async (target: SaveRequest, revision: number, redraws: boolean) => {
    await Promise.all([onRefresh(), catchUp(revision), loadLines()])
    if (endRequest(target) && redraws) setAwaited((before) => new Map(before).set(target.name, target.index))
  }

  // 저장하고 이 쪽 다시 쓰기 — 열어 둔 대사에 적던 것도 함께 저장한다. 번역하지 못한 대사가 남은 쪽은 저장만 한다. 저장하지
  // 못했으면 false
  const saveAndRender = async (): Promise<boolean> => {
    if (locked) toast(LOCKED, 'error')
    if (!pageLines || !stage() || typeof all === 'string') return false
    const target = beginRequest()
    if (!target) return false
    returnTo.current = openId
    setOpenId(null)
    setDrawing(null)
    setChosen(null)
    closeToast(saveError.current)
    closeToast(undoOffer.current)
    try {
      const left = Object.keys(all).length ? (await saveLines(target, all, pageLines.version)).left : unansweredCount
      if (left) {
        await Promise.all([onRefresh(), loadLines()])
        if (endRequest(target)) toast(`저장했습니다. 번역하지 못한 대사 ${left}개를 마저 채우면 ${target.index + 1}쪽을 완성합니다.`)
        return true
      }
      const accepted = await send<{ revision: number }>(
        target, `/api/books/${book.id}/retypeset/${encodeURIComponent(target.name)}`, 'POST')
      await finishRequest(target, accepted.revision, true)
      return true
    } catch (e) {
      if (!endRequest(target)) return false
      saveError.current = toast((e as Error).message, 'error')
      loadLines()
      onRefresh()
      return false
    }
  }

  // 이 쪽만 다시 번역한다 — 새 번역을 다 받을 때까지 서버가 전의 번역과 그림을 그대로 둔다
  const retranslate = async (how: PageMode) => {
    setAskingAgain(false)
    setSending(name)
    closeToast(offers.current.get(name) ?? 0)
    clearEdits()
    try {
      const { revision } = await post<{ revision: number }>(`/api/books/${book.id}/retranslate/${encodeURIComponent(name)}`, { mode: how })
      setAsked((before) => new Map(before).set(name, { index, revision }))
    } catch (e) {
      fail(e)
    }
    setSending((now) => (now === name ? null : now))
  }

  // 다시 번역하기 전의 대사로 되돌려 다시 쓴다 — 지금 대사는 서버에 남아 한 번 더 누르면 돌아온다
  const restorePrevious = async (at = { name, index }) => {
    const target = beginRequest(at)
    if (!target) {
      toast(locked ? '이 책을 번역하는 중이라 되돌리지 못했습니다. 끝난 뒤 ‘이 쪽’ 메뉴에서 되돌리세요.' : '저장이 끝난 뒤 ‘이 쪽’ 메뉴에서 되돌리세요.', 'error')
      return
    }
    closeToast(offers.current.get(target.name) ?? 0)
    if (target.name === name) clearEdits()
    try {
      const { revision, left } = await send<{ revision: number; left: number }>(target, `/api/books/${book.id}/restore/${encodeURIComponent(target.name)}`, 'POST')
      setSaved((before) => ({ ...before, [target.name]: {} }))
      await finishRequest(target, revision, !left)
      if (left) toast(`${target.index + 1}쪽을 되돌렸습니다. 번역하지 못한 대사 ${left}개를 마저 채우면 이 쪽을 완성합니다.`)
    } catch (e) {
      if (endRequest(target)) toast((e as Error).message, 'error')
      onRefresh()
    }
  }

  useEffect(() => {
    restorePage.current = (at) => (at.name === name ? guard(() => restorePrevious(at), true) : restorePrevious(at))
  })

  // 사전에 넣기 — 이 쪽에서 고친 대사(열린 대사 포함)를 먼저 저장한 뒤 사전에 넣으며 이 책 대사의 옛 표기를 바꾼다.
  // 서버가 대사가 바뀐 쪽과 이 쪽(고친 대사를 저장했으면)을 다시 쓴다. 실패하면 까닭 글을 돌려준다
  const addTerm = async (entry: TermEntry): Promise<string | null> => {
    if (!pageLines || !openLine || !draft) return null
    if (typeof all === 'string') return all
    const target = beginRequest()
    if (!target) return '저장이 끝난 뒤 다시 시도하세요.'
    const saving = Object.keys(all).length > 0
    try {
      const stored = saving ? await saveLines(target, all, pageLines.version) : { version: pageLines.version, left: unansweredCount }
      const result = await send<DictionaryAdd>(target, '/api/dictionary', 'POST', {
        ...entry, book_id: book.id, version: stored.version, pages: (saving || edited) && !stored.left ? [target.name] : [],
      })
      close()
      const count = result.pages.length
      toast(
        `사전에 추가했습니다 (${result.source} → ${result.target}). ` +
          (result.lines ? `이 책 대사 ${result.lines}곳을 바꿨습니다. ` : '') +
          (!count ? '다음 번역부터 적용됩니다.' : job?.status === 'running' ? `지금 작업이 끝나면 ${count}쪽을 다시 씁니다.` : `${count}쪽을 다시 씁니다.`),
      )
      await finishRequest(target, result.revision, result.pages.includes(target.name))
      return null
    } catch (e) {
      if (!endRequest(target)) return '요청 결과를 확인하지 못했습니다. 다시 열어 확인하세요.'
      loadLines()
      onRefresh()
      return (e as Error).message
    }
  }

  // 다른 작업이 돌고 있으면 다시 쓰기는 그 작업 다음 차례다
  const turn = running && mine.mode === 'retypeset' ? '지금 다시 쓰는 쪽들이 끝나면' : `‘${job?.title}’ 작업이 끝나면`
  const busyNow = job?.status === 'running'
  const rewrite = typeset ? '다시 씁니다' : '씁니다'
  const editBar = !saving && (unsaved > 0 || (edited && !locked && !redrawing)) && (
    <div className="editbar" role="status">
      <span className="num">
        {unsaved
          ? unansweredCount
            ? `번역하지 못한 대사가 ${unansweredCount}개 남았습니다. 번역을 입력하거나 원문으로 두면 이 쪽을 완성합니다.`
            : (typing
                ? `고친 대사 ${unsaved}개(입력 중인 대사 포함)를 저장하면 `
                : typeset
                  ? `고친 대사 ${unsaved}개를 쪽 위에 미리 보여 주고 있습니다. 저장하면 `
                  : `고친 대사 ${unsaved}개를 저장하면 `) +
              (busyNow ? `${turn} 이 쪽을 ${rewrite}.` : `이 쪽${typeset ? '만 다시 씁니다' : '을 완성합니다'}. 보통 몇 초 걸립니다.`)
          : queued
            ? `번역은 저장했습니다. ${turn} 이 쪽을 ${rewrite}.`
            : typeset
              ? '번역은 저장했습니다. 이 쪽을 다시 써야 그림에 반영됩니다.'
              : '번역은 저장했습니다. 이 쪽을 쓰면 번역본이 완성됩니다.'}
      </span>
      {(unsaved > 0 || !queued) && (
        <div className="editbar-actions">
          {unsaved > 0 && (
            <button className="btn small" onClick={revert}>
              고친 내용 버리기
            </button>
          )}
          <button className="btn small primary" onClick={saveAndRender} title={unsaved ? 'Ctrl+S' : undefined}>
            {unansweredCount ? '저장' : `${unsaved ? '저장하고 ' : ''}이 쪽 ${typeset ? '다시 쓰기' : '쓰기'}`}
          </button>
        </div>
      )}
    </div>
  )
  // 이 쪽을 다시 번역하는 일이 어디까지 갔는지 — 새 번역이 올 때까지는 지금 번역본을 그대로 볼 수 있게 쪽을 덮지 않는다
  const againNote = translatingAgain
    ? mine.stage !== 'typesetting' && '이 쪽을 다시 번역하는 중입니다. 새 번역이 올 때까지 지금 번역본을 보여 줍니다.'
    : askedHere
      ? inQueue && busyNow
        ? `‘${job.title}’ 작업이 끝나면 이 쪽을 다시 번역합니다. 그동안 이 쪽은 고칠 수 없습니다.`
        : '이 쪽을 다시 번역하도록 요청했습니다…'
      : inQueue && '대기열이 멈춰 있어 이 쪽을 아직 다시 번역하지 않았습니다. 지금 하려면 ‘이 쪽’ 메뉴에서 다시 번역하세요.'
  // 저장했지만 아직 그림에 들어가지 않은 고침 위에 새 고침을 얹은 미리 보기
  const savedHere = saved[name] ?? {}
  const previewOf = (line: Line): LineEdit | null => {
    const undrawn = line.added && line.size_drawn == null && edited // 저장했지만 아직 쪽에 쓰지 않은 새 대사
    const edit = undrawn || line.id in savedHere || line.id in edits ? { ...savedHere[line.id], ...edits[line.id] } : null
    if (line.id !== openId || !draft || !reshaped) return edit
    const { translation, erase, offset, direction, color, rim } = draft
    return { ...edit, translation, erase, offset, direction, width: openWidth, color, rim }
  }

  return (
    <div ref={rootRef} className={`reader${drawing ? ' drawing' : ''}`} role="dialog" aria-modal="true" aria-label={`${index + 1}쪽 읽기`}>
      <header className="reader-top">
        <button className="btn ghost back" onClick={() => guard(onClose)} aria-label={`책 화면으로 — ${book.title}`}>
          <ChevronLeft />
          <span className="label">{book.title}</span>
        </button>
        <span className="where num">
          {index + 1} / {pages.length}쪽
          {only && <em>{filterLabel(only)}만</em>}
        </span>
        {!noSource && (page.translated || page.failed_lines > 0 || typeset) && (
          <div className="page-menu">
            <MoreMenu
              className="btn"
              label="이 쪽"
              face={
                <>
                  <span>이 쪽</span>
                  <ChevronDown size={14} />
                </>
              }
            >
              <button
                role="menuitem"
                onClick={() => guard(() => setAskingAgain(true), true)}
                disabled={askedHere || (running && isWholeBook(mine.mode))}
              >
                {askedHere ? '다시 번역하는 중' : '이 쪽만 다시 번역…'}
              </button>
              {page.replaced && (
                <button role="menuitem" onClick={() => guard(() => restorePrevious(), true)} disabled={locked || askedHere || saving}>
                  다시 번역하기 전으로 되돌리기
                </button>
              )}
            </MoreMenu>
          </div>
        )}
        <span className="spacer" />
        {noSource ? (
          <span className="note">원본을 찾지 못해 번역본만 보입니다</span>
        ) : typeset ? (
          <div className="seg" role="radiogroup" aria-label="보기" onKeyDown={onRadioKey}>
            {MODES.map((m) => (
              <button key={m.id} type="button" role="radio" aria-checked={mode === m.id} title={m.id === 'both' ? undefined : '번역과 원본 번갈아 보기 (V)'} onClick={() => chooseMode(m.id)}>
                {m.label}
              </button>
            ))}
          </div>
        ) : (
          <span className="note">
            번역본이 아직 없어 원본만 보입니다{!running && page && book.status !== 'new' && ` (${unfinishedReason(page)})`}
          </span>
        )}
        <div className="zoom" role="group" aria-label="쪽 크기">
          <button className="btn icon" aria-label="축소" title="축소 (−)" onClick={zoom.zoomOut}>
            <MinusIcon size={16} />
          </button>
          <MoreMenu
            className="btn"
            label={`쪽 크기 — ${FITS.find((fit) => fit.id === zoom.zoom)?.label ?? `${zoom.percent}%`}`}
            face={
              <>
                <span className="num">{FITS.find((fit) => fit.id === zoom.zoom)?.short ?? `${zoom.percent}%`}</span>
                <ChevronDown size={14} />
              </>
            }
          >
            {FITS.map((fit) => (
              <button key={fit.id} role="menuitemradio" aria-checked={zoom.zoom === fit.id} onClick={() => zoom.choose(fit.id)}>
                {fit.label}
              </button>
            ))}
            <button className="narrow" role="menuitem" onClick={zoom.zoomIn}>
              확대
            </button>
            <button className="narrow" role="menuitem" onClick={zoom.zoomOut}>
              축소
            </button>
          </MoreMenu>
          <button className="btn icon" aria-label="확대" title="확대 (+)" onClick={zoom.zoomIn}>
            <PlusIcon size={16} />
          </button>
        </div>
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
          <button className="turn prev" aria-label="이전 쪽" title="이전 쪽 (←)" onClick={back} disabled={before < 0}>
            <ChevronLeft size={28} />
          </button>
          <div
            className={`stage-view${zoom.movable ? ' pannable' : ''}`}
            ref={stageRef}
            tabIndex={0}
            role="group"
            aria-label="쪽 그림"
            data-zoom={zoom.frame ? 'scale' : zoom.zoom}
            {...zoom.handlers}
          >
            <div className={`pages ${view}`} style={{ ['--ratio' as string]: String(ratio), ['--frame' as string]: zoom.frame }}>
              {view === 'both' && (
                <div className="frame">
                  <img src={original} alt={`${index + 1}쪽 원본`} draggable={false} />
                  {drawing && canEdit && pageLines && <DrawLayer size={pageLines.size} onDone={finishDrawing} />}
                  <span className="tag" aria-hidden="true">
                    원본
                  </span>
                </div>
              )}
              <div className="frame">
                <img
                  src={noSource ? translated : original}
                  alt={view === 'translated' || view === 'both' ? '' : `${index + 1}쪽 원본`}
                  draggable={false}
                  onLoad={(e) => {
                    const { naturalWidth, naturalHeight } = e.currentTarget
                    fitRatio(naturalWidth, naturalHeight)
                    if (noSource || !natural) setNatural(naturalWidth) // 서버가 크기를 알려 주지 못했을 때만 — 줄인 그림일 수 있다
                  }}
                />
                {view !== 'original' && <img src={translated} alt={`${index + 1}쪽 번역본`} draggable={false} />}
                {view !== 'original' && pageLines && (
                  <div className="previews" aria-hidden="true">
                    {shownLines.map((line) => {
                      const edit = previewOf(line)
                      return edit && <Preview key={line.id} line={line} edit={edit} size={pageLines.size} original={original} />
                    })}
                  </div>
                )}
                {view === 'both' && (
                  <span className="tag" aria-hidden="true">
                    번역
                  </span>
                )}
                {canEdit && pageLines && (
                  <div className="spots">
                    {shownLines.map((line, i) => (
                      <Spot
                        key={line.id}
                        line={line}
                        number={i + 1}
                        size={pageLines.size}
                        badge={badgeOf(line)}
                        shown={panel}
                        active={line.id === openId}
                        chosen={chosen ? chosen.has(line.id) : null}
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
                          view !== 'original' && line.id === openId && draft && !draft.erase && line.status === 'translated'
                            ? (offset) => {
                                setDraft((current) => (current ? { ...current, offset } : current))
                                setDraftError('')
                              }
                            : undefined
                        }
                        onOpen={() => (chosen ? toggleChosen(line.id) : open(line))}
                      />
                    ))}
                    {view !== 'original' && openLine?.status === 'translated' && draft && !draft.erase && !isColumn(openLine, draft.direction) && (
                      <WidthFrame
                        key={openLine.id}
                        box={textBox(openLine, draft.offset, openWidth)}
                        size={pageLines.size}
                        range={pageLines.width_range}
                        onWidth={(width) => {
                          setDraft((current) => (current ? { ...current, width: String(width) } : current))
                          setDraftError('')
                        }}
                      />
                    )}
                  </div>
                )}
                {drawing && canEdit && pageLines && <DrawLayer size={pageLines.size} onDone={finishDrawing} />}
                {(saving || (redrawing && !(translatingAgain && mine.stage !== 'typesetting'))) && (
                  <div className="rendering" role="status">
                    {saving ? '저장하는 중…' : `이 쪽을 ${typeset ? '다시 ' : ''}쓰는 중…`}
                  </div>
                )}
              </div>
            </div>
          </div>
          <button
            className="turn next"
            aria-label={atEnd && !only ? '다음 권' : '다음 쪽'}
            title={atEnd ? undefined : '다음 쪽 (→ 또는 Space)'}
            onClick={() => (atEnd && !only && next?.readable ? guard(next.open) : forward())}
            disabled={atEnd && !only && !next}
          >
            <ChevronRight size={28} />
            {atEnd && !only && next && <span>다음 권</span>}
          </button>
          <div className="stage-foot">
            {ended && only && (
              <div className="endbar" role="status">
                <span>
                  <b>‘{filterLabel(only)}’은 여기까지입니다</b>
                  {reach?.length ? '앞쪽에 더 있으면 이전 쪽으로 가세요.' : '남은 쪽이 없습니다.'}
                </span>
                <div className="editbar-actions">
                  <button
                    className="btn small primary"
                    onClick={() => {
                      onOnly('')
                      stageRef.current?.focus({ preventScroll: true }) // 누른 단추는 사라진다
                    }}
                  >
                    모든 쪽 보기
                  </button>
                </div>
              </div>
            )}
            {ended && !only && (
              <div className="endbar" role="status">
                <span>
                  <b>마지막 쪽입니다</b>
                  {!next
                    ? '이 폴더에는 다음 권이 없습니다.'
                    : next.readable
                      ? `다음 권: ${next.title}`
                      : `다음 권: ${next.title} (아직 번역하지 않음)`}
                </span>
                <div className="editbar-actions">
                  {next ? (
                    <button className="btn small primary" onClick={() => guard(next.open)}>
                      {next.readable ? '다음 권 읽기' : '다음 권 보기'}
                    </button>
                  ) : (
                    <button className="btn small" onClick={() => guard(onClose)}>
                      책 화면으로
                    </button>
                  )}
                </div>
              </div>
            )}
            {!panel && editBar}
            {againNote && !saving && (
              <p className="note" role="status">
                {againNote}
              </p>
            )}
            {locked && !askedHere && typeset && !saving && (
              <p className="note">이 책을 번역하는 동안에는 고칠 수 없습니다. 끝난 뒤에 고치세요.</p>
            )}
          </div>
        </div>

        {panel && canEdit && (
          <aside className="reader-panel" aria-label="대사 고치기">
            <div className="panel-top">
              <div className="panel-title">
                <b className="num">{pageLines ? `대사 ${shownLines.length}개` : '대사'}</b>
                {unansweredCount > 0 ? (
                  <span className="num">번역하지 못한 대사 {unansweredCount}개</span>
                ) : (
                  skipped > 0 && typeset && <span className="num">번역하지 않은 글자 {skipped}곳</span>
                )}
              </div>
              <button
                className="btn small panel-add"
                onClick={() => (drawing ? stopDrawing() : startDrawing())}
                aria-pressed={drawing !== null}
                disabled={!pageLines || saving}
                title="번역에서 빠졌거나 지우고 싶은 글자의 자리를 직접 그립니다"
              >
                <PlusIcon size={14} />
                빠진 대사 넣기
              </button>
              <button className="btn ghost small icon" aria-label="고치기 닫기" onClick={closePanel}>
                <CloseIcon size={16} />
              </button>
            </div>
            {pageLines && shownLines.length > 0 && !drawing && (
              <div className="panel-tools">
                {chosen ? (
                  <>
                    <label>
                      <input
                        type="checkbox"
                        name="choose-all"
                        checked={chosen.size === shownLines.length}
                        ref={(box) => {
                          if (box) box.indeterminate = chosen.size > 0 && chosen.size < shownLines.length
                        }}
                        onChange={(e) => setChosen(new Set(e.target.checked ? shownLines.map((line) => line.id) : []))}
                      />
                      모두 고르기
                    </label>
                    <button className="btn ghost small" onClick={stopChoosing}>
                      고르기 취소
                    </button>
                  </>
                ) : (
                  <button className="btn ghost small panel-choose" onClick={startChoosing} disabled={saving}>
                    여러 대사 한꺼번에 바꾸기
                  </button>
                )}
              </div>
            )}
            {!pageLines ? (
              <div className="line-list" aria-busy="true" />
            ) : shownLines.length ? (
              <ol className="line-list" ref={listRef}>
                {shownLines.map((line, i) => (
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
                        onCancel={cancel}
                        onCommit={commit}
                        onStep={step}
                        onRedraw={isNew(line.id) ? () => startDrawing(line.id) : undefined}
                        onDelete={deleteLine}
                        onAddTerm={addTerm}
                      />
                    ) : (
                      <LineItem
                        line={line}
                        number={i + 1}
                        edit={edits[line.id]}
                        badge={badgeOf(line)}
                        disabled={saving}
                        chosen={chosen ? chosen.has(line.id) : null}
                        onOpen={() => (chosen ? toggleChosen(line.id) : open(line))}
                      />
                    )}
                  </li>
                ))}
              </ol>
            ) : (
              <p className="panel-empty">이 쪽에서 찾은 글자가 없습니다. 번역하거나 지울 글자가 있으면 ‘빠진 대사 넣기’로 자리를 그리세요.</p>
            )}
            {drawing ? (
              <div className="panel-foot">
                <div className="editbar" role="status">
                  <span>
                    <Prose>빠진 대사의 원문이 모두 들어가게 쪽 위를 끌어서 상자를 그리세요. 그 자리의 원문을 지우고 번역을 씁니다. 번역 없이 지우기만 할 수도 있습니다. 키보드로는 Enter로 상자를 놓고, 화살표로 옮기고, Shift+화살표로 크기를 바꾼 뒤 Enter를 누르세요.</Prose>
                  </span>
                  <div className="editbar-actions">
                    <button className="btn small" onClick={stopDrawing}>
                      그리기 취소
                    </button>
                  </div>
                </div>
              </div>
            ) : chosen ? (
              <div className="panel-foot">
                <div className="editbar">
                  <span className="num" role="status">
                    {chosen.size ? `${chosen.size}개를 골랐습니다. 저장하기 전까지는 되돌릴 수 있습니다.` : '바꿀 대사를 목록이나 쪽 위에서 고르세요.'}
                  </span>
                  <div className="editbar-actions">
                    <button className="btn small" onClick={() => changeChosen('erase')} disabled={!chosen.size}>
                      글자만 지우기
                    </button>
                    <button className="btn small" onClick={() => changeChosen('keep')} disabled={!chosen.size}>
                      원문으로 두기
                    </button>
                  </div>
                </div>
              </div>
            ) : (
              editBar && <div className="panel-foot">{editBar}</div>
            )}
          </aside>
        )}
      </div>

      {strip && <PageFilters found={found} total={pages.length} value={only} onChange={onOnly} />}
      {strip && (
        <nav className="filmstrip" aria-label="쪽" ref={stripRef}>
          {pages.map((p, i) => {
            if (reach && i !== index && !reach.includes(i)) return null
            const done = p.typeset || fresh.has(p.name)
            const waits = awaitsRedraw(p, mine)
            return (
              <button
                key={p.name}
                className={`film${done ? '' : ' pending'}`}
                aria-current={i === index ? 'page' : undefined}
                aria-label={`${i + 1}쪽${!done ? ' (번역본 없음)' : waits ? ' (고친 대사 반영 전)' : ''}`}
                onClick={() => i !== index && guard(() => onIndex(i))}
              >
                <img
                  src={pageUrl(book.id, p.name, done ? 'translated' : 'original', 120, done ? fresh.get(p.name) ?? p.version : 0)}
                  alt=""
                  loading="lazy"
                  decoding="async"
                  draggable={false}
                />
                <span className="num">{waits ? `${i + 1} 고침` : i + 1}</span>
              </button>
            )
          })}
        </nav>
      )}

      {askingAgain && (
        <Modal labelledBy="again-title" onCancel={() => setAskingAgain(false)}>
          <h2 id="again-title">{index + 1}쪽을 다시 번역할까요?</h2>
          <p>
            <Prose>다른 쪽은 그대로 둡니다. 새 번역이 다 올 때까지 지금 번역본도 그대로 보입니다. 마음에 들지 않으면 다시 번역하기 전으로 되돌릴 수 있습니다.</Prose>
          </p>
          <div className="page-modes">
            {PAGE_MODES.map((how, i) => (
              <button key={how.id} className="btn" autoFocus={i === 0} onClick={() => retranslate(how.id)}>
                <b>{how.label}</b>
                <span>
                  <Prose>{how.note}</Prose>
                </span>
              </button>
            ))}
          </div>
          <div className="row">
            <button className="btn" onClick={() => setAskingAgain(false)}>
              취소
            </button>
          </div>
        </Modal>
      )}
      {leave && locked && (
        <ConfirmDialog
          title="고친 대사를 버리고 넘어갈까요?"
          body={`${LOCKED} 넘어가면 아직 저장하지 않은 대사 ${Math.max(1, unsaved)}개가 사라집니다.`}
          confirmLabel="버리고 넘어가기"
          danger
          onCancel={() => setLeave(null)}
          onConfirm={dropAndLeave}
        />
      )}
      {leave && !locked && (
        <ConfirmDialog
          title={`고친 대사를 저장하고 ${leave.stays ? '계속할까요' : '넘어갈까요'}?`}
          body={
            `아직 저장하지 않은 대사가 ${Math.max(1, unsaved)}개 있습니다. ` +
            (unansweredCount
              ? `저장해도 번역하지 못한 대사 ${unansweredCount}개가 남아 이 쪽은 아직 완성되지 않습니다.`
              : leave.stays
                ? `저장하면 이 쪽을 먼저 ${rewrite}.`
                : `저장하면 이 쪽은 넘어간 뒤에 이어서 ${rewrite}.`)
          }
          confirmLabel={leave.stays ? '저장하고 계속하기' : '저장하고 넘어가기'}
          other={{
            label: leave.stays ? '버리고 계속하기' : '버리고 넘어가기',
            run: dropAndLeave,
          }}
          onCancel={() => setLeave(null)}
          onConfirm={async () => {
            const action = leave.run
            setLeave(null)
            if (!(await saveAndRender())) return // 저장하지 못했으면 까닭을 알리고 이 쪽에 남는다
            unsavedRef.current = 0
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

const DRAWN_MIN = 8 // 그린 자리로 치는 가장 짧은 변 (화면 px) — 이보다 작으면 잘못 누른 것

/** 쪽 위를 덮고 빠진 대사의 자리를 끌어서 그리게 한다. 글쇠로는 Enter로 상자를 놓고, 화살표로 옮기고 Shift+화살표로 크기를
 * 바꾼 뒤 다시 Enter로 정한다. */
function DrawLayer({ size, onDone }: { size: [number, number]; onDone: (box: Line['box']) => void }) {
  const ref = useRef<HTMLDivElement>(null)
  const from = useRef<{ x: number; y: number } | null>(null)
  const [box, setBox] = useState<Line['box'] | null>(null)
  const [width, height] = size
  useEffect(() => ref.current?.focus({ preventScroll: true }), [])
  const at = (e: ReactPointerEvent) => {
    const frame = ref.current!.getBoundingClientRect()
    return {
      x: Math.min(Math.max((e.clientX - frame.left) / frame.width, 0), 1) * width,
      y: Math.min(Math.max((e.clientY - frame.top) / frame.height, 0), 1) * height,
    }
  }
  const finish = (drawn: Line['box']) => onDone(drawn.map(Math.round) as Line['box'])
  const onKeyDown = (e: ReactKeyboardEvent) => {
    if (isComposing(e.nativeEvent) || e.altKey || e.ctrlKey || e.metaKey) return
    const step = width / 100
    const by = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[e.key]
    if ((e.key === 'Enter' || by) && !box) setBox([width * 0.4, height * 0.45, width * 0.6, height * 0.55])
    else if (e.key === 'Enter' && box) finish(box)
    else if (by && box) {
      const [x1, y1, x2, y2] = box
      const [dx, dy] = by
      if (e.shiftKey) setBox([x1, y1, Math.min(Math.max(x2 + dx, x1 + step * 2), width), Math.min(Math.max(y2 + dy, y1 + step * 2), height)])
      else {
        const mx = Math.min(Math.max(dx, -x1), width - x2)
        const my = Math.min(Math.max(dy, -y1), height - y2)
        setBox([x1 + mx, y1 + my, x2 + mx, y2 + my])
      }
    } else return
    e.preventDefault()
    e.nativeEvent.stopPropagation()
  }
  return (
    <div
      ref={ref}
      className="draw-layer"
      tabIndex={0}
      role="group"
      aria-label="빠진 대사의 자리 그리기 — 끌어서 그리거나, Enter로 상자를 놓고 화살표로 옮기고 Shift+화살표로 크기를 바꾼 뒤 Enter"
      onKeyDown={onKeyDown}
      onPointerDown={(e) => {
        e.stopPropagation() // 확대한 쪽을 끌어 옮기지 않게
        if (e.button !== 0) return
        e.currentTarget.setPointerCapture(e.pointerId)
        from.current = at(e)
        setBox(null)
      }}
      onPointerMove={(e) => {
        const start = from.current
        if (!start) return
        const { x, y } = at(e)
        setBox([Math.min(start.x, x), Math.min(start.y, y), Math.max(start.x, x), Math.max(start.y, y)])
      }}
      onPointerUp={(e) => {
        if (!from.current) return
        from.current = null
        const scale = e.currentTarget.getBoundingClientRect().width / width
        if (box && Math.min(box[2] - box[0], box[3] - box[1]) * scale >= DRAWN_MIN) finish(box)
        else setBox(null)
      }}
      onPointerCancel={() => {
        from.current = null
        setBox(null)
      }}
      onDoubleClick={(e) => e.stopPropagation()}
    >
      {box && <div className="drawn" style={boxStyle(box, size)} />}
    </div>
  )
}

/** 쪽 위 대사 자리 — 고치기 칸을 열면 번호와 점선이 드러난다. badge는 저장하지 않은 고침 ('수정' 또는 번역을 지운 '원문'). */
function Spot(props: {
  line: Line
  number: number
  size: [number, number]
  badge: string | null
  shown: boolean
  active: boolean
  chosen: boolean | null // 여러 대사를 고르는 동안 골랐는지 (고르는 중이 아니면 null)
  offset: [number, number] | null
  onMove?: (offset: [number, number] | null) => void // 있으면 끌거나 화살표 키로 글 자리를 옮긴다
  onOpen: () => void
}) {
  const { line, number, size, badge, shown, active, chosen, offset, onMove, onOpen } = props
  const drag = useRef<{ x: number; y: number; from: [number, number]; moved: boolean } | null>(null)
  const [dx, dy] = offset ?? [0, 0]
  // 글 상자가 쪽 밖으로 나가지 않게 막고, 제자리면 null
  const within = (x: number, y: number): [number, number] | null => {
    const nx = Math.round(Math.min(Math.max(x, -line.box[0]), size[0] - line.box[2]))
    const ny = Math.round(Math.min(Math.max(y, -line.box[1]), size[1] - line.box[3]))
    return nx || ny ? [nx, ny] : null
  }
  const where = placeName(line)
  const label = line.erase ? '글자만 지우는 자리' : line.status === 'translated' ? line.translation : `번역하지 않은 글자: ${line.original}`
  const classes = ['spot', line.status, badge && 'edited', (active || chosen) && 'active', shown && 'shown', onMove && 'movable']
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
      aria-pressed={chosen ?? undefined}
      aria-label={
        onMove
          ? `${number}번 ${where} — 끌거나 화살표 키로 글 자리를 옮깁니다`
          : `${number}번 ${where} ${chosen === null ? '고치기' : '고르기'} — ${label}`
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

/** 가로로 쓰는 글의 상자와 좌우 손잡이 — 끌거나 화살표 키로 폭을 바꾼다. 글의 가운데는 그대로 둔다. */
function WidthFrame(props: { box: Line['box']; size: [number, number]; range: [number, number]; onWidth: (width: number) => void }) {
  const { box, size, range, onWidth } = props
  const width = Math.round(box[2] - box[0])
  const middle = (box[0] + box[2]) / 2
  const widest = Math.max(Math.min(range[1], Math.floor(2 * Math.min(middle, size[0] - middle))), width) // 쪽 밖으로 넓히지 않는다
  const set = (value: number) => onWidth(Math.round(Math.min(Math.max(value, range[0]), widest)))
  const drag = useRef<{ x: number; from: number } | null>(null)
  const pointer = (side: 1 | -1) => ({
    onPointerDown: (e: ReactPointerEvent<HTMLElement>) => {
      e.stopPropagation()
      if (e.button !== 0) return
      e.currentTarget.setPointerCapture(e.pointerId)
      drag.current = { x: e.clientX, from: width }
    },
    onPointerMove: (e: ReactPointerEvent<HTMLElement>) => {
      const start = drag.current
      const page = e.currentTarget.closest('.spots')
      if (!start || !page) return
      if (!(e.buttons & 1)) drag.current = null
      else if (e.clientX !== start.x) set(start.from + (2 * side * (e.clientX - start.x) * size[0]) / page.getBoundingClientRect().width)
    },
    onPointerUp: () => (drag.current = null),
    onPointerCancel: () => (drag.current = null),
  })
  return (
    <div className="width-frame" style={boxStyle(box, size)}>
      <span className="width-grip left" aria-hidden="true" {...pointer(-1)} />
      <span
        className="width-grip right"
        role="slider"
        tabIndex={0}
        aria-label="글 상자 폭 — 좌우 화살표 키로 바꿉니다"
        aria-valuemin={range[0]}
        aria-valuemax={widest}
        aria-valuenow={width}
        aria-valuetext={`${width}px`}
        onKeyDown={(e) => {
          if (isComposing(e.nativeEvent) || e.altKey || e.ctrlKey || e.metaKey) return
          const step = e.shiftKey ? 20 : 2
          const to = {
            ArrowLeft: width - step, ArrowDown: width - step, ArrowRight: width + step, ArrowUp: width + step,
            PageDown: width - 50, PageUp: width + 50, Home: range[0], End: widest, ' ': width,
          }[e.key]
          if (to === undefined) return
          e.preventDefault()
          e.stopPropagation()
          e.nativeEvent.stopPropagation() // 쪽을 넘기지 않게
          set(to)
        }}
        {...pointer(1)}
      />
    </div>
  )
}

const placeName = (line: Line) => (line.added ? (line.erase ? '직접 그린 자리' : '직접 넣은 대사') : line.kind === 'bubble' ? '말풍선' : '말풍선 밖 글자')

/** 대사 목록의 한 줄 — 번호, 자리, 원문, 지금 번역(고친 것이 있으면 그 글). */
function LineItem(props: {
  line: Line
  number: number
  edit?: LineEdit
  badge: string | null
  disabled: boolean
  chosen: boolean | null // 여러 대사를 고르는 동안 골랐는지 (고르는 중이 아니면 null)
  onOpen: () => void
}) {
  const { line, number, edit, badge, disabled, chosen, onOpen } = props
  const next = outcome(line, edit)
  const text = next === 'write' ? (edit?.translation ?? line.translation).trim() : ''
  return (
    <button
      className="line-item"
      data-line={line.id}
      onClick={onOpen}
      disabled={disabled}
      role={chosen === null ? undefined : 'checkbox'}
      aria-checked={chosen ?? undefined}
    >
      {chosen !== null && <span className="line-pick">{chosen && <CheckIcon size={14} />}</span>}
      <span className="line-no num">{number}</span>
      <span className="line-body">
        <span className="line-meta">
          {placeName(line)}
          {line.status !== 'translated' && <em className="line-state">{line.erase ? '글자만 지움' : (STATUS_TEXT[line.status] ?? '')}</em>}
          {badge && <em className="line-badge">{badge}</em>}
        </span>
        {line.original && (
          <span className="line-original" lang="ja">
            {line.original}
          </span>
        )}
        <span className={`line-text${text ? '' : ' empty'}`}>
          {text ||
            (next === 'erase'
              ? '번역 없이 글자만 지웁니다'
              : line.added
                ? '저장하면 뺍니다'
                : next === 'unanswered'
                  ? '눌러서 번역을 직접 입력하세요'
                  : '원문 그대로 둡니다')}
        </span>
      </span>
    </button>
  )
}

/** 저장하기 전 고침을 쪽 위에 대략 보여 준다 — 번역을 지우면 그 자리의 원본 그림, 글자만 지우면 흰 칸, 고친 글은 흰 바탕 위 글.
 * 글꼴·줄바꿈은 실제 식자와 다를 수 있고, 글자 크기는 정한 크기(없으면 지난번 그린 크기)를 쪽 폭에 맞춰 줄인다. */
function Preview({ line, edit, size, original }: { line: Line; edit: LineEdit; size: [number, number]; original: string }) {
  const text = edit.translation ?? line.translation
  const [w, h] = size
  const next = outcome(line, edit)
  if (next === 'erase')
    return (
      <>
        {[line.box, line.drawn_box].map((box, i) => box && <div key={i} className="preview-cover" style={boxStyle(box, size)} />)}
      </>
    )
  if (next !== 'write') {
    const [x1, y1, x2, y2] = line.box
    const clip = `inset(${(y1 / h) * 100}% ${100 - (x2 / w) * 100}% ${100 - (y2 / h) * 100}% ${(x1 / w) * 100}%)`
    return <img className="preview-original" src={original} alt="" style={{ clipPath: clip }} draggable={false} />
  }
  const offset = 'offset' in edit ? (edit.offset ?? null) : line.offset
  const column = isColumn(line, edit.direction ?? line.direction)
  const width = column ? null : edit.width !== undefined ? edit.width : line.width
  const color = edit.color ?? line.color
  const rim = edit.rim ?? line.rim
  // 말풍선은 테두리가 보이게 상자 안쪽에만 깐다. 폭을 정한 글은 그 폭 그대로 쓰고, 지금 글자가 있는 자리만 가린다
  const inside = ([left, top, right, bottom]: Line['box']): Line['box'] => {
    const inset = line.kind === 'bubble' ? 0.12 : 0
    return [left + (right - left) * inset, top + (bottom - top) * inset, right - (right - left) * inset, bottom - (bottom - top) * inset]
  }
  const area = width ? textBox(line, offset, width) : shifted(line.box, offset)
  const [x1, y1, x2, y2] = area
  const box = width ? area : inside(area)
  const chosen = edit.size !== undefined ? edit.size : line.size // null = 자동
  // 새 대사는 원문에서 잰 크기가 없다 — 번역이 그 자리에 들어가는 크기로 어림한다
  const usual = chosen ?? line.size_drawn ?? (line.size_source || 0.65 * Math.min(Math.sqrt(((x2 - x1) * (y2 - y1)) / (1.3 * text.replace(/\s/g, '').length)), x2 - x1, y2 - y1))
  // 세로는 한 줄로 쓰므로 높이에 들어갈 때까지 줄인다
  const longest = Math.max(...text.split('\n').map((row) => row.length))
  const px = column && !chosen ? Math.max(Math.min(usual, (y2 - y1) / longest), Math.min(usual, SMALLEST)) : usual
  const slant = edit.slant !== undefined ? edit.slant : line.slant
  // 밝은 글자는 자동으로 어두운 테두리를 두른다 — 테두리를 없앴으면 어두운 바탕을 깔아 보이게 한다
  const light = !!color && isLight(color)
  const ground = light && rim === 'none' ? 'rgba(20, 20, 20, 0.92)' : undefined
  const stroke = rim === 'none' ? '0' : rim ? `0.16em ${rim}` : light ? '0.16em #141414' : undefined
  return (
    <>
      {width && <div className="preview-cover" style={{ ...boxStyle(inside(line.box), size), backgroundColor: ground }} />}
      <div
        className={`preview-text${column ? ' column' : ''}${width ? ' fixed' : ''}`}
        style={{
          ...boxStyle(box, size),
          fontSize: `${(px / w) * 100}cqw`,
          fontStyle: slant ? 'italic' : undefined,
          color: color || undefined,
          backgroundColor: width ? undefined : ground,
          WebkitTextStroke: stroke,
        }}
      >
        <span>{text}</span>
      </div>
    </>
  )
}

const DIRECTIONS: { id: Direction; label: string }[] = [
  { id: '', label: '자동' },
  { id: 'horizontal', label: '가로' },
  { id: 'vertical', label: '세로' },
]
const BLACK = '#000000'
const WHITE = '#ffffff'

/** 색 고르기 — 자동, 검정, 흰색은 한 번에, 다른 색은 색 판에서. clearable이면 '없음'도 고른다. drawn은 지난번에 쓴 색. */
function ColorField(props: { label: string; name: string; value: string; drawn: string; clearable?: boolean; onChange: (value: string) => void }) {
  const { label, name, value, drawn, clearable, onChange } = props
  const choices = [
    { id: '', label: '자동' },
    ...(clearable ? [{ id: 'none', label: '없음' }] : []),
    { id: BLACK, label: '검정' },
    { id: WHITE, label: '흰색' },
  ]
  const custom = !choices.some((choice) => choice.id === value)
  const shade = [value, drawn].find((color) => color.startsWith('#')) ?? BLACK
  return (
    <div className="le-slant wide">
      <span id={`${name}-label`}>{label}</span>
      <div className="le-colors">
        <div className="le-seg" role="radiogroup" aria-labelledby={`${name}-label`} onKeyDown={onRadioKey}>
          {choices.map((choice) => (
            <button key={choice.id} type="button" role="radio" aria-checked={value === choice.id} onClick={() => onChange(choice.id)}>
              {choice.label}
            </button>
          ))}
        </div>
        <label className={custom ? 'le-swatch on' : 'le-swatch'}>
          <input type="color" name={name} value={shade} aria-label={`${label} 직접 고르기`} onChange={(e) => onChange(e.target.value)} />
          <span aria-hidden="true">{custom ? value : '다른 색…'}</span>
        </label>
      </div>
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
  onStep: (by: 1 | -1) => void // 적던 것을 확인하고 앞뒤 대사로
  onRedraw?: () => void // 아직 저장하지 않은 새 대사의 자리를 다시 그린다
  onDelete: () => void
  onAddTerm: (entry: TermEntry) => Promise<string | null>
}) {
  const { bookId, line, number, page, draft, error, movable, otherEdits, onDraft, onCancel, onCommit, onStep, onRedraw, onDelete, onAddTerm } = props
  const textRef = useRef<HTMLTextAreaElement>(null)
  const originalRef = useRef<HTMLParagraphElement>(null)
  const eraseRef = useRef<HTMLInputElement>(null)
  // 원문에서 드래그해 고른 글자, 사전에 넣는 칸을 연 원문 (null = 대사 고치기)
  const [picked, setPicked] = useState('')
  const [adding, setAdding] = useState<string | null>(null)

  // 다른 대사를 열 때마다, 사전 칸을 닫을 때 번역 칸으로 — 글자만 지우는 자리면 번역 칸이 잠겨 있어 체크 칸으로
  useEffect(() => {
    const text = textRef.current
    if (adding !== null || !text) return
    if (text.disabled) {
      eraseRef.current?.focus()
      return
    }
    text.focus()
    text.setSelectionRange(text.value.length, text.value.length) // 이어서 고치기 쉽게 글 끝에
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
  const waiting = UNANSWERED.includes(line.status)
  const styleName = (id: string) => page.styles.find((s) => s.id === id)?.label ?? id
  const lookStyle = draft.style || line.style_auto
  const weightFixed = lookStyle === 'narration' // 해설 글씨는 굵기를 따로 고르지 않는다
  const weightAuto = page.weights.find((w) => lookStyle === 'standard' && w.id === line.weight_auto)?.label
  const column = isColumn(line, draft.direction)
  // 폭을 정하지 않고 쓴 가로 글만 자동으로 쓴 폭을 안다
  const widthDrawn = line.width === null && line.direction_drawn === 'horizontal' && line.drawn_box ? line.drawn_box[2] - line.drawn_box[0] : 0
  // 글꼴을 자동으로 두면 쓰는 글꼴 — 지금 고른 글씨체와 굵기를 따른다 (대사의 굵기를 모르면 이름을 적지 않는다)
  const autoFont = page.style_fonts[lookStyle === 'standard' ? draft.weight || line.weight_auto : lookStyle]
  const allAuto =
    (line.added || !draft.erase) && !draft.font && !draft.size && !draft.style && !draft.weight && draft.slant === 'auto' && !draft.angle &&
    !draft.offset && !draft.direction && !draft.width && !draft.color && !draft.rim && line.translation_auto == null
  const resetToAuto = () =>
    onDraft({
      font: '',
      size: '',
      style: '',
      weight: '',
      slant: 'auto',
      angle: '',
      offset: null,
      direction: '',
      width: '',
      color: '',
      rim: '',
      ...(line.added ? {} : { erase: false }),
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
    } else if (e.altKey && (e.key === 'ArrowDown' || e.key === 'ArrowUp') && !(e.target instanceof HTMLSelectElement)) {
      e.preventDefault()
      onStep(e.key === 'ArrowDown' ? 1 : -1)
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
          <b>{placeName({ ...line, erase: draft.erase })}</b>
          {line.score != null && <span className="le-score num">탐지 점수 {line.score.toFixed(2)}</span>}
          <span className="le-steps">
            <button type="button" className="btn small ghost icon" aria-label="이전 대사" title="이전 대사 (Alt+↑)" onClick={() => onStep(-1)}>
              <ChevronLeft size={16} />
            </button>
            <button type="button" className="btn small ghost icon" aria-label="다음 대사" title="다음 대사 (Alt+↓)" onClick={() => onStep(1)}>
              <ChevronRight size={16} />
            </button>
          </span>
        </div>
        {line.note && <span className="le-note">{line.note}</span>}
      </div>
      {!line.added && (<div className="le-field">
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
      </div>)}
      <div className="le-field">
        <label className="le-label" htmlFor="line-text">
          번역
        </label>
        <textarea
          ref={textRef}
          id="line-text"
          name="line-text"
          rows={3}
          value={draft.erase ? '' : draft.translation}
          disabled={draft.erase}
          onChange={(e) => onDraft({ translation: e.target.value })}
          placeholder={
            draft.erase
              ? '글자만 지우고 번역은 쓰지 않습니다'
              : line.added
                ? '이 자리에 쓸 번역을 입력하세요…'
                : waiting
                  ? '번역을 받지 못했습니다. 직접 입력하세요…'
                  : excluded
                    ? '번역을 입력하면 이 글자도 지우고 한국어로 씁니다…'
                    : '비워 두면 원문을 그대로 둡니다…'
          }
          aria-describedby="line-text-hint"
        />
        <span className="le-hint" id="line-text-hint">
          {draft.erase
            ? '이 자리의 글자를 지우고 그림만 남깁니다.'
            : 'Enter나 Shift+Enter로 줄을 나누면 나눈 그대로 씁니다. 나누지 않으면 자동으로 나눕니다.'}
        </span>
        <label className="le-check">
          <input
            type="checkbox"
            name="line-erase"
            ref={eraseRef}
            checked={draft.erase}
            onChange={(e) =>
              onDraft(
                e.target.checked || draft.translation.trim()
                  ? { erase: e.target.checked }
                  : { erase: false, translation: line.erased || line.translation_auto || '' }, // 지우기 전의 번역을 돌려놓는다
              )
            }
          />
          번역 없이 글자만 지우기
        </label>
      </div>
      <section className="le-look" aria-labelledby="line-look-label" hidden={draft.erase}>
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
              placeholder={`자동 ${line.size_drawn ?? (line.size_source || '')}`}
              autoComplete="off"
            />
          </label>
          <div className="le-slant">
            <span id="line-slant-label">기울여 쓰기</span>
            <div className="le-seg" role="radiogroup" aria-labelledby="line-slant-label" onKeyDown={onRadioKey}>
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
          <div className="le-slant">
            <span id="line-direction-label">
              쓰는 방향{line.direction_drawn && ` (지금 ${line.direction_drawn === 'vertical' ? '세로' : '가로'})`}
            </span>
            <div className="le-seg" role="radiogroup" aria-labelledby="line-direction-label" onKeyDown={onRadioKey}>
              {DIRECTIONS.map(({ id, label }) => (
                <button key={id} type="button" role="radio" aria-checked={draft.direction === id} onClick={() => onDraft({ direction: id })}>
                  {label}
                </button>
              ))}
            </div>
          </div>
          <label>
            글 상자 폭 (px)
            <input
              name="line-width"
              inputMode="numeric"
              value={column ? '' : draft.width}
              disabled={column}
              onChange={(e) => onDraft({ width: e.target.value })}
              placeholder={column ? '가로로 쓸 때만' : widthDrawn ? `자동 ${widthDrawn}` : '자동'}
              autoComplete="off"
            />
          </label>
          <ColorField label="글자색" name="line-color" value={draft.color} drawn={line.color_drawn} onChange={(color) => onDraft({ color })} />
          <ColorField label="테두리색" name="line-rim" value={draft.rim} drawn={line.rim_drawn} clearable onChange={(rim) => onDraft({ rim })} />
        </div>
        {column && (
          <p className="le-hint le-column">
            <Prose>세로는 한 줄로 쓰므로 긴 대사는 글자가 작아집니다. 번역의 줄을 나누면 나눈 줄마다 한 줄씩 오른쪽부터 씁니다.</Prose>
          </p>
        )}
      </section>
      <p className="le-hint le-move" hidden={draft.erase && !onRedraw}>
        {draft.erase
          ? '지울 글자가 상자 밖으로 나가 있으면 자리를 다시 그리세요.'
          : draft.offset
            ? `글 자리를 옮겼습니다 (가로 ${draft.offset[0]}, 세로 ${draft.offset[1]}).`
            : excluded
              ? '번역을 넣어 저장하면 글 자리도 옮길 수 있습니다.'
              : movable
                ? `쪽 위의 파란 상자를 끌면 글 자리를 옮깁니다.${column ? '' : ' 좌우 손잡이를 끌면 글 상자 폭을 바꿉니다.'} 화살표 키로도 됩니다.`
                : '글 자리는 ‘번역’이나 ‘나란히’ 보기에서 옮길 수 있습니다.'}
        {draft.offset && !draft.erase && (
          <button type="button" className="le-link" onClick={() => onDraft({ offset: null })}>
            제자리로
          </button>
        )}
        {onRedraw && (
          <button type="button" className="le-link" onClick={onRedraw}>
            원문 자리 다시 그리기
          </button>
        )}
      </p>
      {error && (
        <p className="le-error" role="alert">
          {error}
        </p>
      )}
      <div className="le-foot">
        {(!excluded || waiting || line.erase) && (
          <button className="btn small ghost le-delete" onClick={onDelete} title="번역을 지우고, 다시 쓸 때 이 자리를 원문 그림 그대로 둡니다">
            {line.added ? '넣은 대사 빼기' : '원문으로 두기'}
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
      if (!saving) onCancel()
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
        <button type="button" className="btn small ghost" onClick={onCancel} disabled={saving}>
          취소
        </button>
        <button type="submit" className="btn small primary" disabled={!key || !word || saving}>
          {saving ? '추가하는 중…' : '사전에 추가'}
        </button>
      </div>
    </form>
  )
}
