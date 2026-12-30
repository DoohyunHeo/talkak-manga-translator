import { useCallback, useEffect, useRef, useState, type KeyboardEvent as ReactKeyboardEvent, type RefObject } from 'react'
import type { Work } from './api'

// 창 제목 = [작업 진행] + 지금 화면 + 이름 — 다른 창을 보고 있어도 탭·작업 표시줄에서 진행이 보이게
let titleBase = ''
let titleProgress = ''
const renderTitle = () => {
  document.title = `${titleProgress}${titleBase ? `${titleBase} — ` : ''}TALKAK`
}

/** 창 제목을 지금 화면에 맞추고, 화면이 닫히면 앞 제목으로 돌려놓는다. null이면 정하지 않는다 — 위에 뜬 화면이 제목을 정하는 동안. */
export function useDocumentTitle(title: string | null) {
  useEffect(() => {
    if (title === null) return
    const previous = titleBase
    titleBase = title
    renderTitle()
    return () => {
      titleBase = previous
      renderTitle()
    }
  }, [title])
}

/** 창 제목 앞에 작업 진행을 붙인다 (빈 글자면 뗀다). */
export function setTitleProgress(prefix: string) {
  titleProgress = prefix
  renderTitle()
}

const FOCUSABLE = 'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'

const focusable = (root: ParentNode, selector = FOCUSABLE) =>
  Array.from(root.querySelectorAll<HTMLElement>(selector)).filter((el) => el.offsetParent !== null)

/** 창(대화 상자)이 열려 있는 동안 Tab 초점을 그 안에 가두고, 닫히면 연 자리로 돌려놓는다. 창 위에 뜬 알림의 단추는
 *  창의 마지막 단추 다음에 이어 간다. */
export function useFocusTrap(ref: RefObject<HTMLElement | null>, active = true) {
  // 닫힐 때만 연 자리로 돌려놓는다 (안에서 확인 창이 잠시 초점을 가져가도 그대로). 연 자리는 안의 단추가 초점을 받기 전에 적어 둔다
  const [opener] = useState(() => document.activeElement as HTMLElement | null)
  useEffect(
    () => () => {
      if (opener && document.contains(opener)) opener.focus()
    },
    [opener],
  )
  useEffect(() => {
    if (!active) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Tab' || !ref.current) return
      const inside = focusable(ref.current)
      const items = [...inside, ...focusable(document, '.toasts button')]
      if (!items.length) return
      const at = items.indexOf(document.activeElement as HTMLElement)
      if (at < 0) {
        if (ref.current.contains(document.activeElement)) return
        e.preventDefault()
        items[0].focus()
        return
      }
      const next = (at + (e.shiftKey ? -1 : 1) + items.length) % items.length
      const wrapped = Math.abs(next - at) !== 1
      if (!wrapped && at < inside.length === next < inside.length) return // 창 안에서는 브라우저가 옮긴다
      e.preventDefault()
      items[next].focus()
    }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [ref, active])
}

/** 하나만 고르는 단추 묶음(role="radiogroup")에서 화살표 키로 다음·앞 단추를 고른다. 읽는 화면의 머리와 쪽 띠에서는 Tab으로 옮겨
 * 왔을 때만 — 마우스로 누른 뒤의 화살표 키는 그대로 쪽을 넘긴다. */
export function onRadioKey(e: ReactKeyboardEvent<HTMLElement>) {
  const by = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key]
  if (!by || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return
  if (e.currentTarget.closest('.reader:not([data-tabbed])') && !e.currentTarget.closest('.reader-panel')) return
  const radios = Array.from(e.currentTarget.querySelectorAll<HTMLElement>('[role="radio"]:not([disabled])'))
  const at = radios.indexOf(e.target as HTMLElement)
  if (at < 0) return
  e.preventDefault()
  const next = radios[(at + by + radios.length) % radios.length]
  next.focus()
  next.click()
}

// 화면이 저장하지 않은 것을 들고 있을 때 주소가 바뀌는 것(뒤로 가기 등)을 막는 문지기 — 가려는 주소를 받아 지나가도
// 되면 true. 막으면 화면은 그대로 두고 주소만 되돌린다
type Gatekeeper = (target: string) => boolean
let gatekeeper: Gatekeeper | null = null

/** 이 화면이 열려 있는 동안 주소가 바뀌려 할 때마다 물어볼 함수를 건다 — 늘 같은 함수를 넘긴다. */
export function useNavigationGuard(ask: Gatekeeper) {
  useEffect(() => {
    gatekeeper = ask
    return () => {
      if (gatekeeper === ask) gatekeeper = null
    }
  }, [ask])
}

/** 주소창의 #/… 경로 — 뒤로 가기·새로 고침에도 같은 화면이 열린다. */
export function useRoute(): string[] {
  const [hash, setHash] = useState(window.location.hash)
  useEffect(() => {
    let shown = window.location.hash // 지금 그려 둔 화면의 주소
    const onChange = () => {
      const next = window.location.hash
      if (next === shown) return
      // 문지기에게는 늘 #으로 시작하는 주소를 준다 — 그 주소로 옮겨 가도 화면을 새로 읽지 않게
      if (gatekeeper && !gatekeeper(next || '#/')) {
        window.history.pushState(null, '', shown || '#/')
        return
      }
      shown = next
      setHash(next)
    }
    window.addEventListener('hashchange', onChange)
    return () => window.removeEventListener('hashchange', onChange)
  }, [])
  try {
    return hash.replace(/^#\/?/, '').split('/').filter(Boolean).map(decodeURIComponent)
  } catch (error) {
    if (!(error instanceof URIError)) throw error
    return []
  }
}

export const go = (path: string) => {
  window.location.hash = `#/${path}`
}

/** 주소만 바꾸고 뒤로 가기 기록은 늘리지 않는다 — 쪽 넘기기처럼 같은 화면 안에서 옮겨 갈 때. */
export const replaceRoute = (path: string) => {
  window.location.replace(`#/${path}`)
}

const CATCH_UP_TIMEOUT = 3000
const NO_WORK: Work = { job: null, queue: [], paused: '', skipped: [], page_results: [], revision: 0 }

/** 서버가 흘려보내는 작업과 대기열 상태 (SSE). 끊기면 브라우저가 알아서 다시 잇는다.
 * receive는 다른 요청의 답으로 받은 상태를 바로 보이고, catchUp은 서버가 알려 준 번호(revision)까지 상태를 받을 때까지 기다린다. */
export function useWork() {
  const [work, setWork] = useState(NO_WORK)
  const [connected, setConnected] = useState(true)
  const received = useRef(0)
  const waiting = useRef(new Set<{ revision: number; resolve: () => void }>())
  const show = useCallback((state: Work) => {
    received.current = state.revision
    setWork({ ...state, job: state.job && { ...state.job, received_at: Date.now() } })
    for (const entry of [...waiting.current]) {
      if (entry.revision <= state.revision && waiting.current.delete(entry)) entry.resolve()
    }
  }, [])
  const receive = useCallback((state: Work) => {
    if (state.revision >= received.current) show(state) // 그사이 더 새 상태가 왔으면 그대로 둔다
  }, [show])
  const catchUp = useCallback((revision: number) => {
    if (received.current >= revision) return Promise.resolve()
    return new Promise<void>((resolve) => {
      const entry = { revision, resolve }
      waiting.current.add(entry)
      // 연결이 끊겨 상태가 오지 않아도 화면을 붙잡아 두지 않는다
      window.setTimeout(() => waiting.current.delete(entry) && resolve(), CATCH_UP_TIMEOUT)
    })
  }, [])
  useEffect(() => {
    const source = new EventSource('/api/job/events')
    source.onopen = () => setConnected(true)
    source.onerror = () => setConnected(false)
    source.onmessage = (event) => {
      setConnected(true)
      show(JSON.parse(event.data))
    }
    return () => source.close()
  }, [show])
  return { work, connected, receive, catchUp }
}

/** 1초마다 바뀌는 지금 시각 — 새 알림 사이에도 걸린 시간을 올리려고. */
export function useNow(active: boolean): number {
  const [now, setNow] = useState(Date.now())
  useEffect(() => {
    if (!active) return
    const timer = window.setInterval(() => setNow(Date.now()), 1000)
    return () => window.clearInterval(timer)
  }, [active])
  return now
}

/** 걸린·남은 시간을 말로. 10분 안쪽은 초까지 — 기다리는 동안 숫자가 멈춰 보이지 않게. */
export function formatDuration(seconds: number): string {
  const total = Math.max(1, Math.round(seconds))
  if (total < 60) return `${total}초`
  if (total < 600) {
    const rest = total % 60
    return `${Math.floor(total / 60)}분${rest ? ` ${rest}초` : ''}`
  }
  const minutes = Math.round(total / 60)
  if (minutes < 60) return `${minutes}분`
  return `${Math.floor(minutes / 60)}시간 ${minutes % 60}분`
}
