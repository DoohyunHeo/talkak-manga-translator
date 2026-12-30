import { useCallback, useEffect, useLayoutEffect, useRef, useState, type PointerEvent as ReactPointerEvent, type MouseEvent as ReactMouseEvent, type RefObject } from 'react'

/** 쪽을 보이는 크기 — 쪽 전체가 보이게, 폭에 맞춤, 높이에 맞춤, 또는 원래 그림 크기의 몇 배인지. */
export type Zoom = 'page' | 'width' | 'height' | number

const ZOOM_KEY = 'reader.zoom'
const STEP = 1.25 // 한 번에 키우고 줄이는 배율
const MAX_SCALE = 4
const PAGES_GAP = 16 // 나란히 놓은 두 쪽 사이 (.pages의 gap)
const SCREENFUL = 0.85 // 한 화면 내릴 때 앞 화면이 조금 남게
const DRAG_SLOP = 4 // 이만큼(px) 움직이기 전에는 끌기로 보지 않는다

function loadZoom(): Zoom {
  try {
    const saved = localStorage.getItem(ZOOM_KEY)
    if (saved === 'width' || saved === 'height') return saved
    return saved === '1' ? 1 : 'page'
  } catch {
    return 'page'
  }
}

/** 고른 맞춤은 다음에도 쓴다 — 손으로 키운 배율은 이번에 연 동안만. */
function rememberZoom(zoom: Zoom) {
  try {
    localStorage.setItem(ZOOM_KEY, String(zoom))
  } catch {
    // 저장하지 못해도 이번에 연 동안은 그대로 보인다
  }
}

/** 화면의 한 점과, 그 점 아래 있던 쪽 그림 속 자리 (틀의 몇 번째, 폭·높이의 몇 할) — 크기를 바꾼 뒤에도 같은 자리에 둔다. */
type Anchor = { x: number; y: number; frame: number; fx: number; fy: number }

/** 쪽 그림의 크기와 이동. stage는 넘치면 안에서 움직이는 자리(.stage-view)이고 그 안의 쪽 틀은 .frame이다.
 * 크기는 틀의 폭만 바꾼다 — 틀 안의 대사 자리와 미리 보기는 모두 틀의 몇 할로 놓여 저절로 따라온다.
 * width는 원래 그림의 폭(px), ratio는 가로세로 비, name은 지금 쪽 — 쪽이 바뀌면 크기는 그대로 두고 처음 읽을 자리(오른쪽
 * 위)로 간다. */
export function useZoom(stage: RefObject<HTMLDivElement | null>, name: string, width: number, ratio: number) {
  const [zoom, setZoom] = useState<Zoom>(loadZoom)
  const [shown, setShown] = useState(0) // 쪽 틀이 지금 보이는 폭 (px)
  const [movable, setMovable] = useState(false) // 쪽이 화면보다 커서 끌어 옮길 수 있는지
  const anchor = useRef<Anchor | null>(null)
  const target = useRef<number | null>(null) // 아직 화면에 그리지 않은 새 배율 — 휠이 빠르게 이어질 때 여기서부터 셈한다

  const measure = useCallback(() => {
    const view = stage.current
    if (!view) return
    setShown(view.querySelector('.frame')?.getBoundingClientRect().width ?? 0)
    setMovable(view.scrollWidth > view.clientWidth + 1 || view.scrollHeight > view.clientHeight + 1)
  }, [stage])

  useEffect(() => {
    const view = stage.current
    const pages = view?.firstElementChild
    if (!view || !pages) return
    const observer = new ResizeObserver(measure)
    observer.observe(view)
    observer.observe(pages)
    return () => observer.disconnect()
  }, [stage, measure])

  useLayoutEffect(() => {
    const view = stage.current
    const from = anchor.current
    anchor.current = null
    target.current = null
    measure()
    const frame = from && view?.querySelectorAll('.frame')[from.frame]
    if (!view || !from || !frame) return
    const box = frame.getBoundingClientRect()
    view.scrollLeft += box.left + box.width * from.fx - from.x
    view.scrollTop += box.top + box.height * from.fy - from.y
  }, [stage, zoom, measure])

  const landing = useRef({ name, end: false }) // 지금 쪽을 끝(왼쪽 아래)부터 보이는지
  const endNext = useRef(false)
  useLayoutEffect(() => {
    const view = stage.current
    if (!view) return
    if (landing.current.name !== name) landing.current = { name, end: endNext.current }
    endNext.current = false
    const { end } = landing.current
    view.scrollLeft = end ? 0 : view.scrollWidth
    view.scrollTop = end ? view.scrollHeight : 0
  }, [stage, name, width, ratio]) // 폭과 비는 새 쪽의 그림을 받은 뒤에 바뀐다

  /** 쪽 전체가 보일 때의 폭 (px). */
  const pageWidth = useCallback(() => {
    const view = stage.current
    const frames = view?.querySelectorAll<HTMLElement>('.frame')
    if (!view || !frames?.length) return 0
    const style = getComputedStyle(view)
    const room = view.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight)
    const height = view.clientHeight - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom)
    const beside = frames.length > 1 && frames[0].offsetTop === frames[1].offsetTop
    const box = frames[0].getBoundingClientRect()
    return Math.min(beside ? (room - PAGES_GAP) / 2 : room, height * (box.width / box.height))
  }, [stage])

  /** at은 그대로 둘 화면의 점 — 없으면 보이는 자리의 한가운데. */
  const change = useCallback((next: Zoom, at?: { x: number; y: number }) => {
    const view = stage.current
    if (!view) return
    const room = view.getBoundingClientRect()
    const x = at?.x ?? room.left + view.clientWidth / 2
    const y = at?.y ?? room.top + view.clientHeight / 2
    const boxes = [...view.querySelectorAll('.frame')].map((frame) => frame.getBoundingClientRect())
    const away = (box: DOMRect) => Math.max(box.left - x, x - box.right, 0) + Math.max(box.top - y, y - box.bottom, 0)
    const frame = boxes.reduce((best, box, i) => (away(box) < away(boxes[best]) ? i : best), 0)
    const box = boxes[frame]
    if (box?.width) anchor.current = { x, y, frame, fx: (x - box.left) / box.width, fy: (y - box.top) / box.height }
    target.current = typeof next === 'number' ? next : null
    setZoom(next)
  }, [stage])

  /** 지금 크기에서 by배로 — 줄이다가 쪽 전체가 보이면 거기에 맞춘다. */
  const zoomBy = useCallback((by: number, at?: { x: number; y: number }) => {
    const frame = stage.current?.querySelector('.frame')
    if (!frame || !width) return
    const now = target.current ?? frame.getBoundingClientRect().width / width
    const whole = pageWidth() / width
    const next = Math.min(Math.max(now * by, Math.min(whole, 1)), Math.max(MAX_SCALE, whole * 2))
    if (now > whole * 1.01 && next <= whole * 1.01) change('page', at)
    else if (Math.abs(next - now) > 0.001) change(next, at)
  }, [stage, width, pageWidth, change])

  const choose = useCallback((next: Zoom) => {
    change(next)
    rememberZoom(next)
  }, [change])

  /** 넘친 쪽을 읽는 차례로(1) 또는 거꾸로(-1) 한 화면 옮긴다 — 더 볼 곳이 없으면 false.
   * 위아래로 넘치면 위아래로만, 옆으로만 넘치면(두 쪽을 붙인 그림을 높이에 맞췄을 때) 오른쪽에서 왼쪽으로. */
  const scrollPage = useCallback((direction: 1 | -1) => {
    const view = stage.current
    if (!view) return false
    const down = view.scrollHeight - view.clientHeight
    const across = view.scrollWidth - view.clientWidth
    if (down > 1) {
      if ((direction > 0 ? down - view.scrollTop : view.scrollTop) <= 1) return false
      view.scrollTop += direction * view.clientHeight * SCREENFUL
      return true
    }
    if (across <= 1 || (direction > 0 ? view.scrollLeft : across - view.scrollLeft) <= 1) return false
    view.scrollLeft -= direction * view.clientWidth * SCREENFUL
    return true
  }, [stage])

  // Ctrl+휠과 터치패드의 벌리기(브라우저가 Ctrl+휠로 알린다) — 화면 전체가 커지지 않게 막고 쪽만 키운다
  useEffect(() => {
    const view = stage.current
    if (!view) return
    const onWheel = (e: WheelEvent) => {
      if (!e.ctrlKey) return
      e.preventDefault()
      const delta = e.deltaMode === WheelEvent.DOM_DELTA_LINE ? e.deltaY * 33 : e.deltaY
      zoomBy(Math.exp(-delta * (Math.abs(delta) < 50 ? 0.01 : 0.002)), { x: e.clientX, y: e.clientY })
    }
    view.addEventListener('wheel', onWheel, { passive: false })
    return () => view.removeEventListener('wheel', onWheel)
  }, [stage, zoomBy])

  // 끌어서 옮기기 — 손가락은 브라우저가 이미 끌어 준다
  const drag = useRef<{ x: number; y: number; left: number; top: number; moved: boolean } | null>(null)
  const dragged = useRef(false)
  const spotClicked = useRef(-Infinity)
  const handlers = {
    onPointerDown: (e: ReactPointerEvent<HTMLDivElement>) => {
      const view = e.currentTarget
      const room = view.getBoundingClientRect()
      dragged.current = false
      drag.current = null
      if (e.button !== 0 || e.pointerType === 'touch' || !movable) return
      if (e.clientX - room.left > view.clientWidth || e.clientY - room.top > view.clientHeight) return // 스크롤 막대
      if ((e.target as Element).closest('.spot.movable')) return // 글 자리를 옮기는 중
      drag.current = { x: e.clientX, y: e.clientY, left: view.scrollLeft, top: view.scrollTop, moved: false }
    },
    onPointerMove: (e: ReactPointerEvent<HTMLDivElement>) => {
      const start = drag.current
      const view = e.currentTarget
      if (!start) return
      if (!(e.buttons & 1)) {
        drag.current = null
        delete view.dataset.panning
        return
      }
      if (!start.moved) {
        if (Math.hypot(e.clientX - start.x, e.clientY - start.y) < DRAG_SLOP) return
        start.moved = dragged.current = true
        view.setPointerCapture(e.pointerId)
        view.dataset.panning = ''
      }
      view.scrollLeft = start.left - (e.clientX - start.x)
      view.scrollTop = start.top - (e.clientY - start.y)
    },
    onPointerUp: (e: ReactPointerEvent<HTMLDivElement>) => {
      drag.current = null
      delete e.currentTarget.dataset.panning
    },
    onPointerCancel: (e: ReactPointerEvent<HTMLDivElement>) => {
      drag.current = null
      delete e.currentTarget.dataset.panning
    },
    // 끌다 놓은 자리의 대사가 눌리지 않게
    onClickCapture: (e: ReactMouseEvent<HTMLDivElement>) => {
      if (!dragged.current) {
        if ((e.target as Element).closest('.spot')) spotClicked.current = e.timeStamp
        return
      }
      dragged.current = false
      e.stopPropagation()
      e.preventDefault()
    },
    // 두 번 누르기 — 쪽 전체와 두 배를 오간다. 대사 자리는 처음 누를 때 고치기가 열리므로 키우지 않는다
    onDoubleClick: (e: ReactMouseEvent<HTMLDivElement>) => {
      const whole = pageWidth()
      if (!whole || !width || e.timeStamp - spotClicked.current < 500 || (e.target as Element).closest('.width-grip')) return
      if (shown > whole * 1.01) change('page')
      else change((whole * 2) / width, { x: e.clientX, y: e.clientY })
    },
  }

  return {
    zoom,
    movable,
    percent: width && shown ? Math.round((shown / width) * 100) : 100,
    sharp: shown * window.devicePixelRatio, // 또렷하게 보이는 데 필요한 그림 폭 (px)
    frame: typeof zoom === 'number' && width ? `${zoom * width}px` : undefined,
    zoomIn: () => zoomBy(STEP),
    zoomOut: () => zoomBy(1 / STEP),
    choose,
    scrollPage,
    /** 다음에 여는 쪽은 끝부터 보인다 — 거꾸로 거슬러 읽을 때. */
    landAtEnd: () => {
      endNext.current = true
    },
    handlers,
  }
}
