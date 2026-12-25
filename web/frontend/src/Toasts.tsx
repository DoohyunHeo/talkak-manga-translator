import { useCallback, useEffect, useRef, useState } from 'react'
import { CloseIcon } from './icons'

export type Tone = 'info' | 'error'
/** 알림에 붙는 할 일 하나 (되돌리기 등) — 누르면 알림은 닫힌다. */
export type ToastAction = { label: string; run: () => void }
export type Toast = { id: number; text: string; tone: Tone; action?: ToastAction }

const SHOWN_MS = 2600
const ACTION_MS = 10_000 // 할 일이 붙은 알림은 읽고 누를 시간을 더 둔다

/** 화면 구석의 알림 — 오류는 닫을 때까지 남고, 나머지는 잠시 뒤 저절로 닫힌다. */
export function Toasts({ list, onClose }: { list: Toast[]; onClose: (id: number) => void }) {
  const boxRef = useRef<HTMLDivElement>(null)
  const cameFrom = useRef<HTMLElement | null>(null)
  const close = useCallback(
    (id: number) => {
      // 알림의 단추에 있던 초점은 알림으로 오기 전 자리로 돌려준다
      if (boxRef.current?.contains(document.activeElement)) {
        const back = cameFrom.current?.isConnected ? cameFrom.current : document.getElementById('main')
        back?.focus({ preventScroll: true })
      }
      onClose(id)
    },
    [onClose],
  )
  return (
    <div
      className="toasts"
      aria-live="polite"
      ref={boxRef}
      onFocus={(e) => {
        const from = e.relatedTarget as HTMLElement | null
        if (!boxRef.current?.contains(from)) cameFrom.current = from
      }}
    >
      {list.map((toast) => (
        <ToastItem key={toast.id} toast={toast} onClose={close} />
      ))}
    </div>
  )
}

function ToastItem({ toast, onClose }: { toast: Toast; onClose: (id: number) => void }) {
  const { id, tone, action } = toast
  const [held, setHeld] = useState(false) // 가리키거나 초점이 있는 동안은 닫지 않는다
  useEffect(() => {
    if (held || tone === 'error') return
    const timer = window.setTimeout(() => onClose(id), action ? ACTION_MS : SHOWN_MS)
    return () => window.clearTimeout(timer)
  }, [held, id, tone, action, onClose])
  return (
    <div
      className={`toast ${tone}`}
      role={tone === 'error' ? 'alert' : 'status'}
      onPointerEnter={() => setHeld(true)}
      onPointerLeave={() => setHeld(false)}
      onFocus={() => setHeld(true)}
      onBlur={() => setHeld(false)}
    >
      <span className="text">{toast.text}</span>
      {action && (
        <button
          className="do"
          onClick={() => {
            onClose(id)
            action.run()
          }}
        >
          {action.label}
        </button>
      )}
      <button className="close" aria-label="알림 닫기" onClick={() => onClose(id)}>
        <CloseIcon />
      </button>
    </div>
  )
}
