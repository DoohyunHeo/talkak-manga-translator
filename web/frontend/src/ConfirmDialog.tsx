import { useEffect, useRef, type ReactNode } from 'react'
import { Prose } from './Prose'
import { useFocusTrap } from './hooks'

/** 화면 위에 뜨는 창의 틀 — 초점을 창 안에 가두고, Esc와 바깥 누르기로 닫는다. 처음 초점은 안에 든 쪽이 정한다. */
export function Modal({ labelledBy, onCancel, children }: { labelledBy: string; onCancel: () => void; children: ReactNode }) {
  const dialogRef = useRef<HTMLDivElement>(null)
  // 창을 연 화면이 다시 그려져도(진행 알림 등) Esc 처리를 다시 걸지 않게 닫는 함수는 여기 담아 둔다
  const cancel = useRef(onCancel)
  useEffect(() => {
    cancel.current = onCancel
  })
  useFocusTrap(dialogRef)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.stopPropagation()
        cancel.current()
      }
    }
    window.addEventListener('keydown', onKey, true)
    return () => window.removeEventListener('keydown', onKey, true)
  }, [])
  // 창 안에서 누르기 시작해 바깥에서 뗀 것(글자를 끌어 고르다 벗어남)은 바깥 누르기로 치지 않는다
  const pressedOutside = useRef(false)
  return (
    <div
      className="scrim"
      onPointerDown={(e) => {
        pressedOutside.current = e.target === e.currentTarget
      }}
      onClick={(e) => {
        if (pressedOutside.current && e.target === e.currentTarget) onCancel()
      }}
    >
      <div ref={dialogRef} className="dialog" role="dialog" aria-modal="true" aria-labelledby={labelledBy}>
        {children}
      </div>
    </div>
  )
}

type Props = {
  title: string
  body: string
  confirmLabel: string
  cancelLabel?: string
  danger?: boolean
  /** 취소와 확인 말고 고를 수 있는 다른 길 */
  other?: { label: string; run: () => void }
  onCancel: () => void
  onConfirm: () => void
}

/** 되돌리기 어려운 일을 하기 전에 한 번 묻는 창. Esc·바깥 누르기 = 그만두기. */
export function ConfirmDialog({ title, body, confirmLabel, cancelLabel = '취소', danger, other, onCancel, onConfirm }: Props) {
  const cancelRef = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    cancelRef.current?.focus()
  }, [])
  return (
    <Modal labelledBy="confirm-title" onCancel={onCancel}>
      <h2 id="confirm-title">{title}</h2>
      <p>
        <Prose>{body}</Prose>
      </p>
      <div className="row">
        <button className="btn" ref={cancelRef} onClick={onCancel}>
          {cancelLabel}
        </button>
        {other && (
          <button className="btn" onClick={other.run}>
            {other.label}
          </button>
        )}
        <button className={`btn primary${danger ? ' danger' : ''}`} onClick={onConfirm}>
          {confirmLabel}
        </button>
      </div>
    </Modal>
  )
}
