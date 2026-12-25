import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { MoreIcon } from './icons'

type Props = {
  children: ReactNode
  /** 단추의 이름과 생김새 — 안 주면 점 셋 ‘더 보기’ */
  label?: string
  face?: ReactNode
  className?: string
  /** 메뉴를 열 수 없는 동안 */
  busy?: boolean
}

/** ‘더 보기’ 단추와 그 아래로 펼쳐지는 메뉴. 항목(role="menuitem" 단추)을 누르면 닫힌다.
 * 열면 첫 항목으로 초점, 위·아래 화살표로 옮기고, 바깥을 누르거나 Esc면 닫는다. */
export function MoreMenu({ children, label = '더 보기', face = <MoreIcon />, className = 'btn icon', busy = false }: Props) {
  const [open, setOpen] = useState(false)
  const menuRef = useRef<HTMLDivElement>(null)
  const buttonRef = useRef<HTMLButtonElement>(null)
  // 오른쪽 끝을 맞춰 펼치면 화면 왼쪽을 벗어나는 자리에서는 왼쪽 끝을 맞춘다
  const [fromLeft, setFromLeft] = useState(false)
  useLayoutEffect(() => {
    setFromLeft(open && menuRef.current!.getBoundingClientRect().left < 0)
  }, [open])
  useEffect(() => {
    if (!open) return
    menuRef.current?.querySelector<HTMLButtonElement>('button:not([disabled])')?.focus()
    menuRef.current?.scrollIntoView({ block: 'nearest' }) // 창이 낮아 아래로 넘치면 메뉴가 다 보이게 내린다
    const close = (focusButton: boolean) => {
      setOpen(false)
      if (focusButton) buttonRef.current?.focus()
    }
    const onPointer = (e: PointerEvent) => {
      const target = e.target as Node
      if (!menuRef.current?.contains(target) && !buttonRef.current?.contains(target)) close(false)
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.isComposing || e.keyCode === 229) return
      const target = e.target
      if (target instanceof HTMLElement && (target.isContentEditable || target.closest('textarea, input, select'))) return
      if (e.key === 'Escape') {
        e.preventDefault() // 메뉴만 닫는다 — 아래 깔린 화면까지 닫히지 않게
        close(true)
      }
      if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return
      if (e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return
      const menu = menuRef.current
      const active = document.activeElement
      if (!menu || !active || (!menu.contains(active) && active !== buttonRef.current)) return
      const items = Array.from(menu.querySelectorAll<HTMLButtonElement>('button:not([disabled])'))
      if (!items.length) return
      const at = items.indexOf(active as HTMLButtonElement)
      const next = e.key === 'ArrowDown' ? (at + 1) % items.length : (at < 0 ? items.length - 1 : (at + items.length - 1) % items.length)
      items[next].focus()
      e.preventDefault()
    }
    document.addEventListener('pointerdown', onPointer)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('pointerdown', onPointer)
      document.removeEventListener('keydown', onKey)
    }
  }, [open])
  return (
    <>
      <button
        ref={buttonRef}
        className={className}
        aria-label={label}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-disabled={busy || undefined}
        onClick={() => setOpen((was) => !was && !busy)}
      >
        {face}
      </button>
      {open && (
        <div
          className={`menu${fromLeft ? ' from-left' : ''}`}
          role="menu"
          ref={menuRef}
          onClick={() => {
            // 항목이 여는 창이 닫히면 초점이 이 단추로 돌아오게, 메뉴를 닫기 전에 초점을 옮겨 둔다
            buttonRef.current?.focus()
            setOpen(false)
          }}
        >
          {children}
        </div>
      )}
    </>
  )
}
