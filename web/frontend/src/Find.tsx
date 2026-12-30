import { useEffect, useRef, useState } from 'react'
import type { ShelfItem } from './folders'
import { CloseIcon } from './icons'

/** 찾는 칸을 보이기 시작하는 책 수 — 한눈에 보이는 목록에는 두지 않는다. */
export const FIND_FROM = 8

const plain = (text: string) => text.normalize('NFKC').toLowerCase()

/** 이름에 찾는 낱말이 모두 들어 있는가 — 띄어쓰기가 다르게 적힌 이름도 찾는다. */
export function matches(name: string, query: string): boolean {
  const text = plain(name)
  const packed = text.replace(/\s+/g, '')
  return plain(query).split(/\s+/).every((word) => text.includes(word) || packed.includes(word))
}

/** 찾은 폴더나 책 — place는 그 책이 든 폴더 이름 (폴더에 넣지 않은 책은 빈 값). */
export type Found = ShelfItem & { place?: string }

/** 책장에서 찾은 것 — 이름이 맞는 폴더는 폴더 하나로, 폴더 안의 책은 폴더 이름까지 이어 붙인 이름으로 찾아 그 책만. */
export function findOnShelf(items: ShelfItem[], query: string): Found[] {
  return items.flatMap((item): Found[] => {
    if (item.book) return matches(item.book.title, query) ? [item] : []
    const { folder } = item
    if (matches(folder.title, query)) return [{ folder }]
    return folder.books
      .filter((book) => matches(`${folder.title} ${book.title}`, query))
      .map((book) => ({ book, place: folder.title }))
  })
}

/** 이름으로 찾는 칸 — 적는 대로 onQuery로 알리고, Esc나 단추로 지운다. */
export function FindBox({ label, query, onQuery }: { label: string; query: string; onQuery: (query: string) => void }) {
  const [text, setText] = useState(query)
  const input = useRef<HTMLInputElement>(null)
  const sent = useRef([query]) // 알린 말들 — 아직 주소에 닿지 않은 것까지
  // 뒤로 가기처럼 밖에서 바뀐 말만 칸에 옮긴다 — 적는 중인 띄어쓰기를 지우거나, 빨리 적을 때 늦게 닿은 앞의 말로 되돌리지 않게
  useEffect(() => {
    const at = sent.current.indexOf(query)
    if (at < 0) setText(query)
    sent.current = at < 0 ? [query] : sent.current.slice(at)
  }, [query])
  const change = (value: string) => {
    setText(value)
    const next = value.trim()
    if (next === sent.current.at(-1)) return
    sent.current = [...sent.current, next]
    onQuery(next)
  }
  return (
    <div className="find" role="search">
      <input
        ref={input}
        className="input"
        type="search"
        name="find"
        aria-label={label}
        placeholder={`${label}…`}
        value={text}
        autoComplete="off"
        spellCheck={false}
        onChange={(e) => change(e.target.value)}
        onKeyDown={(e) => {
          if (e.key !== 'Escape' || e.nativeEvent.isComposing || !text) return
          e.preventDefault()
          change('')
        }}
      />
      {text && (
        <button
          type="button"
          className="find-clear"
          aria-label="찾는 말 지우기"
          onClick={() => {
            change('')
            input.current?.focus()
          }}
        >
          <CloseIcon size={16} />
        </button>
      )}
    </div>
  )
}

/** 찾은 것이 없을 때 — 찾는 말을 지워 목록으로 돌아가게 한다. hidden은 찾았지만 지금은 고를 수 없어 보이지 않는 수. */
export function NothingFound({ query, hidden = 0, onClear }: { query: string; hidden?: number; onClear: () => void }) {
  return (
    <div className="nothing-found">
      <p>
        {hidden
          ? `‘${query}’ — 폴더와 폴더 안의 책에서만 ${hidden}개를 찾았습니다. 폴더 안의 책은 그 폴더를 열어 고르세요.`
          : `‘${query}’ — 이름이 맞는 책이나 폴더가 없습니다.`}
      </p>
      <button
        className="btn small"
        onClick={() => {
          document.querySelector<HTMLElement>('.find input')?.focus() // 누른 단추는 사라진다
          onClear()
        }}
      >
        모두 보기
      </button>
    </div>
  )
}
