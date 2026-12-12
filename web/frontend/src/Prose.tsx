import { Children, type ReactNode } from 'react'

/** 설명 글 — 문장마다 한 덩이로 묶어, 줄이 문장 끝에서 바뀌게 한다. 한 문장이 한 줄보다 길 때만 그 안에서 바뀌고,
 *  그때는 두 줄의 길이를 고르게 맞춘다(.sentence). 글 사이에 낀 링크·강조 같은 요소는 그대로 둔다. */
export function Prose({ children }: { children: ReactNode }) {
  const parts: ReactNode[] = []
  let text = ''
  const flush = () => {
    // 문장 끝(마침표·물음표·느낌표·말줄임표, 닫는 괄호·따옴표가 붙어도) 뒤의 빈칸에서 나눈다
    for (const sentence of text.split(/(?<=[.!?…][)’”']?)\s+/)) {
      if (!sentence) continue
      if (parts.length) parts.push(' ')
      parts.push(
        <span key={parts.length} className="sentence">
          {sentence}
        </span>,
      )
    }
    text = ''
  }
  for (const child of Children.toArray(children)) {
    if (typeof child === 'string' || typeof child === 'number') {
      text += child
      continue
    }
    // 요소가 문장 가운데에 끼면 그 문장은 묶지 않는다 (앞뒤 글을 그대로 잇는다)
    if (text.trim()) {
      if (parts.length) parts.push(' ')
      parts.push(text)
      text = ''
    }
    parts.push(child)
  }
  flush()
  return <>{parts}</>
}
