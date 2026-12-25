// 선 아이콘 — 글자색을 따라간다. 뜻이 있는 아이콘은 옆에 글자를 함께 둔다.
type Props = { size?: number }

const base = (size: number) => ({
  width: size,
  height: size,
  viewBox: '0 0 24 24',
  fill: 'none',
  stroke: 'currentColor',
  strokeWidth: 1.9,
  strokeLinecap: 'round' as const,
  strokeLinejoin: 'round' as const,
  'aria-hidden': true,
})

export const PlusIcon = ({ size = 18 }: Props) => (
  <svg {...base(size)}>
    <path d="M12 5v14M5 12h14" />
  </svg>
)
export const MinusIcon = ({ size = 18 }: Props) => (
  <svg {...base(size)}>
    <path d="M5 12h14" />
  </svg>
)
export const FolderIcon = ({ size = 18 }: Props) => (
  <svg {...base(size)}>
    <path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z" />
  </svg>
)
export const ArchiveIcon = ({ size = 18 }: Props) => (
  <svg {...base(size)}>
    <path d="M4 3.5h16V9H4zM5.5 9v11.5h13V9M10 13h4" />
  </svg>
)
export const PauseIcon = ({ size = 18 }: Props) => (
  <svg {...base(size)}>
    <path d="M9 6v12M15 6v12" />
  </svg>
)
export const PlayIcon = ({ size = 18 }: Props) => (
  <svg {...base(size)}>
    <path d="M8 5.5v13l10-6.5z" />
  </svg>
)
export const CheckIcon = ({ size = 18 }: Props) => (
  <svg {...base(size)}>
    <path d="M5 12l5 5L20 7" />
  </svg>
)
export const SettingsIcon = ({ size = 18 }: Props) => (
  <svg {...base(size)}>
    <path d="M4 7h10M18 7h2M4 17h4M12 17h8" />
    <circle cx="16" cy="7" r="2" />
    <circle cx="10" cy="17" r="2" />
  </svg>
)
export const MoreIcon = ({ size = 18 }: Props) => (
  <svg {...base(size)}>
    <circle cx="5" cy="12" r="1.2" />
    <circle cx="12" cy="12" r="1.2" />
    <circle cx="19" cy="12" r="1.2" />
  </svg>
)
export const ChevronLeft = ({ size = 18 }: Props) => (
  <svg {...base(size)}>
    <path d="M15 6l-6 6 6 6" />
  </svg>
)
export const ChevronRight = ({ size = 18 }: Props) => (
  <svg {...base(size)}>
    <path d="M9 6l6 6-6 6" />
  </svg>
)
export const ChevronUp = ({ size = 18 }: Props) => (
  <svg {...base(size)}>
    <path d="M6 15l6-6 6 6" />
  </svg>
)
export const ChevronDown = ({ size = 18 }: Props) => (
  <svg {...base(size)}>
    <path d="M6 9l6 6 6-6" />
  </svg>
)
export const CloseIcon = ({ size = 18 }: Props) => (
  <svg {...base(size)}>
    <path d="M6 6l12 12M18 6L6 18" />
  </svg>
)
export const AlertIcon = ({ size = 18 }: Props) => (
  <svg {...base(size)}>
    <path d="M12 4l9 16H3z" />
    <path d="M12 10v4M12 17h.01" />
  </svg>
)
export const CopyIcon = ({ size = 16 }: Props) => (
  <svg {...base(size)}>
    <rect x="9" y="9" width="11" height="11" rx="2" />
    <path d="M5 15V5a2 2 0 0 1 2-2h8" />
  </svg>
)
export const ShelfIcon = ({ size = 18 }: Props) => (
  <svg {...base(size)}>
    <rect x="4" y="4" width="6" height="16" rx="1" />
    <path d="M14 5.2l4-1.1 3 15.5-4 1.1z" />
  </svg>
)
export const EditIcon = ({ size = 18 }: Props) => (
  <svg {...base(size)}>
    <path d="M4 20h4L19 9l-4-4L4 16z" />
    <path d="M13.5 6.5l4 4" />
  </svg>
)
export const FilmIcon = ({ size = 18 }: Props) => (
  <svg {...base(size)}>
    <rect x="3" y="6" width="18" height="12" rx="2" />
    <path d="M9 6v12M15 6v12" />
  </svg>
)
export const ReadIcon = ({ size = 18 }: Props) => (
  <svg {...base(size)}>
    <path d="M3 5.5c3-1 6-.7 9 1.3 3-2 6-2.3 9-1.3V19c-3-1-6-.7-9 1.3-3-2-6-2.3-9-1.3z" />
    <path d="M12 6.8v13.5" />
  </svg>
)

// 제호 글자 — 한 글자는 100×110 칸, 획은 모두 네모(x, y, 너비, 높이)
const STROKE = 12
const SYLLABLES: Record<'ddal' | 'kkak', number[][]> = {
  ddal: [
    [0, 0, 28, STROKE], [0, 0, STROKE, 58], [0, 46, 28, STROKE],
    [34, 0, 28, STROKE], [34, 0, STROKE, 58], [34, 46, 28, STROKE],
    [74, 0, STROKE, 58], [86, 23, 14, STROKE],
    [6, 68, 94, 10], [90, 68, 10, 26], [6, 84, 94, 10], [6, 84, 10, 26], [6, 100, 94, 10],
  ],
  kkak: [
    [0, 0, 28, STROKE], [16, 0, STROKE, 58], [34, 0, 28, STROKE], [50, 0, STROKE, 58],
    [74, 0, STROKE, 58], [86, 23, 14, STROKE], [6, 68, 94, STROKE], [88, 68, STROKE, 42],
  ],
}

/** 제호 '딸깍' — 네모 획으로 짠 글자. vertical이면 위아래로, 아니면 옆으로 놓는다. 글자색을 따라간다. */
export const Lettering = ({ vertical = false, className }: { vertical?: boolean; className?: string }) => {
  const second = vertical ? 'translate(0 132)' : 'translate(122 0)'
  const rects = (key: 'ddal' | 'kkak') =>
    SYLLABLES[key].map(([x, y, w, h], i) => <rect key={i} x={x} y={y} width={w} height={h} />)
  return (
    <svg className={className} viewBox={vertical ? '0 0 100 242' : '0 0 222 110'} fill="currentColor" aria-hidden="true">
      <g>{rects('ddal')}</g>
      <g transform={second}>{rects('kkak')}</g>
    </svg>
  )
}
