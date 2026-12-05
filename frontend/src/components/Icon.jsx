import React from "react";

/**
 * Bộ icon SVG dùng chung cho toàn giao diện.
 * Một phong cách duy nhất: nét mảnh 1.6, đầu nét bo tròn.
 * Icon "play" và "star" có thể tô đặc bằng prop `filled`.
 */
const STROKE_ICONS = {
  search: (
    <>
      <circle cx="11" cy="11" r="7" />
      <path d="m20.5 20.5-4-4" />
    </>
  ),
  play: <path d="M8 5.4v13.2a1 1 0 0 0 1.53.85l10.4-6.6a1 1 0 0 0 0-1.7L9.53 4.55A1 1 0 0 0 8 5.4Z" />,
  pause: (
    <>
      <path d="M9 5v14" strokeWidth="2.6" />
      <path d="M15 5v14" strokeWidth="2.6" />
    </>
  ),
  info: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M12 11v5.5M12 7.8v.3" />
    </>
  ),
  plus: <path d="M12 5v14M5 12h14" />,
  check: <path d="m4.5 12.5 5 5L20 6.8" />,
  star: (
    <path d="m12 3.7 2.62 5.31 5.86.85-4.24 4.13 1 5.84L12 16.93l-5.24 2.9 1-5.84-4.24-4.13 5.86-.85L12 3.7Z" />
  ),
  x: <path d="m6 6 12 12M18 6 6 18" />,
  "chevron-left": <path d="m14.5 5.5-6.5 6.5 6.5 6.5" />,
  "chevron-right": <path d="m9.5 5.5 6.5 6.5-6.5 6.5" />,
  "arrow-left": <path d="M19 12H5m6.5-6.5L5 12l6.5 6.5" />,
  "arrow-right": <path d="M5 12h14m-6.5-6.5L19 12l-6.5 6.5" />,
  clock: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M12 7.2V12l3.2 2" />
    </>
  ),
  calendar: (
    <>
      <rect x="3.5" y="5" width="17" height="15.5" rx="3" />
      <path d="M8 3v4M16 3v4M3.5 10h17" />
    </>
  ),
  film: (
    <>
      <rect x="3" y="4.5" width="18" height="15" rx="2.5" />
      <path d="M7.5 4.5v15M16.5 4.5v15M3 12h18M3 8.2h4.5M3 15.8h4.5M16.5 8.2H21M16.5 15.8H21" />
    </>
  ),
  bookmark: <path d="M6.5 4.5h11a1 1 0 0 1 1 1V21L12 17l-6.5 4V5.5a1 1 0 0 1 1-1Z" />,
  share: (
    <>
      <circle cx="18" cy="5.5" r="2.8" />
      <circle cx="6" cy="12" r="2.8" />
      <circle cx="18" cy="18.5" r="2.8" />
      <path d="m8.6 10.7 6.8-3.9M8.6 13.3l6.8 3.9" />
    </>
  ),
  user: (
    <>
      <circle cx="12" cy="8" r="3.6" />
      <path d="M4.8 20.2c.7-3.4 3.6-5.4 7.2-5.4s6.5 2 7.2 5.4" />
    </>
  ),
  logout: (
    <>
      <path d="M15 4.5H6.5a1.5 1.5 0 0 0-1.5 1.5v12a1.5 1.5 0 0 0 1.5 1.5H15" />
      <path d="M13.5 12h7m-3-3.2L20.7 12l-3.2 3.2" />
    </>
  ),
  home: (
    <>
      <path d="M4 10.6 12 4l8 6.6" />
      <path d="M6 9.7V20h12V9.7" />
      <path d="M10 20v-5.5h4V20" />
    </>
  ),
  sparkles: (
    <>
      <path d="M12 3.5 13.7 9l5.5 1.7-5.5 1.7L12 18l-1.7-5.6L4.8 10.7 10.3 9 12 3.5Z" />
      <path d="M18.5 16.5 19.2 19l2.5.7-2.5.7-.7 2.5-.7-2.5-2.5-.7 2.5-.7.7-2.5Z" />
    </>
  ),
  menu: <path d="M4 7h16M4 12h16M4 17h16" />,
  external: (
    <>
      <path d="M14 4h6v6" />
      <path d="M20 4 11 13" />
      <path d="M19 14.5V19a1.5 1.5 0 0 1-1.5 1.5H5A1.5 1.5 0 0 1 3.5 19V6.5A1.5 1.5 0 0 1 5 5h4.5" />
    </>
  ),
  ticket: (
    <>
      <path d="M3.5 8.5V6.8A1.3 1.3 0 0 1 4.8 5.5h14.4a1.3 1.3 0 0 1 1.3 1.3v1.7a3.2 3.2 0 0 0 0 7v1.7a1.3 1.3 0 0 1-1.3 1.3H4.8a1.3 1.3 0 0 1-1.3-1.3v-1.7a3.2 3.2 0 0 0 0-7Z" />
      <path d="M14 6v12" strokeDasharray="2 2.5" />
    </>
  ),
  volume: (
    <>
      <path d="M11 5 6.5 9H3.5v6h3L11 19V5Z" />
      <path d="M15 9.2a4 4 0 0 1 0 5.6M17.7 6.5a8 8 0 0 1 0 11" />
    </>
  ),
  compass: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="m15.6 8.4-1.9 5.3-5.3 1.9 1.9-5.3 5.3-1.9Z" />
    </>
  ),
};

const FILLED_PATHS = {
  play: STROKE_ICONS.play,
  star: STROKE_ICONS.star,
  bookmark: STROKE_ICONS.bookmark,
};

export default function Icon({
  name,
  size = 20,
  strokeWidth = 1.6,
  filled = false,
  className = "",
  ...rest
}) {
  const isFilled = filled && FILLED_PATHS[name];
  const children = isFilled ? FILLED_PATHS[name] : STROKE_ICONS[name];

  if (!children) return null;

  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      viewBox="0 0 24 24"
      width={size}
      height={size}
      fill={isFilled ? "currentColor" : "none"}
      stroke={isFilled ? "none" : "currentColor"}
      strokeWidth={strokeWidth}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
      className={`icon ${className}`.trim()}
      {...rest}
    >
      {children}
    </svg>
  );
}

/** Dấu hiệu thương hiệu: vòng khẩu độ + tam giác phát. */
export function BrandMark({ size = 26 }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 32 32"
      fill="none"
      aria-hidden="true"
      focusable="false"
      className="brand-mark-svg"
    >
      <circle cx="16" cy="16" r="12.5" stroke="currentColor" strokeWidth="1.4" opacity="0.55" />
      <circle cx="16" cy="16" r="8" stroke="currentColor" strokeWidth="1.1" opacity="0.35" />
      <path d="M13.4 11.6v8.8L20.6 16l-7.2-4.4Z" fill="currentColor" />
    </svg>
  );
}
