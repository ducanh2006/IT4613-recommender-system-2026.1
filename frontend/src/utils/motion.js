/** Tôn trọng lựa chọn giảm chuyển động của người dùng cho các cuộn bằng JS. */
export function scrollBehavior() {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth";
}
