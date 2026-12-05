/**
 * TMDB trả về ảnh gốc (original) rất nặng. Đổi sang kích thước phù hợp
 * với vị trí hiển thị để trang tải nhanh hơn mà vẫn đủ nét.
 */
export function sizedImage(url, size = "w1280") {
  if (!url) return url;
  return url.replace("/t/p/original/", `/t/p/${size}/`);
}
