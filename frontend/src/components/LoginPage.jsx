import React, { useState } from "react";
import Icon, { BrandMark } from "./Icon";
import { api } from "../services/api";

// Tài khoản mẫu trong seed_data.py, dùng để demo nhanh
const DEMO_ACCOUNTS = [
  { username: "alice", password: "123456", label: "Alice · Hành động" },
  { username: "bob", password: "123456", label: "Bob · Hoạt hình" },
  { username: "dave", password: "123456", label: "Dave · Viễn tưởng" },
  { username: "charlie", password: "123456", label: "Charlie · Cold start" },
];

const BENEFITS = [
  {
    icon: "sparkles",
    title: "Gợi ý học theo gu của bạn",
    text: "Mỗi ngôi sao bạn chấm giúp hệ gợi ý hiểu rõ hơn bạn thích gì.",
  },
  {
    icon: "bookmark",
    title: "Danh sách phim riêng",
    text: "Lưu những bộ phim muốn xem và quay lại bất cứ lúc nào.",
  },
  {
    icon: "film",
    title: "Rạp phim trong một màn hình",
    text: "Trailer, thông tin phim và phim tương tự — tất cả trong một chỗ.",
  },
];

const LOGIN_BACKDROP =
  "https://image.tmdb.org/t/p/w1280/s16H6tpK2utvwDtzZ8Qy4qm5Emw.jpg";

export default function LoginPage({ onLoginSuccess, onGuestAccess, onBackToMovies }) {
  const [isLogin, setIsLogin] = useState(true);
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [fullName, setFullName] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  // Đổi giữa chế độ đăng nhập và đăng ký
  const switchMode = (loginMode) => {
    setIsLogin(loginMode);
    setError("");
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    setError("");
    setLoading(true);

    try {
      const user = isLogin
        ? await api.login(username.trim(), password)
        : await api.register(username.trim(), password, fullName.trim());
      onLoginSuccess(user);
    } catch (err) {
      setError(err.message || "Không thể xác thực, vui lòng thử lại!");
    } finally {
      setLoading(false);
    }
  };

  // Điền sẵn tài khoản demo, vẫn cần bấm đăng nhập
  const fillDemoAccount = (account) => {
    setIsLogin(true);
    setError("");
    setUsername(account.username);
    setPassword(account.password);
  };

  return (
    <div className="login-page">
      <div
        className="login-backdrop"
        style={{ backgroundImage: `url(${LOGIN_BACKDROP})` }}
        aria-hidden="true"
      />
      <div className="login-veil" aria-hidden="true" />

      {onBackToMovies ? (
        <button type="button" className="back-link login-back" onClick={onBackToMovies}>
          <Icon name="arrow-left" size={17} />
          Quay lại xem phim
        </button>
      ) : null}

      <main className="login-shell">
        <section className="login-hero">
          <div className="login-brand">
            <span className="brand-mark">
              <BrandMark size={30} />
            </span>
            <span className="brand-word">
              CINE<span>VERSE</span>
            </span>
          </div>

          <p className="eyebrow">IT4613 · Hệ gợi ý phim</p>

          <h1 className="login-title">
            Rạp phim
            <br />
            <em>của riêng bạn.</em>
          </h1>

          <p className="login-tagline">
            Đăng nhập để hệ gợi ý học sở thích của bạn từ những phim đã chấm điểm. Mỗi tài khoản có
            gu riêng, vì thế hàng “Gợi ý cho bạn” cũng khác nhau.
          </p>

          <ul className="login-benefits">
            {BENEFITS.map((benefit) => (
              <li key={benefit.title}>
                <span className="benefit-icon">
                  <Icon name={benefit.icon} size={18} />
                </span>
                <div>
                  <strong>{benefit.title}</strong>
                  <span>{benefit.text}</span>
                </div>
              </li>
            ))}
          </ul>
        </section>

        <section className="login-card" aria-labelledby="login-title">
          <div className="login-card-head">
            <p className="eyebrow">{isLogin ? "Chào mừng trở lại" : "Bắt đầu hành trình"}</p>
            <h2 id="login-title">{isLogin ? "Đăng nhập" : "Tạo tài khoản"}</h2>
          </div>

          <div className="login-tabs" role="group" aria-label="Chọn chế độ đăng nhập">
            <button
              type="button"
              className={`login-tab ${isLogin ? "is-active" : ""}`}
              onClick={() => switchMode(true)}
              aria-pressed={isLogin}
            >
              Đăng nhập
            </button>
            <button
              type="button"
              className={`login-tab ${!isLogin ? "is-active" : ""}`}
              onClick={() => switchMode(false)}
              aria-pressed={!isLogin}
            >
              Đăng ký
            </button>
          </div>

          {error ? (
            <div className="login-error" role="alert">
              <Icon name="info" size={16} />
              {error}
            </div>
          ) : null}

          <form className="login-form" onSubmit={handleSubmit}>
            {!isLogin ? (
              <label className="login-field">
                <span>Họ tên</span>
                <input
                  type="text"
                  className="input"
                  value={fullName}
                  onChange={(event) => setFullName(event.target.value)}
                  autoComplete="name"
                  placeholder="Nguyễn Văn A"
                  required
                />
              </label>
            ) : null}

            <label className="login-field">
              <span>Tên đăng nhập</span>
              <input
                type="text"
                className="input"
                value={username}
                onChange={(event) => setUsername(event.target.value)}
                autoComplete="username"
                placeholder="alice"
                autoFocus
                required
              />
            </label>

            <label className="login-field">
              <span>Mật khẩu</span>
              <input
                type="password"
                className="input"
                value={password}
                onChange={(event) => setPassword(event.target.value)}
                autoComplete={isLogin ? "current-password" : "new-password"}
                placeholder="••••••"
                required
              />
            </label>

            <button type="submit" className="btn btn-primary login-submit" disabled={loading}>
              {loading ? "Đang xử lý…" : isLogin ? "Đăng nhập" : "Tạo tài khoản"}
              {!loading ? <Icon name="arrow-right" size={17} /> : null}
            </button>
          </form>

          <div className="demo-hint">
            <p className="demo-hint-title">Tài khoản demo · mật khẩu 123456</p>
            <div className="demo-hint-list">
              {DEMO_ACCOUNTS.map((account) => (
                <button
                  key={account.username}
                  type="button"
                  className="chip chip-action"
                  onClick={() => fillDemoAccount(account)}
                >
                  {account.label}
                </button>
              ))}
            </div>
          </div>

          {onGuestAccess ? (
            <div className="guest-action-box">
              <div className="guest-divider">
                <span>hoặc</span>
              </div>
              <button type="button" className="btn btn-ghost btn-block" onClick={onGuestAccess}>
                Khám phá với tư cách khách
                <Icon name="arrow-right" size={16} />
              </button>
            </div>
          ) : null}
        </section>
      </main>
    </div>
  );
}
