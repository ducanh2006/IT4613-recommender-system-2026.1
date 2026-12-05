import React, { useEffect, useRef, useState } from "react";
import Icon, { BrandMark } from "./Icon";
import StarRating from "./StarRating";
import MovieRow from "./MovieRow";
import Footer from "./Footer";
import { api } from "../services/api";
import { sizedImage } from "../utils/images";
import { scrollBehavior } from "../utils/motion";

const PLACEHOLDER = "/placeholder-poster.svg";

function displayName(user) {
  if (!user) return "";
  return (user.full_name || user.username || "").split(" (")[0];
}

function initials(user) {
  return displayName(user)
    .split(" ")
    .filter(Boolean)
    .slice(0, 2)
    .map((part) => part[0]?.toUpperCase())
    .join("");
}

function WatchSkeleton() {
  return (
    <div className="watch-main" aria-busy="true" aria-label="Đang tải phim">
      <div className="watch-stage skeleton" />
      <div className="watch-skeleton-head">
        <span className="skeleton skeleton-line eyebrow-line" />
        <span className="skeleton skeleton-title" />
        <span className="skeleton skeleton-line meta-line" />
      </div>
      <div className="watch-skeleton-grid">
        <div>
          <span className="skeleton skeleton-line text-line" />
          <span className="skeleton skeleton-line text-line" />
          <span className="skeleton skeleton-line text-line short" />
        </div>
        <div className="skeleton skeleton-panel" />
      </div>
    </div>
  );
}

export default function WatchPage({
  movieId,
  currentUser,
  onBack,
  onOpenLogin,
  onLogout,
  onRatingSaved,
}) {
  const [movie, setMovie] = useState(null);
  const [similar, setSimilar] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [playing, setPlaying] = useState(false);
  const [userRating, setUserRating] = useState(0);
  const [saved, setSaved] = useState(false);
  const [ratingBusy, setRatingBusy] = useState(false);
  const [saveBusy, setSaveBusy] = useState(false);
  const [toast, setToast] = useState(null);
  const [retryKey, setRetryKey] = useState(0);

  const stageRef = useRef(null);
  const toastTimer = useRef(null);

  const notify = (message, tone = "ok") => {
    window.clearTimeout(toastTimer.current);
    setToast({ message, tone });
    toastTimer.current = window.setTimeout(() => setToast(null), 3000);
  };

  useEffect(
    () => () => {
      window.clearTimeout(toastTimer.current);
      document.title = "CineVerse — Rạp phim của riêng bạn";
    },
    [],
  );

  useEffect(() => {
    window.scrollTo({ top: 0, behavior: "auto" });
    const onKeyDown = (event) => {
      if (event.key === "Escape") onBack();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [movieId, onBack]);

  useEffect(() => {
    let alive = true;
    setLoading(true);
    setError("");
    setMovie(null);
    setSimilar([]);
    setPlaying(false);
    setUserRating(0);
    setSaved(false);

    const loadFallbackSimilar = async (detail) => {
      const genreName = detail.genres?.[0];
      if (!genreName) return [];
      const allGenres = await api.getGenres();
      const match = (allGenres || []).find((genre) => genre.name === genreName);
      if (!match) return [];
      const list = await api.getMoviesByGenre(match.id, currentUser?.id);
      return (list || []).filter((item) => item.id !== detail.id).slice(0, 10);
    };

    api
      .getMovieDetail(movieId, currentUser?.id)
      .then((detail) => {
        if (!alive) return;
        setMovie(detail);
        setUserRating(detail.user_rating || 0);
        setLoading(false);
        document.title = `${detail.title} — CineVerse`;

        api
          .getSimilar(movieId, 10)
          .then((list) => {
            if (!alive) return;
            if (list && list.length > 0) {
              setSimilar(list);
            } else {
              loadFallbackSimilar(detail)
                .then((fallback) => alive && setSimilar(fallback))
                .catch(() => {});
            }
          })
          .catch(() => {
            loadFallbackSimilar(detail)
              .then((fallback) => alive && setSimilar(fallback))
              .catch(() => {});
          });

        if (currentUser) {
          api
            .getWatchlist(currentUser.id)
            .then((list) => {
              if (alive) setSaved((list || []).some((item) => item.id === detail.id));
            })
            .catch(() => {});
        }
      })
      .catch((err) => {
        if (!alive) return;
        setError(err.message || "Không tải được thông tin phim.");
        setLoading(false);
      });

    return () => {
      alive = false;
    };
  }, [movieId, currentUser, retryKey]);

  const handleRate = async (value) => {
    if (!currentUser) {
      notify("Đăng nhập để lưu đánh giá của bạn.", "warn");
      onOpenLogin();
      return;
    }
    if (!movie) return;
    setRatingBusy(true);
    try {
      await api.rateMovie(currentUser.id, movie.id, value);
      setUserRating(value);
      notify(`Đã lưu ${value} sao — gợi ý của bạn sẽ được cập nhật.`);
      onRatingSaved?.();
    } catch (err) {
      notify(err.message || "Không lưu được đánh giá.", "error");
    } finally {
      setRatingBusy(false);
    }
  };

  const handleSave = async () => {
    if (!currentUser) {
      notify("Đăng nhập để lưu phim vào danh sách của bạn.", "warn");
      onOpenLogin();
      return;
    }
    if (!movie) return;
    setSaveBusy(true);
    try {
      const result = await api.toggleWatchlist(currentUser.id, movie.id);
      setSaved(Boolean(result.is_bookmarked));
      notify(result.is_bookmarked ? "Đã thêm phim vào danh sách của bạn." : "Đã xoá phim khỏi danh sách.");
    } catch (err) {
      notify(err.message || "Không cập nhật được danh sách.", "error");
    } finally {
      setSaveBusy(false);
    }
  };

  const handleShare = async () => {
    if (!movie) return;
    const url = `${window.location.origin}${window.location.pathname}#/watch/${movie.id}`;
    if (navigator.share) {
      try {
        await navigator.share({ title: `${movie.title} — CineVerse`, url });
        return;
      } catch {
        return;
      }
    }
    try {
      await navigator.clipboard.writeText(url);
      notify("Đã sao chép liên kết phim.");
    } catch {
      notify("Không sao chép được liên kết.", "error");
    }
  };

  const playTrailer = () => {
    if (!movie?.trailer_youtube_id) return;
    setPlaying(true);
    stageRef.current?.scrollIntoView({ behavior: scrollBehavior(), block: "center" });
  };

  const year = movie?.release_year || "—";
  const duration = movie?.duration_minutes;
  const rating = Number(movie?.rating_avg || 0);
  const votes = Number(movie?.vote_count || 0);
  const genres = movie?.genres || [];
  const youtubeSearch = movie
    ? `https://www.youtube.com/results?search_query=${encodeURIComponent(`${movie.title} trailer`)}`
    : "https://www.youtube.com";

  return (
    <div className="watch-page">
      <div
        className="watch-backdrop"
        style={{
          backgroundImage: movie
            ? `url(${sizedImage(movie.backdrop_url || movie.poster_url || PLACEHOLDER)})`
            : undefined,
        }}
        aria-hidden="true"
      />
      <div className="watch-scrim" aria-hidden="true" />

      <a className="skip-link" href="#watch-content">
        Bỏ qua tới nội dung chính
      </a>

      <header className="watch-topbar">
        <div className="watch-topbar-inner">
          <a className="watch-brand" href="#/" aria-label="CineVerse — về trang chủ">
            <span className="brand-mark">
              <BrandMark size={25} />
            </span>
            <span className="brand-word">
              CINE<span>VERSE</span>
            </span>
          </a>

          <div className="watch-topbar-actions">
            <button type="button" className="btn btn-ghost btn-sm" onClick={onBack}>
              <Icon name="arrow-left" size={16} />
              Trang chủ
            </button>

            {currentUser ? (
              <div className="user-area">
                <div className="user-chip" title={displayName(currentUser)}>
                  <span className="avatar" aria-hidden="true">
                    {currentUser.avatar_url ? (
                      <img
                        src={currentUser.avatar_url}
                        alt=""
                        onError={(event) => {
                          event.currentTarget.style.display = "none";
                        }}
                      />
                    ) : null}
                    <span className="avatar-initials">{initials(currentUser)}</span>
                  </span>
                  <span className="user-name">{displayName(currentUser)}</span>
                </div>
                <button
                  type="button"
                  className="icon-btn logout-btn"
                  onClick={onLogout}
                  aria-label="Đăng xuất"
                  title="Đăng xuất"
                >
                  <Icon name="logout" size={18} />
                </button>
              </div>
            ) : (
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={onOpenLogin}
                aria-label="Đăng nhập"
              >
                <Icon name="user" size={16} />
                <span className="btn-label">Đăng nhập</span>
              </button>
            )}
          </div>
        </div>
      </header>

      {loading ? (
        <WatchSkeleton />
      ) : error ? (
        <div className="watch-main">
          <div className="watch-error">
            <span className="empty-icon">
              <Icon name="film" size={28} />
            </span>
            <h1>Không mở được phim này</h1>
            <p>{error}</p>
            <div className="watch-error-actions">
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => setRetryKey((key) => key + 1)}
              >
                Thử lại
              </button>
              <button type="button" className="btn btn-ghost" onClick={onBack}>
                Về trang chủ
              </button>
            </div>
          </div>
        </div>
      ) : movie ? (
        <main className="watch-main" id="watch-content">
          <div className="watch-stage-wrap" ref={stageRef}>
            {movie.trailer_youtube_id ? (
              playing ? (
                <div className="watch-stage is-playing">
                  <iframe
                    src={`https://www.youtube.com/embed/${movie.trailer_youtube_id}?autoplay=1&rel=0`}
                    title={`Trailer phim ${movie.title}`}
                    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
                    allowFullScreen
                  />
                </div>
              ) : (
                <button
                  type="button"
                  className="watch-stage stage-poster"
                  style={{
                    backgroundImage: `url(${sizedImage(movie.backdrop_url || movie.poster_url || PLACEHOLDER)})`,
                  }}
                  onClick={playTrailer}
                  aria-label={`Phát trailer phim ${movie.title}`}
                >
                  <span className="stage-scrim" aria-hidden="true" />
                  <span className="stage-play" aria-hidden="true">
                    <Icon name="play" size={30} filled />
                  </span>
                  <span className="stage-caption">
                    <span className="stage-kicker">Trailer chính thức</span>
                    <span className="stage-name">{movie.title}</span>
                    <span className="stage-sub">
                      {year}
                      {duration ? ` · ${duration} phút` : ""}
                      {genres.length > 0 ? ` · ${genres.slice(0, 2).join(", ")}` : ""}
                    </span>
                  </span>
                </button>
              )
            ) : (
              <div className="watch-stage stage-empty">
                <div
                  className="stage-empty-bg"
                  style={{
                    backgroundImage: `url(${sizedImage(movie.poster_url || movie.backdrop_url || PLACEHOLDER)})`,
                  }}
                  aria-hidden="true"
                />
                <div className="stage-empty-content">
                  <div className="stage-empty-poster">
                    <img
                      src={movie.poster_url || PLACEHOLDER}
                      alt={`Poster phim ${movie.title}`}
                      onError={(event) => {
                        event.currentTarget.onerror = null;
                        event.currentTarget.src = PLACEHOLDER;
                      }}
                    />
                  </div>
                  <div className="stage-empty-copy">
                    <p className="eyebrow">Trailer đang cập nhật</p>
                    <h2>Chưa có trailer cho phim này</h2>
                    <p>
                      Phim thuộc thư viện MovieLens nên chưa có trailer chính thức. Bạn vẫn có thể
                      đọc thông tin, chấm điểm và xem những phim tương tự bên dưới.
                    </p>
                    <a
                      className="btn btn-ghost btn-sm"
                      href={youtubeSearch}
                      target="_blank"
                      rel="noreferrer"
                    >
                      <Icon name="external" size={15} />
                      Tìm trên YouTube
                    </a>
                  </div>
                </div>
              </div>
            )}
          </div>

          <div className="watch-head">
            <p className="eyebrow">
              Đang xem
              <span className="eyebrow-rule" aria-hidden="true" />
              {year}
            </p>
            <h1 className="watch-title">{movie.title}</h1>

            <div className="watch-meta">
              <span className={`meta-item ${votes ? "" : "is-muted"}`}>
                <Icon name="star" size={15} filled={Boolean(votes)} />
                {votes ? (
                  <>
                    <strong>{rating.toFixed(1)}</strong>
                    <span className="meta-soft">/ 5</span>
                  </>
                ) : (
                  "Chưa có đánh giá"
                )}
              </span>
              {duration ? (
                <span className="meta-item">
                  <Icon name="clock" size={15} />
                  {duration} phút
                </span>
              ) : null}
              <span className="meta-item">
                <Icon name="calendar" size={15} />
                {year}
              </span>
              <span className="meta-item meta-badge">
                <Icon name="ticket" size={14} />
                Phim lẻ
              </span>
            </div>

            {genres.length > 0 ? (
              <ul className="chip-row" aria-label="Thể loại phim">
                {genres.map((genre) => (
                  <li key={genre} className="chip chip-quiet">
                    {genre}
                  </li>
                ))}
              </ul>
            ) : null}
          </div>

          <div className="watch-grid">
            <article className="watch-body">
              <div className="watch-actions">
                {movie.trailer_youtube_id ? (
                  <button type="button" className="btn btn-primary" onClick={playTrailer}>
                    <Icon name="play" size={16} filled />
                    {playing ? "Xem lại trailer" : "Phát trailer"}
                  </button>
                ) : null}

                <button
                  type="button"
                  className={`btn btn-ghost ${saved ? "is-saved" : ""}`}
                  onClick={handleSave}
                  disabled={saveBusy}
                  aria-pressed={saved}
                >
                  <Icon name="bookmark" size={16} filled={saved} />
                  {saved ? "Đã lưu" : "Lưu phim"}
                </button>

                <button type="button" className="btn btn-ghost" onClick={handleShare}>
                  <Icon name="share" size={16} />
                  Chia sẻ
                </button>
              </div>

              <section className="watch-section" aria-labelledby="overview-title">
                <h2 id="overview-title">Nội dung phim</h2>
                <p className="watch-overview">
                  {movie.overview ||
                    "Bộ phim chưa có mô tả trong cơ sở dữ liệu. Hãy chấm điểm để hệ gợi ý hiểu gu của bạn hơn."}
                </p>
              </section>

              <dl className="detail-grid">
                <div className="detail-item">
                  <dt>
                    <Icon name="calendar" size={15} />
                    Năm phát hành
                  </dt>
                  <dd>{year}</dd>
                </div>
                <div className="detail-item">
                  <dt>
                    <Icon name="clock" size={15} />
                    Thời lượng
                  </dt>
                  <dd>{duration ? `${duration} phút` : "Đang cập nhật"}</dd>
                </div>
                <div className="detail-item">
                  <dt>
                    <Icon name="film" size={15} />
                    Thể loại
                  </dt>
                  <dd>{genres.length ? genres.join(", ") : "Đang cập nhật"}</dd>
                </div>
                <div className="detail-item">
                  <dt>
                    <Icon name="star" size={15} />
                    Lượt đánh giá
                  </dt>
                  <dd>{votes ? votes.toLocaleString("vi-VN") : "Chưa có"}</dd>
                </div>
              </dl>
            </article>

            <aside className="watch-side" aria-label="Đánh giá phim">
              <div className="side-card">
                <p className="side-kicker">Điểm cộng đồng</p>
                <div className="score-line">
                  <span className="score">{votes ? rating.toFixed(1) : "—"}</span>
                  <span className="score-max">/ 5</span>
                </div>
                <div className="score-stars" aria-hidden="true">
                  {[1, 2, 3, 4, 5].map((star) => (
                    <Icon
                      key={star}
                      name="star"
                      size={18}
                      filled={votes > 0 && rating >= star - 0.25}
                    />
                  ))}
                </div>
                <p className="score-votes">
                  {votes
                    ? `${votes.toLocaleString("vi-VN")} lượt đánh giá`
                    : "Chưa có lượt đánh giá nào"}
                </p>

                <div className="side-divider" />

                <p className="side-kicker">Đánh giá của bạn</p>
                <StarRating value={userRating} onChange={handleRate} disabled={ratingBusy} />
                <p className="side-hint">
                  {userRating
                    ? `Bạn đã chấm ${userRating} sao. Gợi ý của bạn vừa được cập nhật.`
                    : currentUser
                      ? "Chạm vào ngôi sao để chấm điểm bộ phim này."
                      : "Đăng nhập để lưu đánh giá và cá nhân hoá gợi ý."}
                </p>
                {!currentUser ? (
                  <button
                    type="button"
                    className="btn btn-primary btn-sm btn-block"
                    onClick={onOpenLogin}
                  >
                    <Icon name="user" size={16} />
                    Đăng nhập
                  </button>
                ) : null}
              </div>
            </aside>
          </div>

          <MovieRow
            id="similar"
            eyebrow="Có thể bạn cũng thích"
            title="Phim tương tự"
            subtitle="Những bộ phim cùng thể loại hoặc cùng gu với phim bạn đang xem."
            movies={similar}
          />
        </main>
      ) : null}

      <Footer />

      {toast ? (
        <div className={`toast tone-${toast.tone}`} role="status" aria-live="polite">
          <Icon name={toast.tone === "error" ? "x" : toast.tone === "warn" ? "info" : "check"} size={17} />
          {toast.message}
        </div>
      ) : null}
    </div>
  );
}
