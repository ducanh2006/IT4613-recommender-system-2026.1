import React, { useEffect, useState } from "react";
import Icon from "./Icon";
import { sizedImage } from "../utils/images";

function HeroSkeleton() {
  return (
    <section className="hero hero-skeleton" aria-label="Đang tải phim nổi bật">
      <div className="hero-inner">
        <span className="skeleton skeleton-line eyebrow-line" />
        <span className="skeleton skeleton-title" />
        <span className="skeleton skeleton-title short" />
        <span className="skeleton skeleton-line meta-line" />
        <span className="skeleton skeleton-line text-line" />
        <span className="skeleton skeleton-line text-line short" />
        <div className="hero-actions">
          <span className="skeleton skeleton-button" />
          <span className="skeleton skeleton-button ghost" />
        </div>
      </div>
    </section>
  );
}

export default function Hero({ movies = [], loading = false, onExplore }) {
  const [index, setIndex] = useState(0);
  const [hovered, setHovered] = useState(false);
  const [userPaused, setUserPaused] = useState(false);
  const [reduceMotion, setReduceMotion] = useState(false);
  const count = movies.length;
  const activeMovie = movies[index] || movies[0];

  useEffect(() => {
    const media = window.matchMedia("(prefers-reduced-motion: reduce)");
    setReduceMotion(media.matches);
    const onChange = (event) => setReduceMotion(event.matches);
    media.addEventListener?.("change", onChange);
    return () => media.removeEventListener?.("change", onChange);
  }, []);

  useEffect(() => {
    if (index > count - 1) setIndex(0);
  }, [count, index]);

  useEffect(() => {
    if (count < 2 || hovered || userPaused || reduceMotion) return undefined;
    const timer = window.setInterval(() => {
      setIndex((current) => (current + 1) % count);
    }, 8000);
    return () => window.clearInterval(timer);
  }, [count, hovered, userPaused, reduceMotion]);

  if (loading) return <HeroSkeleton />;
  if (!activeMovie) return null;

  const rating = Number(activeMovie.rating_avg || 0);
  const hasVotes = Number(activeMovie.vote_count || 0) > 0;
  const genres = (activeMovie.genres || []).slice(0, 4);

  return (
    <section
      className={`hero ${hovered || userPaused ? "is-paused" : ""}`}
      aria-label="Phim nổi bật"
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
      onFocusCapture={() => setHovered(true)}
      onBlurCapture={() => setHovered(false)}
    >
      <div className="hero-slides" aria-hidden="true">
        {movies.map((movie, slideIndex) => (
          <div
            key={movie.id}
            className={`hero-slide ${slideIndex === index ? "is-active" : ""}`}
          >
            <img
              src={sizedImage(movie.backdrop_url || movie.poster_url)}
              alt=""
              loading={slideIndex === 0 ? "eager" : "lazy"}
              decoding="async"
              onError={(event) => {
                const image = event.currentTarget;
                if (!image.dataset.fallback) {
                  image.dataset.fallback = "poster";
                  image.classList.add("is-fallback");
                  image.src = movie.poster_url || "/placeholder-poster.svg";
                } else {
                  image.src = "/placeholder-poster.svg";
                }
              }}
            />
          </div>
        ))}
      </div>
      <div className="hero-scrim" aria-hidden="true" />

      <div className="hero-aside" aria-hidden="true">
        <div className="hero-poster">
          <img
            src={activeMovie.poster_url || "/placeholder-poster.svg"}
            alt=""
            loading="eager"
            onError={(event) => {
              event.currentTarget.onerror = null;
              event.currentTarget.src = "/placeholder-poster.svg";
            }}
          />
        </div>
        <p className="hero-poster-note">
          Tuyển chọn · {activeMovie.release_year || "CineVerse"}
        </p>
      </div>

      <div className="hero-inner" key={activeMovie.id}>
        <p className="eyebrow hero-eyebrow">
          <span className="live-dot" aria-hidden="true" />
          Phim nổi bật
          <span className="eyebrow-rule" aria-hidden="true" />
          <span className="eyebrow-soft">Tuyển chọn bởi CineVerse</span>
        </p>

        <h1 className="hero-title">{activeMovie.title}</h1>

        <div className="hero-meta">
          <span className={`meta-item ${hasVotes ? "" : "is-muted"}`}>
            <Icon name="star" size={15} filled={hasVotes} />
            {hasVotes ? (
              <>
                <strong>{rating.toFixed(1)}</strong>
                <span className="meta-soft">
                  {Number(activeMovie.vote_count).toLocaleString("vi-VN")} lượt
                </span>
              </>
            ) : (
              "Chưa có đánh giá"
            )}
          </span>
          {activeMovie.release_year ? (
            <span className="meta-item">
              <Icon name="calendar" size={15} />
              {activeMovie.release_year}
            </span>
          ) : null}
          {activeMovie.duration_minutes ? (
            <span className="meta-item">
              <Icon name="clock" size={15} />
              {activeMovie.duration_minutes} phút
            </span>
          ) : null}
          <span className="meta-item meta-badge">
            <Icon name="ticket" size={14} />
            Phim lẻ
          </span>
        </div>

        {genres.length > 0 ? (
          <ul className="chip-row hero-genres" aria-label="Thể loại phim">
            {genres.map((genre) => (
              <li key={genre} className="chip chip-quiet">
                {genre}
              </li>
            ))}
          </ul>
        ) : null}

        {activeMovie.overview ? (
          <p className="hero-overview">{activeMovie.overview}</p>
        ) : null}

        <div className="hero-actions">
          <a className="btn btn-primary" href={`#/watch/${activeMovie.id}`}>
            <Icon name="play" size={17} filled />
            Xem phim
          </a>
          <button type="button" className="btn btn-ghost" onClick={onExplore}>
            <Icon name="compass" size={17} />
            Khám phá thêm
          </button>
        </div>

        <div className="hero-controls">
          <span className="hero-counter" aria-hidden="true">
            <strong>{String(index + 1).padStart(2, "0")}</strong>
            <span>/ {String(count).padStart(2, "0")}</span>
          </span>

          {count > 1 ? (
            <div className="hero-dots" role="group" aria-label="Chọn phim nổi bật">
              {movies.map((movie, dotIndex) => (
                <button
                  key={movie.id}
                  type="button"
                  className={`hero-dot ${dotIndex === index ? "is-active" : ""}`}
                  onClick={() => setIndex(dotIndex)}
                  aria-label={`Xem phim nổi bật: ${movie.title}`}
                  aria-current={dotIndex === index}
                />
              ))}
            </div>
          ) : null}

          {count > 1 ? (
            <button
              type="button"
              className="icon-btn hero-pause"
              onClick={() => setUserPaused((paused) => !paused)}
              aria-label={userPaused ? "Tiếp tục trình chiếu tự động" : "Tạm dừng trình chiếu tự động"}
            >
              <Icon name={userPaused ? "play" : "pause"} size={15} filled={userPaused} />
            </button>
          ) : null}
        </div>
      </div>
    </section>
  );
}
