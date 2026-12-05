import React, { useCallback, useEffect, useRef, useState } from "react";
import Icon from "./Icon";
import MovieCard from "./MovieCard";

function SkeletonCard() {
  return (
    <div className="movie-card skeleton-card" aria-hidden="true">
      <div className="poster-wrap skeleton" />
      <div className="card-info">
        <span className="skeleton skeleton-line" />
        <span className="skeleton skeleton-line short" />
      </div>
    </div>
  );
}

export default function MovieRow({
  id,
  eyebrow,
  title,
  subtitle,
  movies = [],
  loading = false,
  ranked = false,
  itemCount = 8,
}) {
  const trackRef = useRef(null);
  const [scrollState, setScrollState] = useState({ left: false, right: true });

  const updateScrollState = useCallback(() => {
    const el = trackRef.current;
    if (!el) return;
    setScrollState({
      left: el.scrollLeft > 8,
      right: el.scrollLeft + el.clientWidth < el.scrollWidth - 8,
    });
  }, []);

  useEffect(() => {
    const el = trackRef.current;
    if (!el) return;
    updateScrollState();
    el.addEventListener("scroll", updateScrollState, { passive: true });
    const observer = new ResizeObserver(updateScrollState);
    observer.observe(el);
    return () => {
      el.removeEventListener("scroll", updateScrollState);
      observer.disconnect();
    };
  }, [movies, loading, updateScrollState]);

  if (!loading && movies.length === 0) return null;

  const scrollBy = (direction) => {
    const el = trackRef.current;
    if (!el) return;
    el.scrollBy({ left: direction * el.clientWidth * 0.82, behavior: "smooth" });
  };

  return (
    <section className="rail" id={id} aria-labelledby={id ? `${id}-title` : undefined}>
      <div className="rail-head">
        <div className="rail-heading">
          {eyebrow ? <p className="eyebrow">{eyebrow}</p> : null}
          <h2 className="rail-title" id={id ? `${id}-title` : undefined}>
            {title}
          </h2>
          {subtitle ? <p className="rail-subtitle">{subtitle}</p> : null}
        </div>

        <div className="rail-controls">
          <button
            type="button"
            className="icon-btn rail-arrow"
            onClick={() => scrollBy(-1)}
            disabled={!scrollState.left}
            aria-label={`Cuộn ${title} sang trái`}
          >
            <Icon name="chevron-left" size={18} />
          </button>
          <button
            type="button"
            className="icon-btn rail-arrow"
            onClick={() => scrollBy(1)}
            disabled={!scrollState.right}
            aria-label={`Cuộn ${title} sang phải`}
          >
            <Icon name="chevron-right" size={18} />
          </button>
        </div>
      </div>

      <div className={`rail-track ${ranked ? "is-ranked" : ""}`} ref={trackRef}>
        {loading
          ? Array.from({ length: itemCount }).map((_, index) => <SkeletonCard key={index} />)
          : movies.map((movie, index) => (
              <MovieCard
                key={`${movie.id}-${index}`}
                movie={movie}
                rank={ranked ? index + 1 : undefined}
              />
            ))}
      </div>
    </section>
  );
}
