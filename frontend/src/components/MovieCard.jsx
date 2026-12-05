import React from "react";
import Icon from "./Icon";

const PLACEHOLDER = "/placeholder-poster.svg";

function formatRating(movie) {
  const votes = Number(movie?.vote_count || 0);
  const rating = Number(movie?.rating_avg || 0);
  if (!votes || !Number.isFinite(rating)) return null;
  return rating.toFixed(1);
}

export default function MovieCard({ movie, rank }) {
  if (!movie) return null;

  const rating = formatRating(movie);
  const genre = movie.genres?.[0];
  const year = movie.release_year || "—";

  return (
    <a
      className={`movie-card ${rank ? "is-ranked" : ""}`}
      href={`#/watch/${movie.id}`}
      aria-label={`Xem phim ${movie.title}`}
    >
      {rank ? (
        <span className="rank-num" aria-hidden="true">
          {rank}
        </span>
      ) : null}

      <div className="poster-wrap">
        <img
          src={movie.poster_url || PLACEHOLDER}
          alt={`Poster phim ${movie.title}`}
          loading="lazy"
          decoding="async"
          onError={(event) => {
            event.currentTarget.onerror = null;
            event.currentTarget.src = PLACEHOLDER;
          }}
        />
        {rating ? (
          <span className="rating-badge">
            <Icon name="star" size={11} filled />
            {rating}
          </span>
        ) : null}
        <span className="poster-overlay" aria-hidden="true">
          <span className="play-badge">
            <Icon name="play" size={18} filled />
          </span>
          <span className="poster-cta">Xem phim</span>
        </span>
      </div>

      <div className="card-info">
        <h3 className="card-title" title={movie.title}>
          {movie.title}
        </h3>
        <p className="card-meta">
          <span>{year}</span>
          {genre ? (
            <>
              <span className="meta-dot" />
              <span className="card-genre">{genre}</span>
            </>
          ) : null}
        </p>
      </div>
    </a>
  );
}
