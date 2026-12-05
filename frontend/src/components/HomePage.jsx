import React, { useEffect, useMemo, useState } from "react";
import Navbar from "./Navbar";
import Hero from "./Hero";
import MovieRow from "./MovieRow";
import MovieCard from "./MovieCard";
import Footer from "./Footer";
import Icon from "./Icon";
import { api } from "../services/api";
import { scrollBehavior } from "../utils/motion";

function displayName(user) {
  if (!user) return "";
  return (user.full_name || user.username || "").split(" (")[0];
}

function GridSkeleton({ count = 12 }) {
  return (
    <div className="movie-grid" aria-hidden="true">
      {Array.from({ length: count }).map((_, index) => (
        <div className="movie-card skeleton-card" key={index}>
          <div className="poster-wrap skeleton" />
          <div className="card-info">
            <span className="skeleton skeleton-line" />
            <span className="skeleton skeleton-line short" />
          </div>
        </div>
      ))}
    </div>
  );
}

function BrowseEmpty({ query }) {
  return (
    <div className="empty-state">
      <span className="empty-icon">
        <Icon name="film" size={30} />
      </span>
      <h2 className="empty-title">{query ? "Không tìm thấy phim phù hợp" : "Thể loại này đang trống"}</h2>
      <p className="empty-text">
        {query
          ? `Không có kết quả cho “${query}”. Thử một từ khoá ngắn hơn hoặc tên thể loại khác.`
          : "Chưa có phim nào trong thể loại này. Hãy khám phá một thể loại khác nhé."}
      </p>
    </div>
  );
}

export default function HomePage({ currentUser, onOpenLogin, onLogout, recsVersion }) {
  const [query, setQuery] = useState("");
  const [searchResults, setSearchResults] = useState([]);
  const [searchLoading, setSearchLoading] = useState(false);

  const [trending, setTrending] = useState([]);
  const [banner, setBanner] = useState(null);
  const [action, setAction] = useState([]);
  const [animation, setAnimation] = useState([]);
  const [scifi, setScifi] = useState([]);
  const [genres, setGenres] = useState([]);
  const [personalized, setPersonalized] = useState([]);

  const [coreLoading, setCoreLoading] = useState(true);
  const [recsLoading, setRecsLoading] = useState(true);
  const [loadError, setLoadError] = useState(false);
  const [reloadKey, setReloadKey] = useState(0);

  const [activeGenre, setActiveGenre] = useState(null);
  const [genreMovies, setGenreMovies] = useState([]);
  const [genreLoading, setGenreLoading] = useState(false);

  const browseMode = query.trim() ? "search" : activeGenre ? "genre" : null;

  useEffect(() => {
    let alive = true;
    setCoreLoading(true);
    setLoadError(false);

    Promise.allSettled([
      api.getTrending(10),
      api.getMoviesByGenre(1),
      api.getMoviesByGenre(4),
      api.getMoviesByGenre(2),
      api.getGenres(),
    ]).then(([trendingRes, actionRes, animationRes, scifiRes, genresRes]) => {
      if (!alive) return;
      const value = (result) => (result.status === "fulfilled" ? result.value || [] : []);

      setTrending(value(trendingRes));
      setAction(value(actionRes));
      setAnimation(value(animationRes));
      setScifi(value(scifiRes));
      setGenres(value(genresRes));
      setLoadError(genresRes.status === "rejected" && trendingRes.status === "rejected");
      setCoreLoading(false);
    });

    api
      .getBannerMovie()
      .then((movie) => alive && setBanner(movie))
      .catch(() => {});

    return () => {
      alive = false;
    };
  }, [reloadKey]);

  useEffect(() => {
    let alive = true;
    setRecsLoading(true);
    api
      .getPersonalized(currentUser?.id, 10)
      .then((movies) => {
        if (alive) setPersonalized(movies || []);
      })
      .catch((error) => {
        console.error("Lỗi tải gợi ý:", error);
        if (alive) setPersonalized([]);
      })
      .finally(() => {
        if (alive) setRecsLoading(false);
      });

    return () => {
      alive = false;
    };
  }, [currentUser?.id, recsVersion]);

  useEffect(() => {
    const keyword = query.trim();
    if (!keyword) {
      setSearchResults([]);
      setSearchLoading(false);
      return undefined;
    }

    let cancelled = false;
    setSearchLoading(true);
    const timer = window.setTimeout(() => {
      api
        .searchMovies(keyword, currentUser?.id)
        .then((movies) => {
          if (!cancelled) setSearchResults(movies || []);
        })
        .catch((error) => {
          console.error("Lỗi tìm kiếm:", error);
          if (!cancelled) setSearchResults([]);
        })
        .finally(() => {
          if (!cancelled) setSearchLoading(false);
        });
    }, 280);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [query, currentUser?.id]);

  useEffect(() => {
    if (!activeGenre) {
      setGenreMovies([]);
      return undefined;
    }

    let cancelled = false;
    setGenreLoading(true);
    api
      .getMoviesByGenre(activeGenre.id, currentUser?.id)
      .then((movies) => {
        if (!cancelled) setGenreMovies(movies || []);
      })
      .catch((error) => {
        console.error("Lỗi tải thể loại:", error);
        if (!cancelled) setGenreMovies([]);
      })
      .finally(() => {
        if (!cancelled) setGenreLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [activeGenre, currentUser?.id]);

  const heroMovies = useMemo(() => {
    const withBackdrop = trending.filter((movie) => movie.backdrop_url);
    if (withBackdrop.length > 0) return withBackdrop.slice(0, 5);
    if (banner?.backdrop_url) return [banner];
    return trending.slice(0, 1);
  }, [trending, banner]);

  const scrollToSection = (id) => {
    const scroll = () => {
      document.getElementById(id)?.scrollIntoView({ behavior: scrollBehavior(), block: "start" });
    };
    if (browseMode) {
      setQuery("");
      setActiveGenre(null);
      window.setTimeout(scroll, 90);
    } else {
      scroll();
    }
  };

  const handleHome = () => {
    setQuery("");
    setActiveGenre(null);
    window.setTimeout(
      () => window.scrollTo({ top: 0, behavior: scrollBehavior() }),
      browseMode ? 90 : 0,
    );
  };

  const handleSearch = (value) => {
    setQuery(value);
    if (value.trim()) setActiveGenre(null);
  };

  const openGenre = (genre) => {
    setQuery("");
    setActiveGenre(genre);
    window.scrollTo({ top: 0, behavior: "auto" });
  };

  const clearBrowse = () => {
    setQuery("");
    setActiveGenre(null);
  };

  const isGuest = !currentUser;
  const searchLimit = 60;
  const visibleSearchResults = searchResults.slice(0, searchLimit);

  return (
    <>
      <a className="skip-link" href="#main-content">
        Bỏ qua tới nội dung chính
      </a>

      <Navbar
        currentUser={currentUser}
        onLogout={onLogout}
        onOpenLogin={onOpenLogin}
        searchQuery={query}
        onSearch={handleSearch}
        onHome={handleHome}
        onNavigate={scrollToSection}
      />

      <main id="main-content">
        {browseMode ? (
          <div className="browse">
            <button type="button" className="back-link" onClick={clearBrowse}>
              <Icon name="arrow-left" size={17} />
              Trang chủ
            </button>

            <header className="browse-head">
              <div>
                <p className="eyebrow">
                  {browseMode === "search" ? "Tìm kiếm" : "Thể loại"}
                </p>
                <h1 className="browse-title">
                  {browseMode === "search" ? `Kết quả cho “${query.trim()}”` : activeGenre.name}
                </h1>
              </div>
              <p className="browse-count" aria-live="polite">
                {searchLoading || genreLoading
                  ? "Đang tải…"
                  : browseMode === "search"
                    ? `${searchResults.length} phim${
                        searchResults.length > searchLimit ? ` · hiển thị ${searchLimit} đầu` : ""
                      }`
                    : `${genreMovies.length} phim`}
              </p>
            </header>

            {searchLoading || genreLoading ? (
              <GridSkeleton />
            ) : (browseMode === "search" ? visibleSearchResults : genreMovies).length > 0 ? (
              <div className="movie-grid">
                {(browseMode === "search" ? visibleSearchResults : genreMovies).map((movie) => (
                  <MovieCard key={movie.id} movie={movie} />
                ))}
              </div>
            ) : (
              <BrowseEmpty query={browseMode === "search" ? query.trim() : ""} />
            )}
          </div>
        ) : (
          <>
            <Hero movies={heroMovies} loading={coreLoading} onExplore={() => scrollToSection("for-you")} />

            <div className="home-body">
              {loadError ? (
                <div className="notice" role="alert">
                  <span className="notice-icon">
                    <Icon name="info" size={22} />
                  </span>
                  <div>
                    <strong>Chưa kết nối được máy chủ gợi ý.</strong>
                    <p>
                      Hãy chắc chắn backend FastAPI đang chạy tại <code>127.0.0.1:8000</code> rồi thử
                      lại.
                    </p>
                  </div>
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={() => setReloadKey((key) => key + 1)}
                  >
                    Thử lại
                  </button>
                </div>
              ) : null}

              {genres.length > 0 ? (
                <section className="discover-strip" id="discover" aria-labelledby="discover-title">
                  <div className="discover-heading">
                    <p className="eyebrow">Thư viện</p>
                    <h2 className="discover-title" id="discover-title">
                      Khám phá theo thể loại
                    </h2>
                  </div>
                  <div className="chip-row discover-chips">
                    {genres.map((genre) => (
                      <button
                        key={genre.id}
                        type="button"
                        className="chip chip-action"
                        onClick={() => openGenre(genre)}
                      >
                        {genre.name}
                      </button>
                    ))}
                  </div>
                </section>
              ) : null}

              <MovieRow
                id="for-you"
                eyebrow={currentUser ? `Dành riêng cho ${displayName(currentUser)}` : "Phổ biến nhất"}
                title="Gợi ý cho bạn"
                subtitle={
                  currentUser
                    ? "Dựa trên những phim bạn đã chấm điểm — càng xem, gợi ý càng hiểu gu."
                    : "Bắt đầu với những lựa chọn được yêu thích nhất. Đăng nhập để nhận gợi ý riêng."
                }
                movies={personalized}
                loading={recsLoading}
              />

              <MovieRow
                id="trending"
                eyebrow="Bảng xếp hạng"
                title="Top 10 thịnh hành"
                subtitle="Những bộ phim được xem nhiều nhất tuần này."
                movies={trending}
                loading={coreLoading}
                ranked
              />

              <MovieRow
                id="action"
                eyebrow="Hành động"
                title="Hành động dồn dập"
                subtitle="Nhịp độ nhanh, kỹ xảo mãn nhãn và những pha hành động khó quên."
                movies={action}
                loading={coreLoading}
              />

              <MovieRow
                id="animation"
                eyebrow="Hoạt hình"
                title="Hoạt hình & Anime"
                subtitle="Những thế giới được vẽ tay, dành cho mọi lứa tuổi."
                movies={animation}
                loading={coreLoading}
              />

              <MovieRow
                id="scifi"
                eyebrow="Viễn tưởng"
                title="Khoa học viễn tưởng"
                subtitle="Những câu chuyện vượt ra ngoài giới hạn của hiện tại."
                movies={scifi}
                loading={coreLoading}
              />

              {isGuest ? (
                <section className="cta-band" aria-labelledby="cta-title">
                  <div className="cta-copy">
                    <p className="eyebrow">Cá nhân hoá</p>
                    <h2 className="cta-title" id="cta-title">
                      Mỗi ngôi sao bạn chấm,
                      <br />
                      gu phim của bạn rõ hơn.
                    </h2>
                    <p className="cta-text">
                      Đăng nhập để lưu đánh giá, danh sách phim và để hệ gợi ý học đúng sở thích
                      của bạn.
                    </p>
                  </div>
                  <div className="cta-actions">
                    <button type="button" className="btn btn-primary" onClick={onOpenLogin}>
                      <Icon name="sparkles" size={17} />
                      Tạo gu phim của bạn
                    </button>
                    <span className="cta-note">Miễn phí · Chỉ mất một phút</span>
                  </div>
                </section>
              ) : null}
            </div>
          </>
        )}
      </main>

      <Footer />
    </>
  );
}
