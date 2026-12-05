import React, { useEffect, useRef, useState } from "react";
import Icon, { BrandMark } from "./Icon";

const NAV_LINKS = [
  { id: "for-you", label: "Gợi ý" },
  { id: "trending", label: "Thịnh hành" },
  { id: "discover", label: "Thể loại" },
];

function getDisplayName(user) {
  if (!user) return "";
  const name = user.full_name || user.username || "";
  return name.split(" (")[0];
}

function getInitials(user) {
  const name = getDisplayName(user);
  return name
    .split(" ")
    .filter(Boolean)
    .slice(0, 2)
    .map((part) => part[0]?.toUpperCase())
    .join("");
}

export default function Navbar({
  currentUser,
  onLogout,
  onOpenLogin,
  searchQuery,
  onSearch,
  onHome,
  onNavigate,
}) {
  const [scrolled, setScrolled] = useState(false);
  const [searchOpen, setSearchOpen] = useState(false);
  const inputRef = useRef(null);

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 24);
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  useEffect(() => {
    if (searchQuery) setSearchOpen(true);
  }, [searchQuery]);

  useEffect(() => {
    if (searchOpen) inputRef.current?.focus();
  }, [searchOpen]);

  useEffect(() => {
    const onKeyDown = (event) => {
      const isShortcut = (event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k";
      if (isShortcut) {
        event.preventDefault();
        setSearchOpen(true);
        requestAnimationFrame(() => inputRef.current?.focus());
      }
      if (event.key === "Escape" && document.activeElement === inputRef.current) {
        onSearch("");
        setSearchOpen(false);
        inputRef.current?.blur();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onSearch]);

  const closeSearch = () => {
    onSearch("");
    setSearchOpen(false);
  };

  const handleHomeClick = () => {
    setSearchOpen(false);
    onHome?.();
  };

  const handleSectionClick = (id) => {
    setSearchOpen(false);
    onNavigate?.(id);
  };

  return (
    <header className={`navbar ${scrolled ? "is-scrolled" : ""}`}>
      <div className="navbar-inner">
        <button
          type="button"
          className="brand"
          onClick={handleHomeClick}
          aria-label="CineVerse — về trang chủ"
        >
          <span className="brand-mark">
            <BrandMark size={28} />
          </span>
          <span className="brand-text">
            <span className="brand-word">CINE<span>VERSE</span></span>
            <span className="brand-tag">Hệ gợi ý phim · IT4613</span>
          </span>
        </button>

        <nav className="nav-links" aria-label="Điều hướng chính">
          <button type="button" className="nav-link is-active" onClick={handleHomeClick}>
            Trang chủ
          </button>
          {NAV_LINKS.map((link) => (
            <button
              key={link.id}
              type="button"
              className="nav-link"
              onClick={() => handleSectionClick(link.id)}
            >
              {link.label}
            </button>
          ))}
        </nav>

        <div className="nav-actions">
          <button
            type="button"
            className="icon-btn mobile-search-toggle"
            onClick={() => (searchOpen ? closeSearch() : setSearchOpen(true))}
            aria-label={searchOpen ? "Đóng tìm kiếm" : "Mở tìm kiếm"}
            aria-expanded={searchOpen}
          >
            <Icon name={searchOpen ? "x" : "search"} size={19} />
          </button>

          <label className={`search-field ${searchOpen ? "is-open" : ""}`}>
            <Icon name="search" size={17} />
            <input
              ref={inputRef}
              id="site-search"
              type="search"
              value={searchQuery}
              onChange={(event) => onSearch(event.target.value)}
              placeholder="Tìm phim…"
              aria-label="Tìm kiếm phim"
              autoComplete="off"
            />
            {searchQuery ? (
              <button
                type="button"
                className="search-clear"
                onClick={closeSearch}
                aria-label="Xoá nội dung tìm kiếm"
              >
                <Icon name="x" size={14} />
              </button>
            ) : (
              <kbd className="search-kbd">⌘K</kbd>
            )}
          </label>

          {currentUser ? (
            <div className="user-area">
              <div className="user-chip" title={getDisplayName(currentUser)}>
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
                  <span className="avatar-initials">{getInitials(currentUser)}</span>
                </span>
                <span className="user-name">{getDisplayName(currentUser)}</span>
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
              className="btn btn-primary btn-sm nav-login"
              onClick={onOpenLogin}
              aria-label="Đăng nhập"
            >
              <Icon name="user" size={16} />
              <span className="nav-login-label">Đăng nhập</span>
            </button>
          )}
        </div>
      </div>
    </header>
  );
}
