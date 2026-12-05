import React from "react";
import { BrandMark } from "./Icon";
import { scrollBehavior } from "../utils/motion";

export default function Footer() {
  const year = new Date().getFullYear();

  return (
    <footer className="site-footer">
      <div className="footer-brand">
        <span className="footer-mark">
          <BrandMark size={26} />
        </span>
        <div>
          <p className="footer-wordmark">CineVerse</p>
          <p className="footer-tagline">Rạp phim của riêng bạn.</p>
        </div>
      </div>

      <p className="footer-note">
        <span>Đồ án IT4613 — Hệ gợi ý phim · Dữ liệu MovieLens</span>
        <span className="footer-dot" aria-hidden="true" />
        <span>{year}</span>
      </p>

      <div className="footer-links">
        <a href="http://127.0.0.1:8000/docs" target="_blank" rel="noreferrer">
          API Docs
        </a>
        <button type="button" onClick={() => window.scrollTo({ top: 0, behavior: scrollBehavior() })}>
          Lên đầu trang
        </button>
      </div>
    </footer>
  );
}
