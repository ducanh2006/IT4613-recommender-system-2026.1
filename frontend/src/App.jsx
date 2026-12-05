import React, { useEffect, useRef, useState } from "react";
import HomePage from "./components/HomePage";
import WatchPage from "./components/WatchPage";
import LoginPage from "./components/LoginPage";

const HOME_TITLE = "CineVerse — Rạp phim của riêng bạn";

function parseHash() {
  const match = window.location.hash.match(/^#\/watch\/(\d+)/);
  if (match) {
    return { name: "watch", movieId: Number(match[1]) };
  }
  return { name: "home" };
}

function sanitizeUser(user) {
  if (!user || typeof user !== "object") return null;
  // Backend trả cả hash mật khẩu; không bao giờ lưu trường này vào localStorage.
  const { password: _password, ...safeUser } = user;
  return safeUser;
}

function readSavedUser() {
  try {
    const saved = localStorage.getItem("recsys_user");
    return saved ? sanitizeUser(JSON.parse(saved)) : null;
  } catch {
    return null;
  }
}

export default function App() {
  const [currentUser, setCurrentUser] = useState(readSavedUser);
  const [showLogin, setShowLogin] = useState(false);
  const [route, setRoute] = useState(parseHash);
  const [recsVersion, setRecsVersion] = useState(0);
  const previousRoute = useRef(route);

  useEffect(() => {
    const onHashChange = () => setRoute(parseHash());
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  useEffect(() => {
    if (previousRoute.current.name !== route.name) {
      window.scrollTo({ top: 0, behavior: "auto" });
      previousRoute.current = route;
    }
    if (route.name === "home" && !showLogin) {
      document.title = HOME_TITLE;
    }
  }, [route, showLogin]);

  useEffect(() => {
    if (showLogin) document.title = "Đăng nhập — CineVerse";
  }, [showLogin]);

  const handleLoginSuccess = (user) => {
    const safeUser = sanitizeUser(user);
    setCurrentUser(safeUser);
    setShowLogin(false);
    try {
      localStorage.setItem("recsys_user", JSON.stringify(safeUser));
    } catch {
      /* localStorage có thể bị chặn — phiên vẫn dùng được trong tab hiện tại */
    }
  };

  const handleGuestAccess = () => {
    setShowLogin(false);
  };

  const handleLogout = () => {
    setCurrentUser(null);
    setShowLogin(false);
    try {
      localStorage.removeItem("recsys_user");
    } catch {
      /* bỏ qua */
    }
  };

  const goHome = () => {
    if (window.location.hash !== "#/" && window.location.hash !== "") {
      window.location.hash = "#/";
    } else {
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  };

  if (showLogin) {
    return (
      <LoginPage
        onLoginSuccess={handleLoginSuccess}
        onGuestAccess={handleGuestAccess}
        onBackToMovies={() => setShowLogin(false)}
      />
    );
  }

  if (route.name === "watch") {
    return (
      <WatchPage
        movieId={route.movieId}
        currentUser={currentUser}
        onBack={goHome}
        onOpenLogin={() => setShowLogin(true)}
        onLogout={handleLogout}
        onRatingSaved={() => setRecsVersion((version) => version + 1)}
      />
    );
  }

  return (
    <HomePage
      currentUser={currentUser}
      onOpenLogin={() => setShowLogin(true)}
      onLogout={handleLogout}
      recsVersion={recsVersion}
    />
  );
}
