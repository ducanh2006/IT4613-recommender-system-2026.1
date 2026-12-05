import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api import auth, movies, recommendations, interactions, users
from .database import get_db_connection


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm the lazy ML-1M service without blocking startup or importing torch."""
    if os.environ.get("RECSYS_ENGINE", "auto").strip().lower() != "legacy":
        service = recommendations.ml1m_service
        con = get_db_connection()
        try:
            ready = service.is_ready(con)
        finally:
            con.close()
        if ready:
            threading.Thread(target=service.warmup, daemon=True).start()
    yield


app = FastAPI(
    title="Netflix Movie Recommender System (IT4613)",
    description="Hệ thống gợi ý phim trực tuyến phong cách Netflix - Môn học IT4613 Hệ Gợi Ý",
    version="1.0.0",
    lifespan=lifespan,
)

# Cấu hình CORS để Frontend ReactJS (Vite) có thể gọi API mà không bị chặn
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Đăng ký các router API
app.include_router(auth.router)
app.include_router(movies.router)
app.include_router(recommendations.router)
app.include_router(interactions.router)
app.include_router(users.router)

@app.get("/")
def root():
    return {
        "message": "Chào mừng đến với API Hệ gợi ý phim IT4613!",
        "docs_url": "/docs",
        "status": "online"
    }
