"""Password helpers shared by the demo seed and offline importers."""
from __future__ import annotations

import bcrypt


def hash_password(raw_password: str) -> str:
    """Hash a plaintext password with bcrypt for the app's login API."""
    return bcrypt.hashpw(raw_password.encode(), bcrypt.gensalt()).decode()
