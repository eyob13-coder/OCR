"""Auth routes: self-service signup and login that issue/return the API key."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import select

from ..config import ApiSettings
from ..deps import get_db
from ..models import User
from ..schemas import ApiKeyResponse, LoginRequest, SignupRequest
from ..security import generate_api_key, hash_api_key, hash_password, verify_password

router = APIRouter(prefix="/v1/auth", tags=["auth"])


def _key_response(user: User, api_key: str, settings: ApiSettings) -> ApiKeyResponse:
    return ApiKeyResponse(
        email=user.email,
        api_key=api_key,
        daily_limit=settings.rate_limit_daily,
        hourly_limit=settings.rate_limit_hourly,
    )


def _create_user(request: Request, email: str, password: str) -> tuple[User, str]:
    database = request.app.state.db
    settings = request.app.state.settings
    api_key = generate_api_key()
    user = User(
        email=email.lower(),
        password_hash=hash_password(password),
        api_key_hash=hash_api_key(api_key),
    )
    with database.session() as session:
        existing = session.scalar(select(User).where(User.email == user.email))
        if existing is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An account with this email already exists. Log in to retrieve your key.",
            )
        session.add(user)
        session.commit()
        session.refresh(user)
    return user, api_key


@router.post("/signup", response_model=ApiKeyResponse, status_code=status.HTTP_201_CREATED)
def signup(payload: SignupRequest, request: Request) -> ApiKeyResponse:
    """Create an account. The API key is shown once - store it safely."""
    user, api_key = _create_user(request, payload.email, payload.password)
    return _key_response(user, api_key, request.app.state.settings)


@router.post("/login", response_model=ApiKeyResponse)
def login(payload: LoginRequest, request: Request, db=Depends(get_db)) -> ApiKeyResponse:
    """Log in to retrieve your API key again."""
    user = db.scalar(select(User).where(User.email == payload.email.lower()))
    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )
    # The raw key was only shown at signup; re-issue deterministically is not
    # possible from the hash, so rotate to a fresh key on each login.
    api_key = generate_api_key()
    user.api_key_hash = hash_api_key(api_key)
    db.add(user)
    db.commit()
    return _key_response(user, api_key, request.app.state.settings)
