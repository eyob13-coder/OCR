"""Pydantic schemas for API requests and responses."""

from __future__ import annotations

from pydantic import BaseModel, EmailStr, Field


class SignupRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class ApiKeyResponse(BaseModel):
    email: str
    api_key: str
    daily_limit: int
    hourly_limit: int


class OcrResult(BaseModel):
    text: str
    engine: str
    language: str
    duration_ms: int
    remaining_today: int


class EngineStatus(BaseModel):
    name: str
    available: bool
    detail: str | None = None


class HealthResponse(BaseModel):
    status: str
    version: str
    engines: list[EngineStatus]
