import re
from typing import Optional, List
import uuid
from datetime import datetime
from enum import Enum
from pydantic import BaseModel, Field, ConfigDict, field_validator

# Standard RFC 5322 compliant simplified email regex
EMAIL_REGEX = re.compile(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$")


class BookingStatus(str, Enum):
    PENDING = "PENDING"
    CONFIRMED = "CONFIRMED"
    CANCELLED = "CANCELLED"


class BookingSlots(BaseModel):
    name: Optional[str] = Field(None, max_length=100, description="Full name of the candidate/user")
    email: Optional[str] = Field(None, max_length=255, description="Email address of the candidate/user")
    date: Optional[str] = Field(None, max_length=50, description="Requested date (e.g. YYYY-MM-DD or readable date)")
    time: Optional[str] = Field(None, max_length=50, description="Requested time (e.g. HH:MM or readable time)")

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        if not cleaned:
            return None
        if len(cleaned) < 2:
            raise ValueError("Name must be at least 2 characters long.")
        return cleaned

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip().lower()
        if not cleaned:
            return None
        if not EMAIL_REGEX.match(cleaned):
            raise ValueError(f"'{cleaned}' is not a valid email address.")
        return cleaned

    @field_validator("date", "time")
    @classmethod
    def validate_strings(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        return cleaned if cleaned else None


class BookingExtractionResult(BaseModel):
    is_booking_intent: bool = False
    slots: BookingSlots = Field(default_factory=BookingSlots)
    is_complete: bool = False
    missing_fields: List[str] = []
    message: Optional[str] = None


class BookingResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    session_id: str
    name: str
    email: str
    booking_date: str
    booking_time: str
    status: str
    created_at: datetime


class BookingListResponse(BaseModel):
    total: int
    bookings: List[BookingResponse]
