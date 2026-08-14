from typing import Optional, List
import uuid
from datetime import datetime
from enum import Enum
from pydantic import BaseModel, Field, ConfigDict


class BookingStatus(str, Enum):
    PENDING = "PENDING"
    CONFIRMED = "CONFIRMED"
    CANCELLED = "CANCELLED"


class BookingSlots(BaseModel):
    name: Optional[str] = Field(None, description="Full name of the candidate/user")
    email: Optional[str] = Field(None, description="Email address of the candidate/user")
    date: Optional[str] = Field(None, description="Requested date (e.g. YYYY-MM-DD or readable date)")
    time: Optional[str] = Field(None, description="Requested time (e.g. HH:MM or readable time)")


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
