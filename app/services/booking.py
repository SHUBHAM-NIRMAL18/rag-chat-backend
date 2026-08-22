import re
from typing import List, Dict, Any, Optional
import uuid
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from app.core.logging import get_logger
from app.models.booking import Booking
from app.services.llm import GeminiLLMService, llm_service
from app.schemas.booking import BookingSlots, BookingExtractionResult, BookingStatus

logger = get_logger(__name__)


class BookingService:
    def __init__(self, llm: Optional[GeminiLLMService] = None):
        self.llm = llm or llm_service
        self.booking_keywords = {
            "book", "booking", "schedule", "interview", "appointment",
            "slot", "calendar", "meeting", "reschedule", "availab",
        }

    def has_booking_intent_signals(
        self,
        current_message: str,
        conversation_history: List[Dict[str, Any]],
    ) -> bool:
        """Fast heuristic pre-filter to detect booking signals before invoking LLM."""
        msg_lower = current_message.lower()

        # Direct keyword check
        for kw in self.booking_keywords:
            if kw in msg_lower:
                return True

        # Email or date/time pattern signals (likely responding with slots)
        if "@" in current_message or re.search(r"\b\d{1,2}:\d{2}\b|\b\d{1,2}(?:am|pm)\b|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b", msg_lower):
            return True

        # Check if assistant's last message was prompting for booking information
        if conversation_history:
            last_msg = conversation_history[-1]
            if last_msg.get("role") == "assistant":
                last_content = last_msg.get("content", "").lower()
                if any(k in last_content for k in ["interview", "booking", "missing information", "date and time", "slot"]):
                    return True

        return False

    async def extract_slots_from_conversation(
        self,
        current_message: str,
        conversation_history: List[Dict[str, Any]],
    ) -> BookingExtractionResult:
        # Fast path: bypass LLM if message has zero booking intent indicators
        if not self.has_booking_intent_signals(current_message, conversation_history):
            return BookingExtractionResult(is_booking_intent=False)

        system_instruction = (
            "You are an interview booking assistant analyzer. "
            "Analyze the conversation and determine if the user wants to schedule/book an interview. "
            "Extract 4 required slot fields: name, email, date, time. "
            "If any field has not been provided yet, set its value to null. "
            "Return a strictly valid JSON object with the following schema:\n"
            "{\n"
            '  "is_booking_intent": boolean,\n'
            '  "name": string or null,\n'
            '  "email": string or null,\n'
            '  "date": string or null,\n'
            '  "time": string or null\n'
            "}"
        )

        history_lines = [f"{t.get('role', 'user')}: {t.get('content', '')}" for t in conversation_history]
        history_lines.append(f"user: {current_message}")
        full_transcript = "\n".join(history_lines)

        prompt = f"""Transcript:
{full_transcript}

Extract interview booking intent and slots in JSON:"""

        raw_json = await self.llm.generate_json(prompt=prompt, system_instruction=system_instruction)

        is_intent = bool(raw_json.get("is_booking_intent", False))
        name = raw_json.get("name")
        email = raw_json.get("email")
        date = raw_json.get("date")
        time = raw_json.get("time")

        slots = BookingSlots(name=name, email=email, date=date, time=time)

        missing = []
        if not name:
            missing.append("name")
        if not email:
            missing.append("email")
        if not date:
            missing.append("date")
        if not time:
            missing.append("time")

        is_complete = is_intent and len(missing) == 0
        message = None

        if is_intent and not is_complete:
            missing_str = ", ".join(missing)
            message = f"I'd be glad to help book your interview! Please provide the missing information: {missing_str}."

        return BookingExtractionResult(
            is_booking_intent=is_intent,
            slots=slots,
            is_complete=is_complete,
            missing_fields=missing,
            message=message,
        )

    async def is_slot_available(
        self,
        db: AsyncSession,
        booking_date: str,
        booking_time: str,
    ) -> bool:
        """Check if a slot is already booked and confirmed."""
        query = select(func.count(Booking.id)).where(
            Booking.booking_date == booking_date,
            Booking.booking_time == booking_time,
            Booking.status == BookingStatus.CONFIRMED.value,
        )
        count = (await db.execute(query)).scalar() or 0
        return count == 0

    async def save_booking(
        self,
        db: AsyncSession,
        session_id: str,
        slots: BookingSlots,
    ) -> Booking:
        from datetime import datetime, timezone, date as dt_date

        if not slots.name or len(slots.name.strip()) < 2:
            raise ValueError("A valid full name (at least 2 characters) is required for booking.")

        if not slots.email or "@" not in slots.email:
            raise ValueError("A valid email address is required for booking.")

        booking_date = (slots.date or "").strip()
        booking_time = (slots.time or "").strip()

        if not booking_date:
            raise ValueError("A booking date is required.")
        if not booking_time:
            raise ValueError("A booking time is required.")

        # If date is in ISO format YYYY-MM-DD, validate it's not in the past
        iso_match = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", booking_date)
        if iso_match:
            try:
                parsed_d = dt_date(int(iso_match.group(1)), int(iso_match.group(2)), int(iso_match.group(3)))
                today = datetime.now(timezone.utc).date()
                if parsed_d < today:
                    raise ValueError(f"Cannot book an interview for a past date ({booking_date}). Please choose a future date.")
            except ValueError as val_err:
                if "Cannot book" in str(val_err):
                    raise
                raise ValueError(f"Invalid booking date ({booking_date}).")

        # Check for slot collisions
        available = await self.is_slot_available(db, booking_date, booking_time)
        if not available:
            raise ValueError(f"The slot on {booking_date} at {booking_time} is already booked. Please choose another time.")

        booking = Booking(
            id=uuid.uuid4(),
            session_id=session_id,
            name=slots.name.strip(),
            email=slots.email.strip().lower(),
            booking_date=booking_date,
            booking_time=booking_time,
            status=BookingStatus.CONFIRMED.value,
            created_at=datetime.now(timezone.utc),
        )
        db.add(booking)
        await db.commit()
        await db.refresh(booking)
        logger.info(f"Confirmed booking created: ID {booking.id} for {booking.name} on {booking.booking_date} at {booking.booking_time}")
        return booking


booking_service = BookingService()
