from typing import List, Dict, Any, Optional
import uuid
from sqlalchemy.ext.asyncio import AsyncSession
from app.core.logging import get_logger
from app.models.booking import Booking
from app.services.llm import GeminiLLMService, llm_service
from app.schemas.booking import BookingSlots, BookingExtractionResult, BookingStatus

logger = get_logger(__name__)


class BookingService:
    def __init__(self, llm: Optional[GeminiLLMService] = None):
        self.llm = llm or llm_service

    async def extract_slots_from_conversation(
        self,
        current_message: str,
        conversation_history: List[Dict[str, Any]],
    ) -> BookingExtractionResult:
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

    async def save_booking(
        self,
        db: AsyncSession,
        session_id: str,
        slots: BookingSlots,
    ) -> Booking:
        from datetime import datetime, timezone
        booking = Booking(
            id=uuid.uuid4(),
            session_id=session_id,
            name=slots.name or "Unknown",
            email=slots.email or "unknown@example.com",
            booking_date=slots.date or "TBD",
            booking_time=slots.time or "TBD",
            status=BookingStatus.CONFIRMED.value,
            created_at=datetime.now(timezone.utc),
        )
        db.add(booking)
        await db.commit()
        await db.refresh(booking)
        logger.info(f"Confirmed booking created: ID {booking.id} for {booking.name} on {booking.booking_date} at {booking.booking_time}")
        return booking


booking_service = BookingService()
