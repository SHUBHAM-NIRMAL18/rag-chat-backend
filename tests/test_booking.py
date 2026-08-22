import pytest
from unittest.mock import AsyncMock, MagicMock
from sqlalchemy.ext.asyncio import AsyncSession
from app.services.booking import BookingService
from app.schemas.booking import BookingSlots


@pytest.mark.asyncio
async def test_booking_extraction_complete():
    mock_llm = MagicMock()
    mock_llm.generate_json = AsyncMock(
        return_value={
            "is_booking_intent": True,
            "name": "Alice Johnson",
            "email": "alice@example.com",
            "date": "2026-09-01",
            "time": "14:00",
        }
    )

    service = BookingService(llm=mock_llm)
    result = await service.extract_slots_from_conversation(
        current_message="I would like to book my interview for Sep 1 at 2pm. My email is alice@example.com and name is Alice Johnson.",
        conversation_history=[],
    )

    assert result.is_booking_intent is True
    assert result.is_complete is True
    assert len(result.missing_fields) == 0
    assert result.slots.name == "Alice Johnson"
    assert result.slots.email == "alice@example.com"
    assert result.slots.date == "2026-09-01"
    assert result.slots.time == "14:00"


@pytest.mark.asyncio
async def test_booking_extraction_partial():
    mock_llm = MagicMock()
    mock_llm.generate_json = AsyncMock(
        return_value={
            "is_booking_intent": True,
            "name": "Bob Smith",
            "email": None,
            "date": None,
            "time": None,
        }
    )

    service = BookingService(llm=mock_llm)
    result = await service.extract_slots_from_conversation(
        current_message="Hi, I am Bob Smith and I want to schedule an interview.",
        conversation_history=[],
    )

    assert result.is_booking_intent is True
    assert result.is_complete is False
    assert set(result.missing_fields) == {"email", "date", "time"}
    assert result.message is not None
    assert "email" in result.message


@pytest.mark.asyncio
async def test_booking_fast_intent_bypass():
    mock_llm = MagicMock()
    mock_llm.generate_json = AsyncMock()

    service = BookingService(llm=mock_llm)
    # A purely informational query with no booking signals
    result = await service.extract_slots_from_conversation(
        current_message="What is the architecture of FastAPI and Qdrant in this repository?",
        conversation_history=[],
    )

    assert result.is_booking_intent is False
    assert result.is_complete is False
    # LLM should not even be invoked on fast bypass
    mock_llm.generate_json.assert_not_called()


@pytest.mark.asyncio
async def test_booking_save_and_conflict():
    mock_db = AsyncMock(spec=AsyncSession)
    mock_db.add = MagicMock()
    mock_db.commit = AsyncMock()
    mock_db.refresh = AsyncMock()
    
    # Mock slot availability returning 0 (available)
    mock_exec = MagicMock()
    mock_exec.scalar = MagicMock(return_value=0)
    mock_db.execute = AsyncMock(return_value=mock_exec)

    service = BookingService()
    slots = BookingSlots(
        name="Charlie Brown",
        email="charlie@example.com",
        date="2026-09-20",
        time="10:00 AM",
    )

    booking = await service.save_booking(
        db=mock_db,
        session_id="session-123",
        slots=slots,
    )

    assert booking.name == "Charlie Brown"
    assert booking.email == "charlie@example.com"
    assert booking.session_id == "session-123"
    assert booking.status == "CONFIRMED"
    mock_db.add.assert_called_once()
    mock_db.commit.assert_awaited_once()

    # Now test conflict (slot already taken -> returns count > 0)
    mock_exec_conflict = MagicMock()
    mock_exec_conflict.scalar = MagicMock(return_value=1)
    mock_db.execute = AsyncMock(return_value=mock_exec_conflict)

    with pytest.raises(ValueError, match="already booked"):
        await service.save_booking(
            db=mock_db,
            session_id="session-456",
            slots=slots,
        )
