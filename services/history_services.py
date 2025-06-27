from datetime import datetime
from ..database.mongo_handler import MongoDBHandler

class HistoryService:
    def __init__(self):
        self.db_handler = MongoDBHandler()

    async def save_conversation(self, session_id: str, user_query: str, bot_response: str, metadata: dict = None):
        """Save conversation to database"""
        conversation = {
            "session_id": session_id,
            "user_query": user_query,
            "bot_response": bot_response,
            "timestamp": datetime.utcnow(),
            "metadata": metadata or {}
        }
        return self.db_handler.insert_conversation(conversation)

    async def get_session_history(self, session_id: str, limit: int = 100) -> list:
        """Retrieve conversation history for a session"""
        return self.db_handler.get_conversations_by_session(session_id, limit)

    async def update_metadata(self, session_id: str, query: str, metadata: dict) -> bool:
        """Update metadata for a specific query"""
        return self.db_handler.update_conversation_metadata(session_id, query, metadata)

    async def clear_session_history(self, session_id: str) -> int:
        """Clear all history for a session"""
        return self.db_handler.delete_session_history(session_id)