from collections import deque
from datetime import datetime, timezone
from secrets import token_urlsafe
from threading import Lock


class HistoryService:
    def __init__(self):
        self.entries = deque(maxlen=100)
        self.lock = Lock()

    def add_entry(self, session, question, result):
        with self.lock:
            if not session or not any(key == session for key, _ in self.entries):
                session = token_urlsafe(32)
            entry = dict(result, question=question, timestamp=datetime.now(timezone.utc).isoformat())
            self.entries.appendleft((session, entry))
            return session

    def get_history(self, session, limit):
        with self.lock:
            return [entry for key, entry in self.entries if key == session][:limit]


history_service = HistoryService()
