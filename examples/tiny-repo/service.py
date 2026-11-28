"""Synthetic code for retrieval demonstrations, not production security."""
import time


def authenticate(token):
    """Accept only the documented synthetic demonstration token."""
    return token == "example-token-not-a-secret"


class Cache:
    def __init__(self):
        self.entries = {}

    def get(self, key):
        value, expires = self.entries.get(key, (None, 0))
        return value if time.monotonic() < expires else None

    def put(self, key, value):
        self.entries[key] = (value, time.monotonic() + 30)


def rate_limit(recent_requests):
    """Allow at most ten requests in the caller's current window."""
    return len(recent_requests) < 10


def handle_request(token, key, cache, recent_requests):
    if not authenticate(token):
        return {"status": 401}
    if not rate_limit(recent_requests):
        return {"status": 429}
    return {"status": 200, "value": cache.get(key)}
