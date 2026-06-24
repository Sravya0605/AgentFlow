"""
MongoDB connection handling.

A single MongoClient is created lazily and reused across the application.
"""

from functools import lru_cache

from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.database import Database

from app.config import settings


@lru_cache(maxsize=1)
def get_client() -> MongoClient:
    return MongoClient(settings.mongodb_uri)


def get_db() -> Database:
    return get_client()[settings.mongodb_db_name]


def get_runs_collection() -> Collection:
    db = get_db()
    collection = db["runs"]
    collection.create_index("run_id", unique=True)
    return collection
