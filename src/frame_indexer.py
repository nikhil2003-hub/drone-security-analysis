"""
Frame Indexer: Stores frames with metadata and embeddings for semantic search
Hybrid approach: SQLite for metadata + ChromaDB for semantic embeddings
"""
import os
import sqlite3
import json
import tempfile
import threading
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from config import DATABASE_CONFIG


class FrameIndexer:
    """
    Hybrid indexing system for drone security frames.
    
    Storage Strategy:
    - SQLite: Metadata (timestamp, location, objects, description, threat_score)
    - ChromaDB: Semantic embeddings for similarity search (optional enhancement)
    """

    def __init__(self, db_path: str = DATABASE_CONFIG.db_path):
        """Initialize the frame indexing database"""
        self.db_path = self._resolve_db_path(db_path)
        self.conn = None
        self.db_lock = threading.RLock()
        self._initialize_database()
        
        # ChromaDB & SentenceTransformer initialization
        self.chroma_client = None
        self.chroma_collection = None
        self.embed_model = None
        
        try:
            persist_dir = Path(self.db_path).parent / "chroma_db"
            if self.db_path == ":memory:":
                persist_dir = Path(tempfile.gettempdir()) / "drone_security" / "chroma_db"
            persist_dir.mkdir(parents=True, exist_ok=True)
            self.chroma_client = chromadb.PersistentClient(path=str(persist_dir))
            self.embed_model = SentenceTransformer("all-MiniLM-L6-v2")
            self.chroma_collection = self.chroma_client.get_or_create_collection("drone_frames")
            print("✓ Initialized ChromaDB & SentenceTransformer for FrameIndexer")
        except Exception as e:
            print(f"⚠ Failed to initialize ChromaDB/SentenceTransformer: {e}")

    @staticmethod
    def _resolve_db_path(db_path: str) -> str:
        """
        Resolve a relative database path against the project root (the parent
        of the src/ folder) instead of the current working directory, so the
        same path works locally, in tests, and on Streamlit Cloud.
        """
        db_path = str(db_path)
        if db_path == ":memory:":
            return db_path
        path = Path(db_path)
        project_root = Path(__file__).resolve().parent.parent
        if not path.is_absolute():
            path = project_root / path
        # On Streamlit Cloud the repo checkout (/mount/src) is replaced on every
        # update, so a live SQLite/Chroma store inside it breaks. Keep the live
        # data in a writable temp folder; the dashboard rebuilds it from
        # results.json anyway.
        if str(project_root).startswith("/mount/src"):
            path = Path(tempfile.gettempdir()) / "drone_security" / path.name
        return str(path)

    def _connect(self, path: str) -> sqlite3.Connection:
        """Create the parent folder (if needed) and open the SQLite connection"""
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        return sqlite3.connect(path, check_same_thread=False, timeout=30)

    def _initialize_database(self):
        """Create SQLite tables for frame storage"""
        try:
            self.conn = self._connect(self.db_path)
        except (OSError, sqlite3.OperationalError) as e:
            # Read-only or missing location (e.g. hosted environments):
            # fall back to a writable temp directory instead of crashing.
            fallback = os.path.join(
                tempfile.gettempdir(), "drone_security", Path(self.db_path).name
            )
            print(f"⚠ Could not open database at {self.db_path} ({e}); "
                  f"falling back to {fallback}")
            self.db_path = fallback
            self.conn = self._connect(self.db_path)

        self.conn.row_factory = sqlite3.Row

        with self.db_lock:
            cursor = self.conn.cursor()

            # Create frames table with metadata
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS frames (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    frame_id INTEGER UNIQUE NOT NULL,
                    timestamp TEXT NOT NULL,
                    location TEXT NOT NULL,
                    description TEXT NOT NULL,
                    objects TEXT NOT NULL,
                    activity_type TEXT NOT NULL,
                    threat_score INTEGER DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    telemetry TEXT
                )
            ''')

            # Create alerts table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    frame_id INTEGER NOT NULL,
                    alert_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    threat_score INTEGER NOT NULL,
                    message TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (frame_id) REFERENCES frames(frame_id)
                )
            ''')

            # Create index on timestamp for efficient temporal queries
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_timestamp ON frames(timestamp)
            ''')

            # Create index on location for location queries
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_location ON frames(location)
            ''')

            # Create index on activity_type for activity queries
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_activity_type ON frames(activity_type)
            ''')

            self.conn.commit()
        print(f"✓ Initialized database at {self.db_path}")

    def store_frame(
        self,
        frame_id: int,
        timestamp: str,
        location: str,
        description: str,
        objects: List[str],
        activity_type: str,
        threat_score: int = 0,
        telemetry: Optional[Dict[str, Any]] = None
    ) -> int:
        """
        Store a single frame in the database
        
        Args:
            frame_id: Unique frame identifier
            timestamp: ISO format timestamp
            location: Location/area where frame was captured
            description: VLM-generated description
            objects: List of detected objects
            activity_type: Type of activity (vehicle, person, etc.)
            threat_score: Threat level 0-10
            telemetry: Optional drone telemetry data
        
        Returns:
            Database ID of inserted record
        """
        objects_json = json.dumps(objects)
        telemetry_json = json.dumps(telemetry) if telemetry else None

        with self.db_lock:
            cursor = self.conn.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO frames 
                (frame_id, timestamp, location, description, objects, activity_type, threat_score, telemetry)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (frame_id, timestamp, location, description, objects_json, activity_type, threat_score, telemetry_json))

            self.conn.commit()
            last_id = cursor.lastrowid

        # Index in ChromaDB if enabled
        if self.chroma_collection is not None and self.embed_model is not None:
            try:
                doc_str = f"Location: {location}. Description: {description}. Objects: {', '.join(objects)}. Activity: {activity_type}."
                embedding = self.embed_model.encode(doc_str).tolist()
                
                metadata = {
                    "frame_id": frame_id,
                    "timestamp": timestamp,
                    "location": location,
                    "activity_type": activity_type,
                    "threat_score": threat_score
                }
                
                self.chroma_collection.upsert(
                    ids=[str(frame_id)],
                    embeddings=[embedding],
                    metadatas=[metadata],
                    documents=[doc_str]
                )
            except Exception as e:
                print(f"⚠ Failed to store embedding in ChromaDB: {e}")

        return last_id

    def store_alert(
        self,
        frame_id: int,
        alert_type: str,
        severity: str,  # LOW, MEDIUM, HIGH, CRITICAL
        threat_score: int,
        message: str
    ) -> int:
        """
        Store an alert triggered by frame analysis
        
        Args:
            frame_id: ID of frame that triggered alert
            alert_type: Type of alert (loitering, repeat_visit, etc.)
            severity: Alert severity level
            threat_score: Threat score 1-10
            message: Human-readable alert message
        
        Returns:
            Database ID of inserted alert
        """
        with self.db_lock:
            cursor = self.conn.cursor()
            cursor.execute('''
                INSERT INTO alerts (frame_id, alert_type, severity, threat_score, message)
                VALUES (?, ?, ?, ?, ?)
            ''', (frame_id, alert_type, severity, threat_score, message))

            self.conn.commit()
            return cursor.lastrowid

    def query_by_timestamp_range(
        self,
        start_time: str,
        end_time: str
    ) -> List[Dict[str, Any]]:
        """
        Query frames within a time range
        
        Args:
            start_time: ISO format start timestamp
            end_time: ISO format end timestamp
        
        Returns:
            List of matching frames
        """
        with self.db_lock:
            cursor = self.conn.execute('''
                SELECT * FROM frames 
                WHERE timestamp BETWEEN ? AND ?
                ORDER BY timestamp
            ''', (start_time, end_time))

            return self._fetch_as_dicts(cursor)

    def query_by_location(self, location: str) -> List[Dict[str, Any]]:
        """
        Query frames by location
        
        Args:
            location: Location to filter by
        
        Returns:
            List of frames at that location
        """
        with self.db_lock:
            cursor = self.conn.execute('''
                SELECT * FROM frames 
                WHERE location = ?
                ORDER BY timestamp
            ''', (location,))

            return self._fetch_as_dicts(cursor)

    def query_by_activity_type(self, activity_type: str) -> List[Dict[str, Any]]:
        """
        Query frames by activity type
        
        Args:
            activity_type: Type of activity (vehicle, person, empty, etc.)
        
        Returns:
            List of matching frames
        """
        with self.db_lock:
            cursor = self.conn.execute('''
                SELECT * FROM frames 
                WHERE activity_type = ?
                ORDER BY timestamp
            ''', (activity_type,))

            return self._fetch_as_dicts(cursor)

    def query_by_object(self, object_keyword: str) -> List[Dict[str, Any]]:
        """
        Query frames containing a specific object keyword
        
        Args:
            object_keyword: Object to search for (e.g., "truck", "person")
        
        Returns:
            List of frames containing that object
        """
        # Since objects are stored as JSON, we need to search within the JSON
        with self.db_lock:
            cursor = self.conn.execute('''
                SELECT * FROM frames 
                WHERE objects LIKE ?
                ORDER BY timestamp
            ''', (f'%{object_keyword}%',))

            return self._fetch_as_dicts(cursor)

    def query_by_semantic_similarity(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """
        Perform semantic similarity search using ChromaDB.
        """
        if self.chroma_collection is None or self.embed_model is None:
            return []
            
        try:
            query_embedding = self.embed_model.encode(query).tolist()
            results = self.chroma_collection.query(
                query_embeddings=[query_embedding],
                n_results=limit
            )
            
            frame_ids = []
            if results and 'metadatas' in results and results['metadatas']:
                for meta_list in results['metadatas']:
                    for meta in meta_list:
                        if 'frame_id' in meta:
                            frame_ids.append(meta['frame_id'])
            
            if not frame_ids:
                return []
                
            placeholders = ",".join("?" for _ in frame_ids)
            with self.db_lock:
                cursor = self.conn.execute(
                    f"SELECT * FROM frames WHERE frame_id IN ({placeholders})",
                    frame_ids
                )
                frames = self._fetch_as_dicts(cursor)
                
                frames_map = {f['frame_id']: f for f in frames}
                sorted_frames = [frames_map[fid] for fid in frame_ids if fid in frames_map]
                return sorted_frames
        except Exception as e:
            print(f"⚠ Semantic similarity query failed: {e}")
            return []

    def get_all_alerts(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Get all alerts, most recent first"""
        with self.db_lock:
            cursor = self.conn.execute('''
                SELECT a.*, f.timestamp, f.location, f.description 
                FROM alerts a
                JOIN frames f ON a.frame_id = f.frame_id
                ORDER BY a.created_at DESC
                LIMIT ?
            ''', (limit,))

            return self._fetch_as_dicts(cursor)

    def get_alerts_by_severity(self, severity: str) -> List[Dict[str, Any]]:
        """Get alerts filtered by severity"""
        with self.db_lock:
            cursor = self.conn.execute('''
                SELECT a.*, f.timestamp, f.location, f.description 
                FROM alerts a
                JOIN frames f ON a.frame_id = f.frame_id
                WHERE a.severity = ?
                ORDER BY a.created_at DESC
            ''', (severity,))

            return self._fetch_as_dicts(cursor)

    def get_frame_count(self) -> int:
        """Get total number of stored frames"""
        with self.db_lock:
            cursor = self.conn.execute('SELECT COUNT(*) FROM frames')
            return cursor.fetchone()[0]

    def get_alert_count(self) -> int:
        """Get total number of alerts"""
        with self.db_lock:
            cursor = self.conn.execute('SELECT COUNT(*) FROM alerts')
            return cursor.fetchone()[0]

    def get_frames_for_shift_summary(self) -> List[Dict[str, Any]]:
        """Get all frames for generating shift summary"""
        with self.db_lock:
            cursor = self.conn.execute('SELECT * FROM frames ORDER BY timestamp')
            return self._fetch_as_dicts(cursor)

    def _fetch_as_dicts(self, cursor) -> List[Dict[str, Any]]:
        """Convert cursor results to list of dicts with column names"""
        results = []
        for row in cursor.fetchall():
            result = dict(row)
            # Parse JSON fields
            if 'objects' in result and isinstance(result['objects'], str):
                result['objects'] = json.loads(result['objects'])
            if 'telemetry' in result and result['telemetry']:
                result['telemetry'] = json.loads(result['telemetry'])
            results.append(result)
        return results

    def _delete_all_rows(self):
        """Delete every alert and frame row"""
        self.conn.execute("DELETE FROM alerts")
        self.conn.execute("DELETE FROM frames")
        self.conn.commit()

    def clear_all(self):
        """
        Wipe all frames and alerts from the database.
        Called before importing a new results.json so stale/simulated data
        from previous runs doesn't bleed through.
        """
        with self.db_lock:
            try:
                self._delete_all_rows()
            except sqlite3.Error as e:
                # Stale / read-only / locked handle: reopen the database and retry once
                print(f"⚠ clear_all failed ({e}); reopening database and retrying")
                try:
                    if self.conn:
                        self.conn.close()
                except Exception:
                    pass
                self._initialize_database()
                self._delete_all_rows()
        # Also clear ChromaDB collection so semantic search is fresh
        if self.chroma_collection is not None:
            try:
                self.chroma_client.delete_collection("drone_frames")
                self.chroma_collection = self.chroma_client.get_or_create_collection("drone_frames")
            except Exception as e:
                print(f"⚠ Could not reset ChromaDB collection: {e}")
        print("✓ Cleared all frames and alerts from database")

    def close(self):
        """Close database connection"""
        with self.db_lock:
            if self.conn:
                self.conn.close()
                self.conn = None
                print("✓ Database connection closed")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


if __name__ == "__main__":
    # Test frame indexer
    indexer = FrameIndexer()
    
    # Store sample frame
    indexer.store_frame(
        frame_id=1,
        timestamp="2026-06-13 00:01:00",
        location="Main Gate",
        description="Unknown person loitering near main gate",
        objects=["person", "gate"],
        activity_type="person",
        threat_score=8
    )
    
    # Store alert
    indexer.store_alert(
        frame_id=1,
        alert_type="loitering",
        severity="HIGH",
        threat_score=8,
        message="Person loitering at main gate at midnight - HIGH RISK"
    )
    
    print(f"\n✓ Stored 1 frame and 1 alert")
    print(f"Total frames: {indexer.get_frame_count()}")
    print(f"Total alerts: {indexer.get_alert_count()}")
    
    # Test queries
    print("\nQuery test - all alerts:")
    alerts = indexer.get_all_alerts()
    for alert in alerts:
        print(f"  [{alert['timestamp']}] {alert['severity']}: {alert['message']}")
    
    indexer.close()
