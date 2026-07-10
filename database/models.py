"""SafeStore AI — Database Models"""
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
import os

Base = declarative_base()

class Alert(Base):
    __tablename__ = "alerts"
    id            = Column(Integer, primary_key=True, autoincrement=True)
    timestamp     = Column(DateTime, default=datetime.utcnow)
    threat_level  = Column(Float)
    risk_level    = Column(String)
    action_label  = Column(String)
    appear_label  = Column(String)
    weapon_label  = Column(String)
    snapshot_path = Column(String)
    sms_sent      = Column(Boolean, default=False)
    store_name    = Column(String)
    location      = Column(String)

DB_URL  = os.getenv("DATABASE_URL", "sqlite:///safestore.db")
engine  = create_engine(DB_URL, echo=False)
Session = sessionmaker(bind=engine)

def init_db():
    Base.metadata.create_all(engine)
    print("[DB] Database initialized")

def log_alert(threat, snapshot_path=None, sms_sent=False):
    s=Session()
    s.add(Alert(
        threat_level=threat.get("score",0), risk_level=threat.get("risk_level","HIGH"),
        action_label=threat.get("action_label"), appear_label=threat.get("appear_label"),
        weapon_label=threat.get("weapon_label"), snapshot_path=snapshot_path,
        sms_sent=sms_sent, store_name=os.getenv("STORE_NAME","Store"),
        location=os.getenv("STORE_LOCATION","Unknown"),
    ))
    s.commit(); s.close()

def get_recent_alerts(limit=50):
    s=Session()
    alerts=s.query(Alert).order_by(Alert.timestamp.desc()).limit(limit).all()
    s.close(); return alerts
