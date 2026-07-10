"""SafeStore AI — SMS Alert via Africa's Talking"""
import os, time, threading, cv2
from datetime import datetime

_last=0.0; _lock=threading.Lock(); COOLDOWN=60

def _can():
    global _last
    with _lock:
        if time.time()-_last >= COOLDOWN:
            _last=time.time(); return True
        return False

def build_msg(threat):
    lines=["SAFESTORE AI - ROBBERY ALERT",
           f"Store:    {os.getenv('STORE_NAME','Unknown')}",
           f"Location: {os.getenv('STORE_LOCATION','Unknown')}",
           f"Time:     {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
           f"Risk:     {threat.get('risk_level','HIGH')} ({threat.get('score',0):.0%})",
           f"Action:   {threat.get('action_label','Unknown')}",
           f"Appearance: {threat.get('appear_label','Unknown')}"]
    if threat.get("weapon_detected"):
        lines.append(f"WEAPON: {str(threat.get('weapon_label','')).upper()}")
    lines.append("Check cameras immediately!")
    return "\n".join(lines)

def send_sms(msg):
    key=os.getenv("AFRICAS_TALKING_API_KEY","")
    usr=os.getenv("AFRICAS_TALKING_USERNAME","sandbox")
    ph =os.getenv("ALERT_PHONE_NUMBER","")
    print("\n"+"="*55+"\n[ALERT] ROBBERY DETECTED!\n"+msg+"\n"+"="*55+"\n")
    if not key or not ph:
        print("[ALERT] Set AFRICAS_TALKING_API_KEY and ALERT_PHONE_NUMBER in .env"); return
    try:
        import africastalking
        africastalking.initialize(usr, key)
        r=africastalking.SMS.send(msg,[ph])
        print(f"[ALERT] SMS sent: {r}")
    except ImportError:
        print("[ALERT] pip install africastalking")
    except Exception as e:
        print(f"[ALERT] SMS error: {e}")

def trigger_alert(threat, frame=None, snap_dir="snapshots"):
    if not _can():
        print("[ALERT] Cooldown active"); return
    def _run():
        snap=None
        if frame is not None:
            try:
                os.makedirs(snap_dir, exist_ok=True)
                ts=datetime.now().strftime("%Y%m%d_%H%M%S")
                snap=os.path.join(snap_dir,f"alert_{ts}.jpg")
                cv2.imwrite(snap, frame)
                print(f"[ALERT] Snapshot: {snap}")
            except Exception as e:
                print(f"[ALERT] Snap error: {e}")
        send_sms(build_msg(threat))
        try:
            from database.models import log_alert
            log_alert(threat, snap, sms_sent=True)
        except Exception as e:
            print(f"[ALERT] DB error: {e}")
    threading.Thread(target=_run, daemon=True).start()
