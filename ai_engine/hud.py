"""SafeStore AI — HUD Overlay"""
import cv2, numpy as np

W=(255,255,255); G=(160,160,160); R=(0,0,255)

def draw_hud(frame, threat, fps, frame_count):
    h,w = frame.shape[:2]
    score=threat["score"]; color=threat["color"]; risk=threat["risk_level"]

    overlay=frame.copy()
    cv2.rectangle(overlay,(0,0),(w,70),(10,10,10),-1)
    cv2.addWeighted(overlay,0.65,frame,0.35,0,frame)

    cv2.putText(frame,"SafeStore AI",(10,26),cv2.FONT_HERSHEY_SIMPLEX,0.8,(80,180,255),2)
    cv2.rectangle(frame,(w-170,6),(w-6,44),color,-1)
    cv2.putText(frame,f"{risk}  {score:.0%}",(w-165,32),cv2.FONT_HERSHEY_SIMPLEX,0.7,W,2)
    cv2.putText(frame,f"FPS:{fps:.0f}",(10,58),cv2.FONT_HERSHEY_SIMPLEX,0.45,G,1)

    sc=threat.get("surrender_count",0)
    if sc > 0:
        cv2.putText(frame,f"SURRENDER DETECTED! ({sc} frames)",
                    (w//2-180,30),cv2.FONT_HERSHEY_SIMPLEX,0.65,R,2)

    px=w-220; py=55
    for name,lbl,sc_val in [
        ("ACTION",    threat.get("action_label","—"), threat.get("action_score",0)),
        ("APPEARANCE",threat.get("appear_label","—"), threat.get("appear_score",0)),
        ("WEAPON",    str(threat.get("weapon_label") or "None"), threat.get("weapon_score",0)),
    ]:
        c=R if sc_val>0.6 else (0,165,255) if sc_val>0.3 else (0,200,0)
        cv2.putText(frame,f"{name}: {str(lbl)[:18]}",(px,py),cv2.FONT_HERSHEY_SIMPLEX,0.38,c,1)
        py+=17

    bar_y=h-30; bar_w=int((w-20)*score)
    cv2.rectangle(frame,(10,bar_y),(w-10,bar_y+20),(40,40,40),-1)
    if bar_w>0: cv2.rectangle(frame,(10,bar_y),(10+bar_w,bar_y+20),color,-1)
    cv2.putText(frame,f"Threat: {score:.0%}",(15,bar_y+14),cv2.FONT_HERSHEY_SIMPLEX,0.45,W,1)

    if risk in ("HIGH","CRITICAL"): cv2.rectangle(frame,(0,0),(w,h),color,6)
    if risk=="CRITICAL":
        cv2.putText(frame,"!! ROBBERY ALERT !!",(w//2-160,h//2),
                    cv2.FONT_HERSHEY_DUPLEX,1.1,R,3)
    if threat.get("weapon_detected"):
        cv2.putText(frame,f"WEAPON: {str(threat.get('weapon_label','')).upper()}",
                    (10,h-55),cv2.FONT_HERSHEY_SIMPLEX,0.7,R,2)
    return frame
