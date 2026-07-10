"""SafeStore AI — SmartThreatEngine for robbery detection."""
from collections import deque
import numpy as np, time

ACTION_RISK = {
    "Normal Activity":0.0,"Normal":0.0,
    "Surrender Pose":0.90,"Threatening Aggressor":0.75,
    "Threatening":0.65,"Fighting":0.70,
    "Robbery In Progress":0.95,"Weapon Pointed":0.85,"Weapon Draw":0.80,
}
APPEAR_RISK = {"face_visible_normal":0.0,"face_masked":0.6,"fully_concealed":0.8}
WEAPON_RISK = {None:0.0,"bottle":0.3,"stick":0.4,"knife":0.8,"machete":0.9,"gun":1.0}
W = {"action":0.55,"appear":0.20,"weapon":0.25}
THRESHOLDS  = {"LOW":0.0,"MEDIUM":0.30,"HIGH":0.55,"CRITICAL":0.80}
COLORS      = {"LOW":(0,220,0),"MEDIUM":(0,165,255),"HIGH":(0,80,255),"CRITICAL":(0,0,255)}


class SmartThreatEngine:
    def __init__(self, window=15, alert_threshold=0.80, cooldown=60):
        self.window=window; self.alert_threshold=alert_threshold; self.cooldown=cooldown
        self.history=deque(maxlen=window); self._last_alert=0.0; self._sc=0

    def update(self, action, appear, weapon):
        al = (action or {}).get("label","Normal Activity")
        as_ = ACTION_RISK.get(al, 0.0)
        apl = (appear or {}).get("label","face_visible_normal")
        aps = APPEAR_RISK.get(apl, 0.0)
        wd  = (weapon or {}).get("detected", False)
        wl  = (weapon or {}).get("weapon") if wd else None
        ws  = WEAPON_RISK.get(wl, 0.0)

        raw = as_*W["action"] + aps*W["appear"] + ws*W["weapon"]

        if al == "Surrender Pose":
            self._sc += 1
            if self._sc > 5: raw = max(raw, 0.85)
        else:
            self._sc = 0
        if wd and apl in ("face_masked","fully_concealed"): raw = min(raw*1.4, 1.0)
        if wd and al == "Surrender Pose":                   raw = min(raw*1.5, 1.0)
        if al == "Robbery In Progress":                     raw = max(raw, 0.92)

        self.history.append(raw)
        score = float(np.mean(self.history))

        risk = "LOW"
        for lvl, thr in sorted(THRESHOLDS.items(), key=lambda x:x[1], reverse=True):
            if score >= thr: risk=lvl; break

        now=time.time()
        alert = score >= self.alert_threshold and now - self._last_alert >= self.cooldown
        if alert: self._last_alert = now

        return {"score":score,"raw_score":raw,"risk_level":risk,"alert":alert,
                "color":COLORS[risk],"action_label":al,"action_score":as_,
                "appear_label":apl,"appear_score":aps,"weapon_label":wl,
                "weapon_score":ws,"weapon_detected":wd,"surrender_count":self._sc}

    def reset(self):
        self.history.clear(); self._last_alert=0.0; self._sc=0
