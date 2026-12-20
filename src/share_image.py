"""Draw docs/today.png: the day's forecast as a picture for link previews and sharing.

When someone pastes the app's link into WhatsApp, Viber, Messenger or Facebook, the
preview shows this picture (index.html points og:image at it), so the link itself
carries the forecast. The same picture can be posted to a channel each morning.

The morning run draws today, the evening run draws tomorrow, from docs/forecast.json.
English only: Devanagari needs a shaping engine and font that GitHub's runners don't
promise. The app's own share button draws a personal picture (avatar + Nepali) in
the browser instead.

    python -m src.share_image            # writes docs/today.png
"""
import json
from datetime import date, datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]

FC = ROOT / "docs" / "forecast.json"
OUT = ROOT / "docs" / "today.png"
W, H = 1200, 630
INK, SOFT = (34, 38, 75), (95, 100, 137)
MOOD = {"cold": (217, 230, 244), "mild": (226, 238, 226), "warm": (245, 235, 207), "hot": (248, 221, 198), "rain": (213, 220, 232)}
TIER_MAX = [8, 13, 17, 21, 30, 99]
WEAR = ["Down jacket weather", "Warm jacket", "Sweater or light jacket", "Light layers", "T-shirt weather", "Light, airy clothes"]


def font(size: int, bold: bool = False):
    for name in (["DejaVuSans-Bold.ttf", "Arial Bold.ttf"] if bold else ["DejaVuSans.ttf", "Arial.ttf"]):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def tier(t: float) -> int:
    return next(i for i, x in enumerate(TIER_MAX) if t < x)


def pick_day(fc: dict) -> tuple[dict, str]:
    days = sorted(fc["days"], key=lambda d: d["date"])
    gen = datetime.fromisoformat(fc["generated_at"]).date() if fc.get("generated_at") else date.today()
    want = str(gen) if fc.get("mode") == "morning" else None
    day = next((d for d in days if d["date"] == want), None) or next((d for d in days if d["date"] > str(gen)), days[0])
    when = "Today" if day["date"] == str(gen) else "Tomorrow" if (date.fromisoformat(day["date"]) - gen).days == 1 else ""
    label = date.fromisoformat(day["date"]).strftime("%a %d %b").replace(" 0", " ")
    return day, f"{when}, {label}" if when else label


def draw(fc: dict) -> Image.Image:
    d, when = pick_day(fc)
    x = d.get("extras") or {}
    mood = "rain" if d["rain_prob"] >= 0.6 else ["cold", "cold", "mild", "mild", "warm", "hot"][tier(d["max_temp_c"])]
    bg = MOOD[mood]
    img = Image.new("RGB", (W, H), bg)
    g = ImageDraw.Draw(img)
    # soft sun / cloud in the corner
    accent = (242, 169, 59) if mood != "rain" else (61, 111, 182)
    g.ellipse((W - 330, -170, W + 170, 330), fill=tuple(int(0.55 * a + 0.45 * b) for a, b in zip(accent, bg)))
    g.ellipse((W - 250, -90, W + 90, 250), fill=accent)

    g.text((70, 60), "K LAUNE", font=font(34, True), fill=INK)
    g.text((70, 102), "What to wear in Kathmandu", font=font(28), fill=SOFT)
    g.text((70, 185), when, font=font(40, True), fill=INK)
    hi, lo = round(d["max_temp_c"]), round(d["min_temp_c"])
    big = font(190, True)
    g.text((62, 225), f"{hi}°", font=big, fill=INK)
    w_hi = g.textlength(f"{hi}°", font=big)
    g.text((80 + w_hi, 330), f"/ {lo}°", font=font(80, True), fill=SOFT)

    morning = lo + (x.get("morning_frac", 0.25)) * (hi - lo) + x.get("feels_min_adj", 0)
    afternoon = hi + x.get("feels_max_adj", 0)
    lines = []
    if WEAR[tier(morning)] != WEAR[tier(afternoon)]:
        lines.append(f"Morning: {WEAR[tier(morning)].lower()}, afternoon: {WEAR[tier(afternoon)].lower()}")
    else:
        lines.append(f"All day: {WEAR[tier(afternoon)].lower()}")
    extra = ["Take an umbrella" if d.get("umbrella") else "No rain gear needed"]
    if (x.get("aqi_max") or 0) >= 151:
        extra.append(f"wear a mask (AQI {x['aqi_max']})")
    elif (x.get("aqi_max") or 0) >= 101:
        extra.append(f"mask if sensitive (AQI {x['aqi_max']})")
    lines.append(", ".join(extra))
    y = 455
    for i, line in enumerate(lines):
        g.text((70, y), line, font=font(32, i == 0), fill=INK if i == 0 else SOFT)
        y += 48
    g.text((W - 70, H - 26), "Make your own avatar: binamraaa.github.io/Kathmandu_Climate_Insights",
           font=font(22), fill=SOFT, anchor="rs")
    return img


def main():
    fc = json.loads(FC.read_text(encoding="utf-8"))
    draw(fc).save(OUT, optimize=True)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
