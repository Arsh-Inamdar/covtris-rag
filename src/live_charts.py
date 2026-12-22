"""Live Steam chart evidence for broad questions about popular online games."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import re
from urllib.request import Request, urlopen

from src.retriever import LegalChunk, RetrievedEvidence

CHART_API = "https://api.steampowered.com/ISteamChartsService/GetMostPlayedGames/v1/"
CHART_PAGE = "https://store.steampowered.com/charts/mostplayed"


def _json(url: str, timeout: int) -> dict:
    request = Request(url, headers={"User-Agent": "COVTRIS-RAG/1.0", "Accept": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read(2_000_000).decode("utf-8"))


def is_broad_game_trend(query: str, now: datetime) -> bool:
    """Only handle broad current game rankings with no specific platform or title filter."""
    text = (query or "").lower()
    if not re.search(r"\bgames?\b", text) or not re.search(
        r"\b(?:trending|popular|most played|top \d+|most-played)\b", text
    ):
        return False
    if re.search(r"\b(?:last|next|previous|history|historical|mobile|android|ios|iphone|"
                 r"playstation|xbox|nintendo|roblox|fortnite|minecraft|steam deck)\b", text):
        return False
    if any(int(year) != now.year for year in re.findall(r"\b(?:19|20)\d{2}\b", text)):
        return False
    count = re.search(r"\btop\s+(\d+)\b", text)
    if count and not 1 <= int(count.group(1)) <= 5:
        return False
    months = "january february march april may june july august september october november december".split()
    if any(re.search(r"\b" + month + r"\b", text) and month != now.strftime("%B").lower()
           for month in months):
        return False
    # Avoid answering a named game or a genre-specific question with a general chart.
    words = set(re.findall(r"[a-z]+|\d+", text))
    allowed = set("what which are is the a an online games game currently current trending trends trend popular popularity most played play top in on steam now today of for this week month year list show me tell please best multiplayer pc worldwide global latest video okay ok".split())
    allowed.update({str(now.year), *months})
    return bool(words) and all(word in allowed or word.isdigit() for word in words)


def steam_game_chart(now: datetime | None = None, fetch=_json, *, prefer_rising=True, limit=5):
    """Return a sourced chart answer, evidence and URLs, or None when unavailable."""
    now = now or datetime.now(timezone.utc)
    try:
        response = fetch(CHART_API, 5)["response"]
        stamp = datetime.fromtimestamp(int(response["rollup_date"]), timezone.utc)
        if not 0 <= (now.astimezone(timezone.utc) - stamp).total_seconds() <= 8 * 86400:
            return None
        ranks = sorted((row for row in response["ranks"] if isinstance(row, dict)
                        and isinstance(row.get("appid"), int) and isinstance(row.get("rank"), int)
                        and row["rank"] > 0), key=lambda row: row["rank"])[:12]
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return None
    if not ranks:
        return None

    def details(row):
        appid = row["appid"]
        try:
            data = fetch(f"https://store.steampowered.com/api/appdetails?appids={appid}&filters=basic,categories", 5)
            item = data[str(appid)]["data"]
            categories = [str(c.get("description", "")).lower() for c in item.get("categories", [])]
            online = any(("online" in c and ("multi" in c or "co-op" in c or "pvp" in c))
                         or "cross-platform multiplayer" in c for c in categories)
            if item.get("type") == "game" and item.get("name") and online:
                return row, str(item["name"]).strip()
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return None

    with ThreadPoolExecutor(max_workers=6) as pool:
        named = [item for item in pool.map(details, ranks) if item]
    if not named:
        return None
    rising = [(r, name) for r, name in named if isinstance(r.get("last_week_rank"), int)
              and r["last_week_rank"] > r["rank"]]
    chosen = (rising if prefer_rising and rising else named)[:max(1, min(limit, 5))]
    date = stamp.strftime("%B %d, %Y")
    lines = [f"Steam's [most-played chart]({CHART_PAGE}), dated {date}, shows these online multiplayer games."]
    if prefer_rising and rising:
        lines.append("The listed games rose in chart rank compared with the previous week.")
    elif not prefer_rising:
        lines.append("Entries are ordered by their chart rank.")
    else:
        lines.append("These are popular chart entries. The available ranks do not show a rise for these entries.")
    for row, name in chosen:
        previous = row.get("last_week_rank")
        change = f", previously #{previous}" if isinstance(previous, int) and previous > 0 else ""
        url = f"https://store.steampowered.com/app/{row['appid']}/"
        lines.append(f"- [{name}]({url}) — #{row['rank']}{change}.")
    lines.append("This covers Steam's chart only. It does not establish popularity on consoles or mobile.")
    answer = "\n\n".join(lines[:2]) + "\n\n" + "\n".join(lines[2:-1]) + "\n\n" + lines[-1]
    chunk = LegalChunk("steam_most_played", "Steam chart", "Steam Most Played", "live_chart", "\n".join(lines))
    evidence = [RetrievedEvidence(chunk, 1.0, "web_fallback")]
    return answer, evidence, {chunk.chunk_id: CHART_PAGE}
