"""Local workspace preferences, goals and resumable document jobs."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path


def load_settings(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_settings(path: Path, values: dict) -> dict:
    folder = Path(str(values.get("folder", "")).strip()).expanduser()
    if not folder.is_absolute():
        raise ValueError("Choose an absolute local folder path.")
    folder.mkdir(parents=True, exist_ok=True)
    probe = folder / (".covtris-write-" + uuid.uuid4().hex)
    try:
        probe.write_text("ok", encoding="utf-8")
    finally:
        probe.unlink(missing_ok=True)
    context = int(values.get("context_tokens", 8192))
    output = int(values.get("output_tokens", 4096))
    if not 2048 <= context <= 32768 or not 256 <= output <= context - 1024:
        raise ValueError("Context must be 2048–32768 and output 256 to context minus 1024 tokens.")
    name = str(values.get("name", "My workspace")).strip()[:80] or "My workspace"
    settings = dict(folder=str(folder.resolve()), name=name, context_tokens=context,
                    output_tokens=output, web_enabled=bool(values.get("web_enabled", True)))
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    temp.replace(path)
    return settings


def plan_milestones(backend, title: str, count: int) -> tuple[list[str], bool]:
    """Return proposed titles and whether a generic starter template was needed."""
    import re
    try:
        structured = getattr(backend, "chat_json_schema", None)
        if callable(structured):
            schema = {"type": "object", "properties": {"milestones": {
                "type": "array", "items": {"type": "string"}, "minItems": count, "maxItems": count}},
                "required": ["milestones"], "additionalProperties": False}
            result = structured("Create short actionable milestones for the goal.", title, schema,
                                max_tokens=800, num_ctx=4096)
            items = result.get("milestones", [])
            if (isinstance(items, list) and len(items) == count
                    and all(isinstance(x, str) and 3 <= len(x.strip()) <= 160 for x in items)
                    and len({x.strip().casefold() for x in items}) == count):
                return [x.strip() for x in items], False
        raw = backend.chat(
            system_prompt=f"Write exactly {count} short actionable milestones as numbered lines. Return only the list.",
            user_prompt=f"Goal: {title}", max_tokens=500, num_ctx=4096,
        )
        items = [m.group(1).strip(" *") for m in re.finditer(r"(?m)^\s*\d+[.)]\s+(.+)$", raw)]
        if len(items) == count and len({x.casefold() for x in items}) == count and all(3 <= len(x) <= 160 for x in items):
            return items, False
    except Exception:
        pass
    steps = ["Define the scope", "Set success criteria", "Gather requirements", "Identify resources",
             "Create a plan", "Prepare materials", "Complete the first draft", "Review progress",
             "Resolve outstanding issues", "Validate the result", "Document the outcome", "Review next steps"]
    return [f"{step} for {title}"[:240] for step in steps[:count]], True


class WorkspaceStore:
    def __init__(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / "workspace.db"
        self._lock = threading.Lock()
        self._running = set()
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS goals (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, created REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS milestones (
                    id TEXT PRIMARY KEY, goal_id TEXT NOT NULL, title TEXT NOT NULL,
                    done INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS activity (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, description TEXT NOT NULL, created REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, status TEXT NOT NULL,
                    target INTEGER NOT NULL, sections TEXT NOT NULL, error TEXT NOT NULL DEFAULT '', owner TEXT NOT NULL DEFAULT 'default', notes TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS parts (
                    job_id TEXT NOT NULL, position INTEGER NOT NULL, content TEXT NOT NULL,
                    PRIMARY KEY(job_id, position)
                );
            """)
            if "owner" not in {r[1] for r in db.execute("PRAGMA table_info(jobs)")}:
                db.execute("ALTER TABLE jobs ADD COLUMN owner TEXT NOT NULL DEFAULT 'default'")
            if "notes" not in {r[1] for r in db.execute("PRAGMA table_info(jobs)")}:
                db.execute("ALTER TABLE jobs ADD COLUMN notes TEXT NOT NULL DEFAULT ''")
            db.execute("UPDATE jobs SET status='paused' WHERE status='running'")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        try:
            yield db
            db.commit()
        finally:
            db.close()

    def goals(self) -> list[dict]:
        with self.connect() as db:
            goals = [dict(r) for r in db.execute("SELECT * FROM goals ORDER BY created DESC")]
            for goal in goals:
                goal["milestones"] = [dict(r) for r in db.execute(
                    "SELECT * FROM milestones WHERE goal_id=? ORDER BY created", (goal["id"],))]
            return goals

    def change_goal(self, action: str, title: str = "", id: str = "", goal_id: str = "", done: bool = False):
        title = title.strip()[:240]
        with self.connect() as db:
            if action == "create":
                if not title:
                    raise ValueError("Enter a goal title.")
                db.execute("INSERT INTO goals VALUES (?,?,?)", (uuid.uuid4().hex, title, time.time()))
                event = "Created goal: " + title
            elif action == "milestone":
                if not title or not db.execute("SELECT 1 FROM goals WHERE id=?", (goal_id,)).fetchone():
                    raise ValueError("Choose a goal and enter a milestone title.")
                db.execute("INSERT INTO milestones VALUES (?,?,?,?,?)",
                           (uuid.uuid4().hex, goal_id, title, 0, time.time()))
                event = "Added milestone: " + title
            elif action == "toggle":
                row = db.execute("SELECT title FROM milestones WHERE id=?", (id,)).fetchone()
                if not row:
                    raise ValueError("Milestone not found.")
                db.execute("UPDATE milestones SET done=? WHERE id=?", (int(done), id))
                event = ("Completed milestone: " if done else "Reopened milestone: ") + row["title"]
            elif action == "rename_milestone":
                if not title or not db.execute("UPDATE milestones SET title=? WHERE id=?", (title, id)).rowcount:
                    raise ValueError("Milestone not found or title is empty.")
                event = "Renamed milestone: " + title
            elif action == "rename":
                if not title or not db.execute("UPDATE goals SET title=? WHERE id=?", (title, id)).rowcount:
                    raise ValueError("Goal not found or title is empty.")
                event = "Renamed goal: " + title
            else:
                raise ValueError("Unknown goal action.")
            db.execute("INSERT INTO activity(description,created) VALUES (?,?)", (event, time.time()))
        return self.goals()

    def activity(self, day=None) -> list[dict]:
        from datetime import datetime
        with self.connect() as db:
            rows = [dict(r) for r in db.execute("SELECT * FROM activity ORDER BY created DESC LIMIT 500")]
        if day is not None:
            rows = [r for r in rows if datetime.fromtimestamp(r["created"]).date() == day]
        return rows

    def chat_command(self, query: str, backend=None) -> str | None:
        import re
        if re.fullmatch(r"\s*what did we accomplish yesterday[?.!]*\s*", query, re.I):
            from datetime import date, timedelta
            rows = self.activity(date.today() - timedelta(days=1))
            return ("Workspace changes yesterday:\n" + "\n".join("- " + r["description"] for r in rows)
                    if rows else "No goal or milestone changes were recorded yesterday.")
        if re.fullmatch(r"\s*what did we accomplish today[?.!]*\s*", query, re.I):
            from datetime import date
            rows = self.activity(date.today())
            return ("Workspace changes today:\n" + "\n".join("- " + r["description"] for r in rows)
                    if rows else "No goal or milestone changes have been recorded today.")
        breakdown = re.fullmatch(r"\s*break (?:the )?goal (.+?) into (\d+) milestones[.!]?\s*", query, re.I)
        if breakdown:
            title, count = breakdown.group(1).strip(), int(breakdown.group(2))
            goals = [g for g in self.goals() if g["title"].casefold() == title.casefold()]
            if len(goals) != 1 or not 1 <= count <= 12:
                return "Choose one exact goal title and between 1 and 12 milestones."
            if goals[0]["milestones"]:
                return "That goal already has milestones. Open Goals to review them."
            items, template = plan_milestones(backend, title, count)
            for item in items:
                self.change_goal("milestone", title=item, goal_id=goals[0]["id"])
            note = " Starter titles are generic and can be edited in Goals." if template else ""
            return f"Added {count} milestones to **{title}**." + note
        plan = re.fullmatch(
            r"\s*(?:please\s+)?(?:create|set|make)\s+(?:a\s+)?goal\s+(?:to\s+|for\s+)?(.+?)"
            r"\s+with\s+(\d+)\s+milestones[.!]?\s*", query, re.I)
        if plan:
            title, count = plan.group(1).strip(), int(plan.group(2))
            if not 1 <= count <= 12:
                return "Choose between 1 and 12 milestones."
            self.change_goal("create", title=title)
            goal = self.goals()[0]
            items, template = plan_milestones(backend, title, count)
            for item in items:
                self.change_goal("milestone", title=item, goal_id=goal["id"])
            note = " Starter titles are generic and can be edited in Goals." if template else ""
            return f"Created **{title}** with {count} milestones." + note
        mark = re.fullmatch(r"\s*(?:mark|set)\s+(?:milestone\s+)?(.+?)\s+(?:as\s+)?(?:done|complete)[.!]?\s*", query, re.I)
        if mark:
            matches = [m for g in self.goals() for m in g["milestones"]
                       if m["title"].casefold() == mark.group(1).strip().casefold()]
            if len(matches) != 1:
                return "I couldn't identify one matching milestone. Open Goals to select it."
            self.change_goal("toggle", id=matches[0]["id"], done=True)
            return "Marked **" + matches[0]["title"] + "** complete."
        match = re.fullmatch(r"\s*(?:please\s+)?(?:create|set|make|add)\s+(?:a\s+)?goal\s*(?::|for\b|to\b|called\b)?\s*(.+)", query, re.I)
        if match:
            self.change_goal("create", title=match.group(1).strip().rstrip("."))
            return "Goal created. Open Goals to add and track its milestones."
        if re.fullmatch(r"\s*(?:list|show|what are)\s+(?:my\s+)?goals[?.!]*\s*", query, re.I):
            goals = self.goals()
            return "\n".join(
                f"- **{g['title']}** ({sum(m['done'] for m in g['milestones'])}/{len(g['milestones'])} milestones)"
                for g in goals
            ) or "You have no saved goals yet."
        match = re.fullmatch(r"\s*add\s+(?:a\s+)?milestone\s+(.+?)\s+to\s+goal\s+(.+?)[.!]?\s*", query, re.I)
        if match:
            choices = [g for g in self.goals() if g["title"].casefold() == match.group(2).casefold()]
            if len(choices) != 1:
                return "I couldn't identify one goal with that exact title. Open Goals to choose it."
            self.change_goal("milestone", title=match.group(1), goal_id=choices[0]["id"])
            return "Milestone added to " + choices[0]["title"] + "."
        return None

    def create_job(self, title: str, target: int, sections: list[str], owner: str = 'default', notes: str = '') -> str:
        if not sections or not 100 <= target <= 50000:
            raise ValueError("Choose a document and a target of 100–50,000 words.")
        job_id = uuid.uuid4().hex
        with self.connect() as db:
            db.execute("INSERT INTO jobs(id,title,status,target,sections,owner,notes) VALUES (?,?,?,?,?,?,?)",
                       (job_id, title[:240], "paused", target, json.dumps(sections), owner, notes))
        return job_id

    def job(self, job_id: str) -> dict:
        with self.connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if not row:
                raise ValueError("Document job not found.")
            job = dict(row)
            job["sections"] = json.loads(job["sections"])
            job["parts"] = [dict(r) for r in db.execute(
                "SELECT position,content FROM parts WHERE job_id=? ORDER BY position", (job_id,))]
            return job

    def jobs(self, owner: str = 'default') -> list[dict]:
        with self.connect() as db:
            ids = [r[0] for r in db.execute("SELECT id FROM jobs WHERE owner=? ORDER BY rowid DESC", (owner,))]
        result = []
        for id in ids:
            j = self.job(id)
            result.append({k: j[k] for k in ("id", "title", "status", "target", "error", "notes")} |
                          {"completed": len(j["parts"]), "total": len(j["sections"])})
        return result

    def require_job_owner(self, job_id: str, owner: str):
        if self.job(job_id)["owner"] != owner:
            raise ValueError("Document job not found.")

    def pause_job(self, job_id: str):
        with self.connect() as db:
            db.execute("UPDATE jobs SET status='paused' WHERE id=? AND status='running'", (job_id,))

    def start_job(self, job_id: str, backend, context: int, output: int):
        self.job(job_id)
        with self._lock:
            if job_id in self._running:
                raise ValueError("The current section is still finishing. Try again shortly.")
            self._running.add(job_id)
        with self.connect() as db:
            db.execute("UPDATE jobs SET status='running',error='' WHERE id=?", (job_id,))

        def run():
            try:
                job = self.job(job_id)
                finished = {p["position"] for p in job["parts"]}
                per_part = min(output, 1024, context // 3, max(128, int(job["target"] * 1.6 / len(job["sections"]))))
                for i, section in enumerate(job["sections"]):
                    if self.job(job_id)["status"] != "running":
                        return
                    if i in finished:
                        continue
                    from src.pipeline import _clean_final_candidate, _DRAFT_COMMENTARY_RE
                    import re
                    prompt = (
                        f"Summarize section {i+1} of {len(job['sections'])}. Explain the substantive ideas "
                        "and their connections. Include a concrete example from the passage when useful. "
                        f"Aim for {max(60, per_part*2//3)} words. Cite the supplied page labels. "
                        "Avoid repeating publication details and do not invent facts.\n\n" + section
                    )
                    system = "Write a clear, detailed summary of the supplied passage. Return only the summary."
                    structured = getattr(backend, "generate_structured_answer", None)
                    answer = (structured(system, prompt, max_tokens=per_part, num_ctx=context)
                              if callable(structured) else "")
                    if not answer:
                        answer = backend.chat(system_prompt=system, user_prompt=prompt,
                                              max_tokens=per_part, num_ctx=context)
                    answer = _clean_final_candidate((answer or "").strip())
                    if not answer or _DRAFT_COMMENTARY_RE.search(answer):
                        raise ValueError("The model returned an incomplete section. Resume to retry it.")
                    labels = list(dict.fromkeys(re.findall(r"\[PDF:[^\]\n]+\]", section)))
                    if labels and "[PDF:" not in answer:
                        answer += "\n\nPages covered: " + (labels[0] if len(labels) == 1 else labels[0] + " – " + labels[-1])
                    with self.connect() as db:
                        db.execute("INSERT OR REPLACE INTO parts VALUES (?,?,?)", (job_id, i, answer))
                with self.connect() as db:
                    db.execute("UPDATE jobs SET status='complete' WHERE id=? AND status='running'", (job_id,))
            except Exception as exc:
                with self.connect() as db:
                    db.execute("UPDATE jobs SET status='error',error=? WHERE id=?", (str(exc)[:400], job_id))
            finally:
                with self._lock:
                    self._running.discard(job_id)
        threading.Thread(target=run, daemon=True).start()

    def export_markdown(self, job_id: str) -> str:
        job = self.job(job_id)
        return "# " + job["title"] + "\n\n" + (job["notes"] + "\n\n" if job["notes"] else "") + "\n\n".join(
            f"## Section {p['position']+1}\n\n{p['content']}" for p in job["parts"]
        ) + "\n"
