from pydantic import BaseModel


class DocSummary(BaseModel):
    slug: str
    title: str
    order_idx: int
    has_activity: bool
    done: bool


class PhaseSummary(BaseModel):
    number: int
    slug: str
    title: str
    docs: list[DocSummary]
    done_count: int
    total_count: int


class Activity(BaseModel):
    goal: str
    task: str
    done_when: str
    stretch: str
    stub_code: str
    stub_path: str


class DocDetail(BaseModel):
    phase_number: int
    phase_title: str
    slug: str
    title: str
    body_md: str
    has_activity: bool
    runnable: bool
    activity: Activity | None
    saved_code: str | None
    done: bool


class LoginIn(BaseModel):
    password: str


class ProgressIn(BaseModel):
    done: bool


class CodeIn(BaseModel):
    code: str


class NoteIn(BaseModel):
    content: str


class RunIn(BaseModel):
    code: str


class RunOut(BaseModel):
    stdout: str
    stderr: str
    images: list[str]
    timed_out: bool
    duration_ms: int
    exit_code: int | None


class PhaseStat(BaseModel):
    number: int
    title: str
    done: int
    total: int
    note: str


class Dashboard(BaseModel):
    overall_done: int
    overall_total: int
    phases: list[PhaseStat]
