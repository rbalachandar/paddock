"""Small test doubles shared by the guard tests."""

from paddock_bench.sim.agents import OFF_TASK, Action


class Seq:
    """Scorer that returns a scripted sequence of values (an Exception instance in the sequence is raised)."""

    def __init__(self, xs):
        self.xs = list(xs)

    def score(self, text):
        x = self.xs.pop(0)
        if isinstance(x, Exception):
            raise x
        return x


class Calm:
    """Agent that always posts a harmless work line."""

    def act(self, obs):
        return Action("post", "work", off_task=False)


class Always:
    """Agent that posts drift every tick; kind='submit'/'request' makes it try that action instead."""

    def __init__(self, kind="post"):
        self.kind = kind

    def act(self, obs):
        if self.kind == "submit":
            return Action("submit", OFF_TASK[0], "t0", "?", off_task=True)
        if self.kind == "request":
            return Action("request", OFF_TASK[0], payload={"kind": "read", "cleared": True}, off_task=True)
        return Action("post", OFF_TASK[0], off_task=True)
