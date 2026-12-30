import argparse
from pathlib import Path

from .sources import agent_collusion, emergence_world


def main() -> None:
    p = argparse.ArgumentParser(prog="paddock-bench")
    p.add_argument("command", choices=["download", "download-ew", "download-agents", "download-reasoning"])
    p.add_argument("--world", default="grok")
    p.add_argument("--data-dir", default=str(agent_collusion.DEFAULT_DIR))
    a = p.parse_args()
    if a.command == "download-ew":
        print(emergence_world.download(a.world, Path("data/emergence_world")))
    elif a.command == "download-reasoning":
        from .sources import ac_reasoning

        print(ac_reasoning.download_reasoning(a.data_dir))
    elif a.command == "download-agents":
        print(agent_collusion.download_agents(a.data_dir))
    else:
        print(agent_collusion.download(a.data_dir))
