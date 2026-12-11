"""Run the cluster submission helpers with the user's configured OpenSSH host."""
import os
import subprocess
import sys


def run(mode, *args):
    host = os.environ["CVPROJECT_SSH_HOST"]
    if mode == "ssh":
        command = ["ssh", host, *args]
    elif mode in {"get", "put"} and len(args) == 2:
        source, destination = args
        if mode == "get":
            source = f"{host}:{source}"
        else:
            destination = f"{host}:{destination}"
        command = ["scp", source, destination]
    else:
        raise ValueError("Expected ssh, get or put")
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(run(*sys.argv[1:]))
