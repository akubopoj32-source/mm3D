"""Upload, launch, monitor, and download the GeRaF batch using one SSH login."""
from getpass import getpass
import json
from pathlib import Path
import shlex
import sys
import tarfile
from tempfile import TemporaryDirectory
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "_tools" / "geraf-ssh-client"))
import paramiko

HOST = "111.115.5.104"
USER = "liuchang"
PROJECT = "geraf-inner-batch-01"
UPLOAD = f"PersonalData/{PROJECT}.tar.gz"
REMOTE = f"PersonalData/{PROJECT}"
OUTPUT = ROOT / "GeRaF-5090_结果" / "GeRaF_批量实验01"
WAIT_SECONDS = 20


def connect(password):
    client = paramiko.SSHClient()
    client.load_host_keys(str(Path.home() / ".ssh" / "known_hosts"))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    client.connect(HOST, username=USER, password=password, look_for_keys=False, allow_agent=False,
                   timeout=10, auth_timeout=30, banner_timeout=15)
    client.get_transport().set_keepalive(15)
    return client


def remote_json(sftp, path):
    try:
        with sftp.open(path, "r") as file:
            return json.loads(file.read())
    except FileNotFoundError:
        return {}


def exists(sftp, path):
    try:
        sftp.stat(path)
    except FileNotFoundError:
        return False
    return True


def start_remote(client, sftp, archive):
    marker = f"{REMOTE}/tools/run_inner_batch_server.sh"
    if not exists(sftp, marker):
        sftp.put(str(archive), UPLOAD + ".part")
        sftp.posix_rename(UPLOAD + ".part", UPLOAD)
    bootstrap = f"""set -euo pipefail
cd "$HOME/PersonalData"
if [ ! -f {PROJECT}/tools/run_inner_batch_server.sh ]; then
  tar -xzf {PROJECT}.tar.gz
fi
if [ ! -f {PROJECT}/results.tar.gz ] && ! tmux has-session -t ={PROJECT} 2>/dev/null; then
  tmux new-session -d -s {PROJECT} -c "$PWD/{PROJECT}" 'bash tools/run_inner_batch_server.sh'
fi
"""
    _, stdout, stderr = client.exec_command("bash -lc " + shlex.quote(bootstrap))
    if stdout.channel.recv_exit_status() != 0:
        raise RuntimeError(stderr.read().decode("utf-8", errors="replace").strip())


def update_status(status):
    path = OUTPUT / "同步进度.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def download(sftp):
    archive = OUTPUT / "results.tar.gz"
    part = OUTPUT / "results.tar.gz.part"
    print("实验已结束，正在下载报告、检查点和网格。", flush=True)
    sftp.get(f"{REMOTE}/results.tar.gz", str(part))
    with TemporaryDirectory(dir=OUTPUT) as scratch:
        with tarfile.open(part) as bundle:
            for member in bundle.getmembers():
                path = Path(member.name)
                if path.is_absolute() or ".." in path.parts or not (member.isfile() or member.isdir()):
                    raise ValueError(f"Invalid archive member: {member.name}")
                if path.parts[0] != "results" and path.as_posix() != "runner.log":
                    raise ValueError(f"Unexpected archive member: {member.name}")
            bundle.extractall(scratch, filter="data")
        temporary = Path(scratch)
        if not (OUTPUT / "results").exists():
            (temporary / "results").rename(OUTPUT / "results")
        (temporary / "runner.log").replace(OUTPUT / "runner.log")
    part.replace(archive)
    state = json.loads((OUTPUT / "results" / "progress.json").read_text(encoding="utf-8"))
    update_status(dict(**state, synchronized=True))
    print(OUTPUT / "results" / "screening.json", flush=True)


def main():
    archive = ROOT / f"{PROJECT}.tar.gz"
    if not archive.is_file():
        raise FileNotFoundError(archive)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    password = getpass("工作站 SSH 密码（输入时不显示）：")
    client = connect(password)
    try:
        with client.open_sftp() as sftp:
            start_remote(client, sftp, archive)
        last = None
        while True:
            try:
                with client.open_sftp() as sftp:
                    if exists(sftp, f"{REMOTE}/results.tar.gz"):
                        download(sftp)
                        return
                    server = remote_json(sftp, f"{REMOTE}/server_state.json")
                    jobs = remote_json(sftp, f"{REMOTE}/results/progress.json")
                    status = {"server": server, "jobs": jobs}
                    if status != last:
                        update_status(status)
                        print(json.dumps(status, ensure_ascii=False), flush=True)
                        last = status
                    if server.get("state") == "failed":
                        sftp.get(f"{REMOTE}/runner.log", str(OUTPUT / "runner.log"))
                        raise SystemExit("服务端启动或打包失败。请查看已下载的 runner.log。")
            except (paramiko.SSHException, EOFError, ConnectionError, TimeoutError):
                client.close()
                client = connect(password)
                continue
            time.sleep(WAIT_SECONDS)
    finally:
        client.close()


if __name__ == "__main__":
    main()
