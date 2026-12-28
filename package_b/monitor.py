"""Live notebook output with a text-only path for unattended Kaggle runs."""
from html import escape
from pathlib import Path
import json
import os
import queue
import signal
import subprocess
import threading
import time


def fmt(seconds):
    if seconds is None:
        return "Warming up"
    minutes, sec = divmod(max(0,int(seconds)),60)
    return f"{minutes//60:02d}:{minutes%60:02d}:{sec:02d}"


def panel(s):
    color = {"REVIEW":"#ad5717","COMPLETE":"#167049","STOPPED":"#b73535"}.get(s["mode"],"#125892")
    rate = s["rate"]
    facts = [
        ("New this session",f"{s['new']:,}"),
        ("Still pending",f"{s['pending']:,}"),
        ("Elapsed",fmt(s["elapsed"])),
        ("Session left",fmt(s["remaining"])),
        ("Cases / hour",f"{rate:.1f}" if rate else "Warming up"),
        ("Stage time left¹",fmt(s["eta"]) if s["pending"] else "00:00:00"),
    ]
    stats = "".join(f'<div style="padding:10px 12px 10px 0;min-width:112px;flex:1">'
                    f'<div style="color:#435670;font-size:12px">{label}</div>'
                    f'<b style="font-size:17px">{value}</b></div>' for label,value in facts)
    gpu = []
    for d in s["devices"]:
        stalled = d["idle"]>180 and d["case"]
        peak = f'{d["peak_gib"]:.2f} GiB' if d["peak_gib"] is not None else "—"
        parts = [f'GPU {d["gpu"]}',d["case"] or "—",d["phase"],fmt(d["seconds"]),str(d["saved"]),peak]
        bg = "#fff3da" if stalled else "#f1f5fa"
        cells = "".join(f'<td style="padding:8px;text-align:left">{escape(x)}</td>' for x in parts)
        gpu.append(f'<tr style="background:{bg};color:#182a40">{cells}</tr>')
    header = "".join(f'<th style="padding:8px;text-align:left">{n}</th>'
                     for n in ("Device","Case","Current step","Case time","Saved","Last peak"))
    groups = " &nbsp; · &nbsp; ".join(f"<b>{escape(name)}</b> {a}/{b}" for name,(a,b) in s["models"].items())
    width = min(100,max(0,s["percent"]))
    return f"""
    <div style="background:#fff;color:#182a40;padding:18px 20px;border:1px solid #d4dfe8;
                border-radius:10px;font:14px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums">
      <div style="float:right;color:#526783;font-size:12px">{escape(s['utc'])}</div>
      <b style="color:{color};font-size:13px">TRACE &nbsp; / &nbsp; E11 &nbsp; · &nbsp; {escape(s['mode'])}</b>
      <div style="font-size:24px;margin:9px 0 5px"><b>{s['done']:,} / {s['total']:,}</b> verified
        <span style="float:right;color:{color}">{width:.2f}%</span></div>
      <div style="background:#e6edf4;height:8px;border-radius:4px;overflow:hidden">
        <div style="width:{width:.3f}%;background:{color};height:100%"></div></div>
      <div style="display:flex;flex-wrap:wrap">{stats}</div>
      <div style="overflow:auto"><table style="width:100%;color:#293f57;font-size:12px;border-collapse:collapse">
        <thead><tr style="background:#e2ebf5">{header}</tr></thead><tbody>{''.join(gpu)}</tbody></table></div>
      <div style="margin:12px 0;font-size:12px;line-height:1.9">{groups}</div>
      <div style="padding:10px;background:#eef7f6;color:#145650;font-size:13px">
        Restored <b>{s['restored']}</b> &nbsp; · &nbsp; Direct solves verified <b>{s['resolved']}/{s['fallbacks']}</b>
        &nbsp; · &nbsp; Worker incidents <b>{s['failures']}</b> &nbsp; · &nbsp; Deferred <b>{len(s['unresolved'])}</b>
        <br>Last ZIP save &nbsp; {escape(s['checkpoint'] or 'Waiting for the first write')}</div>
      <div style="font-size:11px;color:#526783;margin-top:9px">¹ Approximate time at this session’s pace.
      Later detectors may run at different speeds. The session budget includes a ten-minute reserve.</div>
    </div>"""


def check_archive(path,minimum):
    import zipfile
    from hashlib import sha256
    with zipfile.ZipFile(path) as z:
        meta = json.loads(z.read("checkpoint.json"))
        if not (meta["stage"]=="E11" and minimum<=meta["completed"]==len(meta["records"])
                and meta["completed"]<=meta["expected"]==1202):
            raise ValueError("Inconsistent E11 counts")
        for key,digest in meta["records"].items():
            if sha256(z.read("records/"+key+".json")).hexdigest()!=digest:
                raise ValueError(f"Invalid saved digest for {key}")
        if meta["complete"] and (meta["completed"]!=meta["expected"] or "summary.json" not in z.namelist()):
            raise ValueError("Premature completion")
        return meta


def follow(command,work,display=None,html=None):
    """Stream every controller line, with optional live HTML in an interactive notebook."""
    work = Path(work)
    work.mkdir(parents=True,exist_ok=True)
    log = work/"e11-progress.log"
    status = work/"e11-status.json"
    last = status.stat().st_mtime_ns if status.exists() else None
    board = None
    pending = queue.Queue()
    with log.open("a",encoding="utf-8",buffering=1) as output:
        output.write("\n--- E11 session "+time.strftime("%Y-%m-%d %H:%M:%S UTC",time.gmtime())+" ---\n")
        proc = subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                encoding="utf-8",errors="replace",bufsize=1)
        def reader():
            with proc.stdout:
                for line in proc.stdout:
                    pending.put(line)
            pending.put(None)
        threading.Thread(target=reader,daemon=True).start()
        def refresh():
            nonlocal board,last,display
            if display is None or not status.exists():
                return
            stamp = status.stat().st_mtime_ns
            if stamp==last:
                return
            last = stamp
            try:
                content = html(panel(json.loads(status.read_bytes())))
                if board is None:
                    board = display(content,display_id=True)
                    if board is None:
                        display = None
                else:
                    board.update(content)
            except Exception:
                print("Live display unavailable. Text logging continues.",flush=True)
                display = None
        last_text = time.monotonic()
        try:
            while True:
                try:
                    line = pending.get(timeout=2)
                    if line is None:
                        break
                    output.write(line)
                    print(line,end="",flush=True)
                    last_text = time.monotonic()
                except queue.Empty:
                    if time.monotonic()-last_text>=65:
                        msg = time.strftime("[%H:%M:%S UTC] ",time.gmtime())+"Waiting for the next controller update"
                        output.write(msg+"\n")
                        print(msg,flush=True)
                        last_text = time.monotonic()
                refresh()
            refresh()
            return proc.wait()
        finally:
            if proc.poll() is None:
                try:
                    if os.name=="posix":
                        proc.send_signal(signal.SIGINT)
                    else:
                        proc.terminate()
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
