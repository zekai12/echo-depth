"""Get the Paris data (BatVision V2, 6 GB) from whichever official address delivers it first.

1. The authors' own server in Paris: one zip file per room.
2. Their copy in the French national research archive, doi.org/10.57745/HYLZNL: 5 files, 168.5 GB, together with the big
   Berkeley data. They are read as a stream and only the Paris rooms are kept, so nothing big is stored.

A connection that breaks is opened again at the same byte. If an address refuses programs, this script says so and leaves it alone.
Data: BatVision, Brunetto et al., IROS 2023, licence CC BY-SA 4.0.

  python get_bv2.py /tmp/bv2 /kaggle/working/bv2_zips     # folder for the files, folder for one zip of them
"""
import csv, glob, http.client, os, queue, re, shutil, subprocess, sys, tarfile, threading, time, urllib.error, urllib.request, zipfile, zlib

OUT, SAVE = sys.argv[1], sys.argv[2]
HOURS = 9  # give up after this time
PARIS = "https://cloud.minesparis.psl.eu/index.php/s/qurl3oySgTmT85M/download?path=%2FBatvisionV2&files="
ARCHIVE = "https://entrepot.recherche.data.gouv.fr/api/access/datafile/"
FILES = {4: (627791, 20882628724), 0: (627779, 36858622568), 3: (627790, 36560507311), 2: (627782, 37196220168), 1: (627781, 37038443764)}
ROOMS = ["Attic", "Salle_Chevalier", "Salle_des_Colonnes", "3rd_Floor_Luxembourg", "Outdoor_Cobblestone_Path", "2ndFloorLuxembourg", "V119_Cake_Corridors"]
RECORDINGS = 3120
START, STOP, LOCK = time.time(), threading.Event(), threading.Lock()
state = {}  # what each download is doing, for the log
CUT = {}  # Paris files that were cut in two at the end of an archive file


def say(text):
    with LOCK:
        print(time.strftime("%H:%M"), text, flush=True)


def check(root):
    """How many recordings are in the tables of the rooms, how many files named there are not on disk yet, and how many photos."""
    rows = missing = photos = 0
    for room in ROOMS:
        for table in ("train", "val", "test"):
            f = os.path.join(root, room, table + ".csv")
            if not os.path.exists(f):
                missing += 1
                continue
            for r in csv.DictReader(open(f)):
                rows += 1
                for kind in ("audio", "depth", "camera"):
                    name = r.get(kind + " file name")
                    if name and not os.path.exists(os.path.join(root, r[kind + " path"], name)):
                        missing, photos = missing + (kind != "camera"), photos + (kind == "camera")
    return rows, missing, photos


def paris(root):
    """The authors' server, asked again every 2 minutes until it has delivered all rooms."""
    tmp, n = OUT + "/paris.zip", 0
    for room in ROOMS:
        while not STOP.is_set():
            n += 1
            p = subprocess.Popen(["curl", "-sSL", "--connect-timeout", "60", "--speed-limit", "50000", "--speed-time", "180", "--max-time", "5400",
                                  "-o", tmp, "-w", "HTTP %{http_code}, %{size_download} bytes", PARIS + room], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            while p.poll() is None and not STOP.wait(0.5):
                pass
            if p.poll() is None:
                p.kill()
                return
            answer = p.stdout.read().strip()
            try:
                with zipfile.ZipFile(tmp) as z:
                    if z.testzip():
                        raise zipfile.BadZipFile
                    z.extractall(OUT + "/room")
                inside = glob.glob(OUT + "/room/**/train.csv", recursive=True)
                os.rename(os.path.dirname(inside[0]), os.path.join(root, room))
                shutil.rmtree(OUT + "/room", ignore_errors=True)
                state["Paris server"] = f"{room} complete"
                say(f"Paris server: {room} complete, {answer}")
                break
            except (zipfile.BadZipFile, OSError, IndexError):
                title = re.search(rb"<title>(.*?)</title>", open(tmp, "rb").read(2000)) if os.path.exists(tmp) else None
                state["Paris server"] = f"asked {n} times, last answer: {answer}" + (f' "{title.group(1).decode(errors="replace")}"' if title else "")
                STOP.wait(120)


class Web:
    """A big file on the web, read from the start to the end. A broken connection is opened again at the same byte."""

    def __init__(self, part):
        (number, self.size), self.part = FILES[part], part
        self.url, self.pos, self.answer, self.breaks = ARCHIVE + str(number), 0, None, 0

    def connect(self):
        q = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-"} if self.pos else {})
        self.answer = urllib.request.urlopen(q, timeout=90)
        kind = self.answer.headers.get("Content-Type", "")
        if "html" in kind:
            raise PermissionError(f"HTTP {self.answer.status}, a web page instead of the file: " + re.sub(r"\s+", " ", self.answer.read(3000).decode(errors="replace"))[:300])
        if self.pos and self.answer.status != 206:  # the server starts from the beginning again
            left = self.pos
            while left:
                left -= len(self.answer.read(min(left, 1 << 22))) or left

    def pieces(self):
        while self.pos < self.size and not STOP.is_set():
            try:
                if self.answer is None:
                    self.connect()
                piece = self.answer.read(1 << 20)
                if not piece:
                    raise ConnectionError("connection closed early")
                self.pos += len(piece)
                self.breaks = 0
                yield piece
            except PermissionError:
                raise
            except urllib.error.HTTPError as e:
                if e.code in (401, 403, 404):
                    raise PermissionError(f"HTTP {e.code} {e.reason}: " + re.sub(r"\s+", " ", e.read(3000).decode(errors="replace"))[:300])
                self.again(f"HTTP {e.code} {e.reason}")
            except (OSError, http.client.HTTPException) as e:  # time-outs and broken connections
                self.again(repr(e)[:150])

    def again(self, why):
        self.answer, self.breaks = None, self.breaks + 1
        if self.breaks == 1 or self.breaks % 10 == 0:
            say(f"archive file {self.part}: {why} at {self.pos / 1e9:.2f} GB, going on from there")
        if self.breaks > 60:
            raise ConnectionError(f"no answer 60 times in a row, last: {why}")
        STOP.wait(min(5 * self.breaks, 60))


class Unpacked:
    """The unpacked bytes of a .gz stream, for tarfile. Downloading runs in its own thread, a few MB ahead."""

    def __init__(self, web):
        self.web, self.q, self.rest, self.error = web, queue.Queue(64), b"", None
        threading.Thread(target=self.load, daemon=True).start()

    def put(self, x):
        while not STOP.is_set():
            try:
                return self.q.put(x, timeout=1)
            except queue.Full:
                pass

    def load(self):
        try:
            for piece in self.web.pieces():
                self.put(piece)
        except Exception as e:
            self.error = e
        self.put(None)

    def chunks(self):
        d = zlib.decompressobj(31)
        while True:
            try:
                piece = self.q.get(timeout=1)
            except queue.Empty:
                if STOP.is_set():
                    return
                continue
            if piece is None:
                if self.error:
                    raise self.error
                return
            while piece:
                yield d.decompress(piece)
                piece = d.unused_data
                if d.eof:
                    d = zlib.decompressobj(31)

    def first(self):
        """Put the first 8 MB aside: a file cut in two at the end of the previous archive file goes on here."""
        parts = []
        while sum(map(len, parts)) < 8 << 20 and (c := next(self.it, None)) is not None:
            parts.append(c)
        with open(f"{OUT}/first{self.web.part}.part", "wb") as f:
            f.write(b"".join(parts)[:8 << 20])
        os.rename(f"{OUT}/first{self.web.part}.part", f"{OUT}/first{self.web.part}")
        data = b"".join(parts)
        header = data.find(b"ustar")  # every header should start at a multiple of 512 bytes
        return data[(header - 257) % 512:] if header >= 0 else data

    def read(self, n):
        if not hasattr(self, "it"):
            self.it = self.chunks()
            self.rest = self.first()
        parts, have = [self.rest], len(self.rest)
        while have < n:
            c = next(self.it, None)
            if c is None:
                break
            parts.append(c)
            have += len(c)
        data = b"".join(parts)
        self.rest = data[n:]
        return data[:n]


def pick(part, root):
    """Go through one archive file and keep the files of the Paris rooms."""
    web = Web(part)
    info = state[f"archive file {part}"] = {"web": web, "all": 0, "kept": 0, "since": 0, "last": "", "end": False}
    tar = tarfile.open(fileobj=Unpacked(web), mode="r|", bufsize=1 << 20, ignore_zeros=True)
    while not STOP.is_set():
        tar.members = []  # tarfile keeps a list of everything it has seen
        try:
            to, m = None, tar.next()
            if m is None:
                break
            info["all"] += 1
            info["since"] += 1
            info["last"] = m.name
            steps = m.name.split("/")
            at = next((i for i, s in enumerate(steps) if s in ROOMS), None)
            packed = re.search(r"v2[^/]*\.(zip|tar|tgz|tar\.gz)$", m.name, re.I)
            if not m.isfile() or ".." in steps or steps[-1].startswith("._") or "GNUFileParts" in m.name or (at is None and not packed):
                continue
            to = os.path.join(root, *steps[at:]) if at is not None else os.path.join(OUT, "packed", steps[-1])
            os.makedirs(os.path.dirname(to), exist_ok=True)
            tar.fileobj.seek(m.offset_data)
            with open(f"{to}.part{part}", "wb") as f:
                while f.tell() < m.size and (b := tar.fileobj.read(min(m.size - f.tell(), 1 << 20))):
                    f.write(b)
            if os.path.getsize(f"{to}.part{part}") != m.size:
                raise tarfile.ReadError("unexpected end of data")
            os.replace(f"{to}.part{part}", to)
            info["kept"] += 1
            info["since"] = 0
            if packed and at is None:
                say(f"archive file {part}: found {m.name}, {m.size / 1e9:.1f} GB, unpacking it")
                shutil.unpack_archive(to, os.path.join(OUT, "unpacked"))
                for room in ROOMS:
                    for d in glob.glob(os.path.join(OUT, "unpacked", "**", room), recursive=True):
                        shutil.copytree(d, os.path.join(root, room), dirs_exist_ok=True)
        except tarfile.ReadError as e:  # a file cut in two at the end of this archive file
            if web.pos < web.size:
                raise
            say(f"archive file {part}: its last entry ({info['last']}) goes on in the next archive file")
            if to and os.path.exists(f"{to}.part{part}"):
                CUT[part] = to, m.size
            break
    info["end"] = True


def join():
    """Put a recording together again that was cut in two at the border between two archive files."""
    for part, (to, size) in list(CUT.items()):
        first, half = f"{OUT}/first{part + 1}", f"{to}.part{part}"
        if not os.path.exists(first):
            continue
        need, data = size - os.path.getsize(half), open(first, "rb").read()
        try:  # headers of tar itself before the rest of the file
            while True:
                h = tarfile.TarInfo.frombuf(data[:512], "utf-8", "replace")
                data = data[512 + (-(-h.size // 512) * 512 if h.type in (b"x", b"g") else 0):]
                if h.type not in (b"V", b"x", b"g"):
                    break
        except tarfile.HeaderError:
            pass
        with open(half, "ab") as f:
            f.write(data[:need])
        os.replace(half, to)
        del CUT[part]
        say(f"put together again: {to}")


def archive(todo, root):
    while not STOP.is_set():
        try:
            part = todo.get_nowait()
        except queue.Empty:
            return
        try:
            pick(part, root)
            i = state[f"archive file {part}"]
            if not STOP.is_set():
                say(f"archive file {part}: read to the end, {i['all']} files inside, {i['kept']} of them from the Paris rooms")
        except Exception as e:
            if STOP.is_set():
                return
            del state[f"archive file {part}"]
            say(f"archive file {part}: STOPPED, {type(e).__name__}: {e}")
            if isinstance(e, PermissionError):
                return


def report():
    for name, s in list(state.items()):
        if isinstance(s, str):
            say(f"  {name}: {s}")
        elif not s["end"]:
            w = s["web"]
            speed, s["t"], s["p"] = (w.pos - s.get("p", 0)) / 1e6 / max(time.time() - s.get("t", START), 1), time.time(), w.pos
            say(f"  {name}: {w.pos / 1e9:.1f} of {w.size / 1e9:.1f} GB read, {speed:.0f} MB/s, now at {s['last'][-70:]}, {s['kept']} Paris files kept")


for d in (OUT, SAVE):
    os.makedirs(d, exist_ok=True)
A, B, final = OUT + "/from_paris", OUT + "/from_archive", OUT + "/BatvisionV2"
for d in (A, B):
    os.makedirs(d, exist_ok=True)
todo = queue.Queue()
for part in FILES:
    todo.put(part)
workers = [threading.Thread(target=paris, args=(A,), daemon=True)] + [threading.Thread(target=archive, args=(todo, B), daemon=True) for _ in range(2)]
for w in workers:
    w.start()
said, won = time.time() - 90, None
while won is None and time.time() - START < HOURS * 3600:
    time.sleep(2)
    if time.time() - said > (120 if time.time() - START < 900 else 600):
        said = time.time()
        report()
    join()
    for name, root in (("the Paris server", A), ("the research archive", B)):
        rows, missing, photos = check(root) if os.path.isdir(os.path.join(root, ROOMS[0])) else (0, 1, 0)
        # wait until the open archive files have moved on from the Paris rooms, and for missing photos until everything is read
        busy = root == B and any(isinstance(s, dict) and s["kept"] and not s["end"] and s["since"] < 200 for s in list(state.values()))
        if rows == RECORDINGS and not missing and not busy and (not photos or not any(w.is_alive() for w in workers[1:])):
            won = name, root
            break
    if won is None and not any(w.is_alive() for w in workers):
        break
    if won is None:
        time.sleep(3)
STOP.set()
if won is None:
    rows, missing, _ = check(B)
    report()
    sys.exit(f"STOPPED: no address delivered the data. From the archive: {rows} of {RECORDINGS} recordings in the tables, {missing} files missing")
say(f"the data came from {won[0]}, {(time.time() - START) / 60:.0f} minutes")
shutil.rmtree(final, ignore_errors=True)
os.rename(won[1], final)
target = os.path.join(SAVE, "BatvisionV2.zip")
with zipfile.ZipFile(target + ".part", "w", zipfile.ZIP_STORED) as z:
    for f in sorted(glob.glob(final + "/**/*", recursive=True)):
        if os.path.isfile(f) and not re.search(r"\.part\d$", f):
            z.write(f, os.path.relpath(f, OUT))
with zipfile.ZipFile(target + ".part") as z:
    bad = z.testzip()
if bad:
    sys.exit(f"STOPPED: the saved copy is damaged at {bad}")
os.rename(target + ".part", target)
n = {k: len(glob.glob(f"{final}/*/{k}/*")) for k in ("audio", "depth", "camera")}
print(f"DATA SAVED: {RECORDINGS} recordings in the tables, {n['audio']} sounds, {n['depth']} depth maps, {n['camera']} photos, {os.path.getsize(target) / 1e9:.1f} GB in one file", flush=True)
os._exit(0)
