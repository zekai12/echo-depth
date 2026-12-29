"""Get the Paris data (BatVision V2, 6 GB) from whichever official address answers first.

1. The authors' own server in Paris: one zip file per room.
2. Their copy in the French national research archive, doi.org/10.57745/HYLZNL: 5 files of .tar.gz, 168.5 GB, together with the big
   Berkeley data. This script looks into them at 160 places, finds the part with the Paris rooms and downloads only that part.

Servers that are down are asked again every 2 minutes. A connection that breaks is opened again at the same byte. If an address
refuses programs, this script says so and leaves it alone.
Data: BatVision, Brunetto et al., IROS 2023, licence CC BY-SA 4.0.

  python get_bv2.py /tmp/bv2 /kaggle/working/bv2_zips     # folder for the files, folder for one zip of them
"""
import csv, glob, http.client, itertools, os, queue, re, shutil, subprocess, sys, tarfile, threading, time, urllib.error, urllib.request, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

OUT, SAVE = sys.argv[1], sys.argv[2]
HOURS = 10.5  # give up after this time
PARIS = "https://cloud.minesparis.psl.eu/index.php/s/qurl3oySgTmT85M/download?path=%2FBatvisionV2&files="
ARCHIVE = "https://entrepot.recherche.data.gouv.fr/api/access/datafile/"
FILES = {0: (627779, 36858622568), 1: (627781, 37038443764), 2: (627782, 37196220168), 3: (627790, 36560507311), 4: (627791, 20882628724)}
ROOMS = ["Attic", "Salle_Chevalier", "Salle_des_Colonnes", "3rd_Floor_Luxembourg", "Outdoor_Cobblestone_Path", "2ndFloorLuxembourg", "V119_Cake_Corridors"]
RECORDINGS = 3120
START, STOP, LOCK = time.time(), threading.Event(), threading.Lock()
state = {}  # what each download is doing, for the log
CUT = {}  # Paris files that were cut in two at the end of an archive file
BEGAN = {}  # the first file that every reader found


class NotNow(Exception):
    """The server is down or in maintenance."""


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
    """One of the big files on the web, read from a given byte on. A broken connection is opened again at the same byte."""

    def __init__(self, part, start=0):
        (number, self.size), self.part = FILES[part], part
        self.url, self.start, self.pos, self.answer, self.breaks = ARCHIVE + str(number), start, start, None, 0

    def connect(self):
        q = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-"} if self.pos else {})
        try:
            self.answer = urllib.request.urlopen(q, timeout=90)
        except urllib.error.HTTPError as e:
            page = re.sub(r"<(script|style).*?</\1>|<[^>]*>|\s+", " ", e.read(20000).decode(errors="replace"), flags=re.S)
            text = f"HTTP {e.code} {e.reason}: " + re.sub(r"\s+", " ", page).strip()[:200]
            raise (PermissionError if e.code in (401, 403, 404) else NotNow)(text)
        kind = self.answer.headers.get("Content-Type", "")
        if "html" in kind:
            raise PermissionError(f"HTTP {self.answer.status}, a web page instead of the file: " + re.sub(r"\s+", " ", self.answer.read(3000).decode(errors="replace"))[:300])
        if self.pos and self.answer.status != 206:
            raise PermissionError("this server only sends whole files")

    def pieces(self):
        while self.pos < self.size and not STOP.is_set():
            try:
                if self.answer is None:
                    self.connect()
                piece = self.answer.read(1 << 18)
                if not piece:
                    raise ConnectionError("connection closed early")
                self.pos += len(piece)
                self.breaks = 0
                yield piece
            except PermissionError:
                raise
            except (OSError, http.client.HTTPException, NotNow) as e:  # time-outs and broken connections
                self.answer, self.breaks = None, self.breaks + 1
                if self.breaks == 5:
                    raise NotNow(f"no answer 5 times in a row, last: {str(e)[:250]}")
                STOP.wait(5 * self.breaks)


# Unpacking a .gz file from the middle on. It consists of blocks that start at any bit, and every block can point back to the 32 kB
# before it. So: try all bits where a block could start, and unpack twice, with two different guesses for the 32 kB nobody knows.
# What is equal in both is right. After 32 kB of that nothing unknown is left, and everything from there on is exact.
ONE = bytes(range(256)) * 128
TWO = bytes(255 - b for b in ONE)


def starts(data):
    """Bits where a block may start. Nearly all of them are wrong, unpacking shows which are right."""
    bits = np.unpackbits(np.frombuffer(data, np.uint8), bitorder="little")
    number = lambda at, n: sum(bits[at + i].astype(np.int32) << i for i in range(n))
    p = np.flatnonzero((bits[:-83] == 0) & (bits[1:-82] == 0) & (bits[2:-81] == 1))  # a block with a code of its own
    p = p[(number(p + 3, 5) < 30) & (number(p + 8, 5) < 30)]
    count, room = number(p + 13, 4) + 4, 0
    for j in range(19):
        length = number(p + 17 + 3 * j, 3)
        room = room + np.where((j < count) & (length > 0), 128 >> length, 0)
    x = np.frombuffer(data, np.uint8).astype(np.int32)
    two = x[:-1] + 256 * x[1:]
    q = np.flatnonzero((two[1:-2] ^ two[3:]) == 0xFFFF) + 1  # a block that is not compressed: its length and the inverse of it
    return sorted([(int(b), False) for b in p[room == 128]] + [(int(b) * 8, True) for b in q[x[q - 1] < 32]])


def begin(data, bit, stored):
    """The compressed bytes from this bit on. Unpacking can only start at a full byte, so empty blocks fill up the first one."""
    byte, n = divmod(bit, 8)
    if stored:
        return b"\0" + data[byte:]
    blocks = [(0, 1), (1, 2), (0, 7)] * ((n if n % 2 == 0 else (n - 5) % 8) // 2)  # empty blocks of 10 bits, and one of 93 for odd numbers
    if n % 2:
        blocks += [(0, 1), (2, 2), (0, 5), (0, 5), (15, 4)] + [(int(i in (2, 17)), 3) for i in range(19)] + [(1, 1), (127, 7), (1, 1), (107, 7), (0, 3)]
    number = length = 0
    for value, size in blocks:
        number |= value << length
        length += size
    return (number | data[byte] >> n << length).to_bytes((length + 8 - n) // 8, "little") + data[byte + 1:]


def from_middle(pieces):
    """Unpacked bytes from somewhere in the middle of a .gz file on. pieces: the bytes of the file from there on."""
    data, size, tried = b"", 1 << 18, 0
    while size <= 1 << 22:
        while len(data) < 2 * size and (piece := next(pieces, None)):
            data += piece
        for bit, stored in starts(data[:size]) if len(data) > 1000 else []:
            if bit < tried:
                continue
            tried = bit + 1
            both = [zlib.decompressobj(-15, zdict=w) for w in (ONE, TWO)]
            try:
                both[0].copy().decompress(begin(data[:bit // 8 + 1000], bit, stored))  # most wrong ones end here
                out = [d.decompress(begin(data, bit, stored)) for d in both]
            except zlib.error:
                continue
            if len(out[0]) < 100000:
                continue
            while True:
                wrong = np.flatnonzero(np.frombuffer(out[0], np.uint8) != np.frombuffer(out[1], np.uint8))
                known = out[0][wrong[-1] + 1 if len(wrong) else 0:]
                if len(known) >= 32768 or both[0].eof or not (piece := next(pieces, None)):
                    break
                out = [o[-65536:] + d.decompress(piece) for o, d in zip(out, both)]
            yield known
            yield from from_start(itertools.chain([both[0].unused_data], pieces), both[0])
            return
        size *= 2


def from_start(pieces, d=None):
    """Unpacked bytes of a .gz file, which can consist of several files in a row."""
    skip = 8 if d else 0  # begun in the middle: the checksum at the end can't be tested and is left out
    d = d or zlib.decompressobj(31)
    for piece in pieces:
        while piece:
            if d.eof and skip:
                piece, skip = piece[skip:], skip - min(skip, len(piece))
                continue
            if d.eof:
                if piece[0] != 0x1F:  # not another .gz file, only filling
                    return
                d = zlib.decompressobj(31)
            yield d.decompress(piece)
            piece = d.unused_data


def headers(data):
    """The tar headers in a piece of an unpacked tar file: (position, header)."""
    at = data.find(b"ustar")
    while at >= 0:
        if at >= 257:
            try:
                yield at - 257, tarfile.TarInfo.frombuf(data[at - 257:at + 255], "utf-8", "replace")
            except tarfile.HeaderError:
                pass
        at = data.find(b"ustar", at + 1)


def in_paris(name):
    steps = name.split("/")
    return next((i for i, s in enumerate(steps) if s in ROOMS), None) if not steps[-1].startswith("._") and "GNUFileParts" not in name else None


def look(part, at):
    """The name of the first file after this place in an archive file. The first 8 MB of every archive file are kept, see join."""
    web, data = Web(part, at), b""
    for piece in (from_middle if at else from_start)(web.pieces()):
        data += piece
        name = next((h.name for _, h in headers(data) if h.isfile()), None)
        if name and (at or len(data) > 8 << 20) or web.pos - at > 24 << 20:
            break
    if not at:
        open(f"{OUT}/first{part}", "wb").write(data[:8 << 20])
    return name


def search(n):
    """Which part of the archive files holds the Paris rooms? Looks at n places in each. Returns (archive file, start, a place near the end)."""
    places = [(part, size * i // n) for part, (_, size) in FILES.items() for i in range(n)]
    pool = ThreadPoolExecutor(4)
    try:
        names = dict(zip(places, pool.map(lambda p: look(*p) or "?", places)))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    found = []
    for part, (_, size) in FILES.items():
        at = [p for q, p in places if q == part]
        yes = [in_paris(names[part, p]) is not None for p in at]
        folders = list(dict.fromkeys("/".join(names[part, p].split("/")[:-1][:3]) for p in at))
        say(f"archive file {part}: {sum(yes)} of {n} places are in the Paris rooms. Folders seen: {', '.join(folders)[:300]}")
        if any(yes):
            first, last = yes.index(True), n - 1 - yes[::-1].index(True)
            low, high = at[first - 1] if first else 0, at[first]
            while high - low > 40 << 20:  # find the beginning more exactly
                middle = (low + high) // 2
                low, high = (low, middle) if in_paris(look(part, middle) or "?") is not None else (middle, high)
            found.append((part, low, at[last]))
    return found


class Unpacked:
    """An archive file from one place on, as tarfile wants to read it. Downloading runs in its own thread, a few MB ahead."""

    def __init__(self, web):
        self.web, self.q, self.rest, self.error = web, queue.Queue(256), None, None
        threading.Thread(target=self.load, daemon=True).start()

    def load(self):
        try:
            for piece in self.web.pieces():
                self.q.put(piece)
        except Exception as e:
            self.error = e
        self.q.put(None)

    def pieces(self):
        while (piece := self.q.get()) is not None:
            yield piece
        if self.error:
            raise self.error

    def read(self, n):
        if self.rest is None:  # begin at the first header
            self.unpacked, data, h = (from_middle if self.web.start else from_start)(self.pieces()), b"", None
            while h is None and (piece := next(self.unpacked, None)) is not None:
                data = data[-1 << 20:] + piece if self.web.start else data + piece
                h = next(headers(data), None)
            self.rest = data[h[0] % 512 if not self.web.start else h[0]:] if h else b""
        parts, have = [self.rest], len(self.rest)
        while have < n and (piece := next(self.unpacked, None)) is not None:
            parts.append(piece)
            have += len(piece)
        data = b"".join(parts)
        self.rest = data[n:]
        return data[:n]


def pick(part, start, last, after, root):
    """Read an archive file from one place on and keep the files of the Paris rooms. Stops where the next reader (after) began."""
    web = Web(part, start)
    info = state[part, start] = {"web": web, "kept": 0, "since": 0, "now": ""}
    tar = tarfile.open(fileobj=Unpacked(web), mode="r|", bufsize=1 << 20, ignore_zeros=True)
    to = None
    while not STOP.is_set():
        tar.members = []  # tarfile keeps a list of everything it has seen
        try:
            to, m = None, tar.next()
            if m is None:
                break
            BEGAN.setdefault((part, start), m.name)
            info["now"], info["since"] = m.name, info["since"] + 1
            if after and m.name == BEGAN.get((part, after)) or not after and web.pos > last and info["since"] > 300:
                break
            at = in_paris(m.name)
            if at is None or not m.isfile() or ".." in m.name.split("/"):
                continue
            to = os.path.join(root, *m.name.split("/")[at:])
            os.makedirs(os.path.dirname(to), exist_ok=True)
            half = f"{to}.part{part}.{start}"
            tar.fileobj.seek(m.offset_data)
            with open(half, "wb") as f:
                while f.tell() < m.size and (b := tar.fileobj.read(min(m.size - f.tell(), 1 << 20))):
                    f.write(b)
            if os.path.getsize(half) != m.size:
                raise tarfile.ReadError("unexpected end of data")
            os.replace(half, to)
            info["kept"], info["since"] = info["kept"] + 1, 0
        except tarfile.ReadError:  # a file cut in two at the end of this archive file
            if web.pos < web.size:
                raise
            if to and os.path.exists(half):
                CUT[part] = to, half, m.size
            break
    say(f"archive file {part}: {(web.pos - start) / 1e9:.2f} GB read, {info['kept']} files of the Paris rooms kept")
    del state[part, start]


def join():
    """Put a recording together again that was cut in two at the border between two archive files."""
    for part, (to, half, size) in list(CUT.items()):
        need, data = size - os.path.getsize(half), open(f"{OUT}/first{part + 1}", "rb").read()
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


def archive(root):
    """The research archive, asked again every 2 minutes until it answers."""
    n = 0
    while not STOP.is_set():
        n += 1
        try:
            look(4, 0)
            state["research archive"] = "it answers, looking for the Paris rooms"
            say("research archive: " + state["research archive"])
            found = search(32) or search(128)
            if not found:
                raise LookupError("the Paris rooms are not in there, or under other names")
            jobs = []
            for part, start, last in found:
                k = 3 if last - start > 300e6 else 1  # three readers at the same time
                at = [start + (last - start) * i // k for i in range(k)]
                jobs += [(part, a, last, b, root) for a, b in zip(at, at[1:] + [None])]
            say(f"reading about {sum(last - start for _, start, last in found) / 1e9:.1f} GB in {len(jobs)} pieces")
            state["research archive"] = "delivering"
            with ThreadPoolExecutor(3) as pool:
                list(pool.map(lambda j: pick(*j), jobs))
            join()
            state["research archive"] = "done, %d recordings in the tables, %d files and %d photos missing" % check(root)
            return say("research archive: " + state["research archive"])
        except NotNow as e:
            state["research archive"] = f"asked {n} times, last answer: {e}"
        except Exception as e:  # it refuses programs, or something this script doesn't know
            state["research archive"] = f"STOPPED, {type(e).__name__}: {e}"
            return say("research archive: " + state["research archive"])
        STOP.wait(120)


def report():
    for name, s in list(state.items()):
        if isinstance(s, str):
            say(f"  {name}: {s}")
        else:
            w = s["web"]
            speed, s["time"], s["pos"] = (w.pos - s.get("pos", w.start)) / 1e6 / max(time.time() - s.get("time", START), 1), time.time(), w.pos
            say(f"  archive file {name[0]}: {(w.pos - w.start) / 1e9:.2f} GB read, {speed:.1f} MB/s, now at {s['now'][-70:]}, {s['kept']} files kept")


A, B, final = OUT + "/from_paris", OUT + "/from_archive", OUT + "/BatvisionV2"
for d in (A, B, SAVE):
    os.makedirs(d, exist_ok=True)
workers = [threading.Thread(target=paris, args=(A,), daemon=True), threading.Thread(target=archive, args=(B,), daemon=True)]
for w in workers:
    w.start()
said, won, alive = time.time() - 90, None, True
while won is None and alive and time.time() - START < 3600 * (HOURS + (os.listdir(A) + os.listdir(B) != [])):  # an hour more if data is coming
    time.sleep(3)
    if time.time() - said > (120 if time.time() - START < 900 else 600):
        said = time.time()
        report()
    alive = any(w.is_alive() for w in workers)
    for name, root in (("the Paris server", A), ("the research archive", B)):
        rows, missing, photos = check(root) if os.listdir(root) else (0, 1, 0)
        if rows == RECORDINGS and not missing and (not photos or root == A or not workers[1].is_alive()):
            won = name, root
            break
STOP.set()
if won is None:
    report()
    sys.exit("STOPPED: no address delivered the data")
say(f"the data came from {won[0]}, {(time.time() - START) / 60:.0f} minutes")
shutil.rmtree(final, ignore_errors=True)
os.rename(won[1], final)
for f in glob.glob(final + "/**/*.part*", recursive=True):  # halves of files that were loaded twice
    os.remove(f)
target = os.path.join(SAVE, "BatvisionV2.zip")
with zipfile.ZipFile(target + ".part", "w", zipfile.ZIP_STORED) as z:
    for f in sorted(glob.glob(final + "/**/*", recursive=True)):
        if os.path.isfile(f):
            z.write(f, os.path.relpath(f, OUT))
with zipfile.ZipFile(target + ".part") as z:
    bad = z.testzip()
if bad:
    sys.exit(f"STOPPED: the saved copy is damaged at {bad}")
os.rename(target + ".part", target)
n = {k: len(glob.glob(f"{final}/*/{k}/*")) for k in ("audio", "depth", "camera")}
print(f"DATA SAVED: {RECORDINGS} recordings in the tables, {n['audio']} sounds, {n['depth']} depth maps, {n['camera']} photos, {os.path.getsize(target) / 1e9:.1f} GB in one file", flush=True)
os._exit(0)
