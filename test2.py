import time
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Deque
from collections import deque

import cv2
import numpy as np
import pygame
import mss


# =========================
# パラメータ（ここを触ればOK）
# =========================
FPS_UI = 60
CAPTURE_FPS = 10

MATCH_THRESHOLD = 0.90
TOPK_PER_TEMPLATE = 15
SUPPRESS_RADIUS = 0.25
MATCH_DOWNSCALE = 1.0

# 重複抑制（同一対象の多重検出を減らす）
NMS_IOU_THRESH = 0.60

# 同期移動 + x不変
X_TOL_PX = 10
Y_TOL_PX = 50
TRACK_TTL_FRAMES = 12

# dy推定（phaseCorrelate）
SHIFT_DOWNSCALE = 0.50
SHIFT_CANNY1 = 50
SHIFT_CANNY2 = 150
SHIFT_MIN_RESPONSE = 0.06

DY_INIT_PX = 6.0
DY_MAX_PX = 80.0
DY_SMOOTH_ALPHA = 0.35

# ★カウント安定化：新規検出は「確定後」に数える
CONFIRM_HITS = 2

# UI
PANEL_WIDTH = 320
FONT_SIZE = 18
BOX_THICKNESS = 2
DRAW_TRAILS = False
TRAIL_LEN = 5

JP_FONT_PATH = ""  # 例: "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


# =========================
# データ構造
# =========================
@dataclass
class Det:
    label: str
    bbox: Tuple[int, int, int, int]
    score: float

@dataclass
class Template:
    label: str
    gray: np.ndarray
    w: int
    h: int

@dataclass
class TrackedDet:
    label: str
    bbox: Tuple[int, int, int, int]
    score: float
    tid: int
    order: int          # 確定順（確定前は 0）
    hits: int
    confirmed: bool
    jump_frames: int
    y_err: float

@dataclass
class Track:
    tid: int
    label: str
    x1_fixed: int
    w: int
    h: int
    y1: int
    first_seen: int
    last_seen: int
    hits: int
    confirmed: bool
    order: int
    history: Deque[Tuple[int, Tuple[int, int, int, int]]]


# =========================
# ユーティリティ
# =========================
def bbox_center(b: Tuple[int, int, int, int]) -> Tuple[float, float]:
    x1, y1, x2, y2 = b
    return (x1 + x2) * 0.5, (y1 + y2) * 0.5

def iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0 else 0.0

def bgr_to_surface(bgr: np.ndarray) -> pygame.Surface:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return pygame.image.frombuffer(rgb.tobytes(), (w, h), "RGB")

def load_templates(folder: Path) -> List[Template]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    tpls: List[Template] = []
    for p in folder.glob("*"):
        if p.suffix.lower() not in exts:
            continue
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        if w < 4 or h < 4:
            continue
        tpls.append(Template(label=p.stem, gray=gray, w=w, h=h))
    tpls.sort(key=lambda t: t.label)
    return tpls

def scale_templates(templates: List[Template], scale: float) -> List[Template]:
    if abs(scale - 1.0) < 1e-9:
        return templates
    out: List[Template] = []
    for t in templates:
        g = cv2.resize(t.gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        h, w = g.shape[:2]
        if w < 4 or h < 4:
            continue
        out.append(Template(label=t.label, gray=g, w=w, h=h))
    return out

def nms_per_label(dets: List[Det], thr: float) -> List[Det]:
    by: Dict[str, List[Det]] = {}
    for d in dets:
        by.setdefault(d.label, []).append(d)
    kept: List[Det] = []
    for label, arr in by.items():
        arr.sort(key=lambda d: d.score, reverse=True)
        out: List[Det] = []
        for d in arr:
            ok = True
            for k in out:
                if iou(d.bbox, k.bbox) >= thr:
                    ok = False
                    break
            if ok:
                out.append(d)
        kept.extend(out)
    return kept

def find_japanese_font_path() -> Optional[str]:
    candidates = [
        JP_FONT_PATH,
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf",
        "/usr/share/fonts/truetype/takao-gothic/TakaoPGothic.ttf",
    ]
    for p in candidates:
        if p and Path(p).exists():
            return p
    return None

def draw_text(screen: pygame.Surface, font: pygame.font.Font, text: str, x: int, y: int,
              color=(0, 255, 0), bg=(0, 0, 0), alpha=160) -> None:
    s = font.render(text, True, color)
    w, h = s.get_size()
    bg_surf = pygame.Surface((w + 6, h + 4), pygame.SRCALPHA)
    bg_surf.fill((bg[0], bg[1], bg[2], alpha))
    screen.blit(bg_surf, (x - 3, y - 2))
    screen.blit(s, (x, y))


# =========================
# matchTemplate: 上位K
# =========================
def match_topk(frame_gray: np.ndarray, tpl: Template, thr: float, topk: int) -> List[Det]:
    H, W = frame_gray.shape[:2]
    if tpl.w > W or tpl.h > H:
        return []
    res = cv2.matchTemplate(frame_gray, tpl.gray, cv2.TM_CCOEFF_NORMED)

    dets: List[Det] = []
    sup_w = max(4, int(tpl.w * SUPPRESS_RADIUS))
    sup_h = max(4, int(tpl.h * SUPPRESS_RADIUS))

    res_work = res.copy()
    for _ in range(topk):
        _, maxv, _, maxloc = cv2.minMaxLoc(res_work)
        if maxv < thr:
            break
        x, y = maxloc
        x1, y1 = int(x), int(y)
        x2, y2 = x1 + tpl.w, y1 + tpl.h
        dets.append(Det(tpl.label, (x1, y1, x2, y2), float(maxv)))

        sx1 = max(0, x - sup_w)
        sy1 = max(0, y - sup_h)
        sx2 = min(res_work.shape[1], x + sup_w)
        sy2 = min(res_work.shape[0], y + sup_h)
        res_work[sy1:sy2, sx1:sx2] = -1.0

    return dets


# =========================
# 同期トラッカー（dyは外部から入力）
# =========================
class SyncTracker:
    def __init__(self):
        self.frame_idx = 0
        self.next_tid = 1
        self.next_confirm_order = 1

        self.tracks: List[Track] = []
        self.counts_by_label: Dict[str, int] = {}
        self.dy_est = float(DY_INIT_PX)

    def update(self, dets: List[Det], dy_meas: Optional[float]) -> Tuple[List[TrackedDet], Dict[str, int], List[Track], float]:
        self.frame_idx += 1
        fi = self.frame_idx

        if dy_meas is not None:
            dy = float(np.clip(dy_meas, 0.0, DY_MAX_PX))
            self.dy_est = DY_SMOOTH_ALPHA * dy + (1.0 - DY_SMOOTH_ALPHA) * self.dy_est

        candidates = []
        for ti, tr in enumerate(self.tracks):
            jump = fi - tr.last_seen
            pred_y1 = tr.y1 - self.dy_est * jump
            pred_cy = pred_y1 + tr.h * 0.5
            pred_xc = tr.x1_fixed + tr.w * 0.5

            for di, d in enumerate(dets):
                if d.label != tr.label:
                    continue
                dcx, dcy = bbox_center(d.bbox)
                if abs(dcx - pred_xc) > X_TOL_PX:
                    continue
                y_err = abs(dcy - pred_cy)
                if y_err > Y_TOL_PX:
                    continue
                score = (-y_err) + 2.0 * d.score
                candidates.append((score, ti, di, jump, float(y_err)))

        candidates.sort(reverse=True)

        used_t = set()
        used_d = set()
        det_to_track: Dict[int, Tuple[int, int, float]] = {}

        for score, ti, di, jump, y_err in candidates:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            det_to_track[di] = (ti, jump, y_err)

        tracked_out: List[TrackedDet] = []
        new_tracks: List[Track] = []

        # 既存更新
        for ti, tr in enumerate(self.tracks):
            if ti in used_t:
                di = None
                jump = 1
                y_err = 0.0
                for k, (tidx, jp, ye) in det_to_track.items():
                    if tidx == ti:
                        di = k
                        jump = jp
                        y_err = ye
                        break
                assert di is not None
                d = dets[di]
                x1, y1, x2, y2 = d.bbox

                tr.y1 = int(y1)
                tr.last_seen = fi
                tr.hits += 1

                if (not tr.confirmed) and (tr.hits >= CONFIRM_HITS):
                    tr.confirmed = True
                    tr.order = self.next_confirm_order
                    self.next_confirm_order += 1
                    self.counts_by_label[tr.label] = self.counts_by_label.get(tr.label, 0) + 1

                bbox = (tr.x1_fixed, tr.y1, tr.x1_fixed + tr.w, tr.y1 + tr.h)
                tr.history.append((fi, bbox))

                tracked_out.append(
                    TrackedDet(tr.label, bbox, d.score, tr.tid, tr.order, tr.hits, tr.confirmed, jump, y_err)
                )
                new_tracks.append(tr)
            else:
                if (fi - tr.last_seen) <= TRACK_TTL_FRAMES:
                    new_tracks.append(tr)

        self.tracks = new_tracks

        # 新規生成（確定しない）
        for di, d in enumerate(dets):
            if di in used_d:
                continue
            x1, y1, x2, y2 = d.bbox
            w = max(1, x2 - x1)
            h = max(1, y2 - y1)

            tr = Track(
                tid=self.next_tid,
                label=d.label,
                x1_fixed=int(x1),
                w=w,
                h=h,
                y1=int(y1),
                first_seen=fi,
                last_seen=fi,
                hits=1,
                confirmed=False,
                order=0,
                history=deque(maxlen=TRAIL_LEN),
            )
            self.next_tid += 1

            bbox = (tr.x1_fixed, tr.y1, tr.x1_fixed + tr.w, tr.y1 + tr.h)
            tr.history.append((fi, bbox))
            self.tracks.append(tr)

            tracked_out.append(
                TrackedDet(tr.label, bbox, d.score, tr.tid, 0, 1, False, 0, 0.0)
            )

        tracked_out.sort(key=lambda x: (x.label, x.order, -x.score))
        return tracked_out, dict(self.counts_by_label), list(self.tracks), float(self.dy_est)


# =========================
# ROI選択UI（Pygame）
# =========================
def select_region_pygame(sct: mss.mss, monitor_index: int = 1) -> Optional[Dict[str, int]]:
    mon = sct.monitors[monitor_index]
    shot = np.array(sct.grab(mon))  # BGRA
    bgr = cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    H, W = rgb.shape[:2]

    max_w, max_h = 1400, 900
    scale = min(max_w / W, max_h / H, 1.0)
    disp_w, disp_h = int(W * scale), int(H * scale)
    rgb_disp = cv2.resize(rgb, (disp_w, disp_h), interpolation=cv2.INTER_AREA)

    screen = pygame.display.set_mode((disp_w, disp_h))
    pygame.display.set_caption("注目領域の選択: Drag, Enter=OK, Esc=Quit")
    clock = pygame.time.Clock()

    font_path = find_japanese_font_path()
    font = pygame.font.Font(font_path, 22) if font_path else pygame.font.SysFont(None, 22)

    surf = pygame.image.frombuffer(rgb_disp.tobytes(), (disp_w, disp_h), "RGB")

    dragging = False
    x0 = y0 = x1 = y1 = 0

    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                return None
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    return None
                if ev.key == pygame.K_RETURN:
                    if (x0 != x1) and (y0 != y1):
                        rx1 = int(min(x0, x1) / scale)
                        ry1 = int(min(y0, y1) / scale)
                        rx2 = int(max(x0, x1) / scale)
                        ry2 = int(max(y0, y1) / scale)
                        rx1, ry1 = max(0, rx1), max(0, ry1)
                        rx2, ry2 = min(W, rx2), min(H, ry2)
                        if rx2 - rx1 >= 10 and ry2 - ry1 >= 10:
                            return {
                                "left": mon["left"] + rx1,
                                "top": mon["top"] + ry1,
                                "width": rx2 - rx1,
                                "height": ry2 - ry1,
                            }

            if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                dragging = True
                x0, y0 = ev.pos
                x1, y1 = ev.pos
            if ev.type == pygame.MOUSEMOTION and dragging:
                x1, y1 = ev.pos
            if ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
                dragging = False
                x1, y1 = ev.pos

        screen.blit(surf, (0, 0))
        if x0 != x1 and y0 != y1:
            rx, ry = min(x0, x1), min(y0, y1)
            rw, rh = abs(x1 - x0), abs(y1 - y0)
            pygame.draw.rect(screen, (0, 255, 0), (rx, ry, rw, rh), 2)

        screen.blit(font.render("Drag ROI, Enter=OK, Esc=Quit", True, (255, 255, 255)), (10, 10))
        pygame.display.flip()
        clock.tick(60)


# =========================
# ワーカースレッド（キャプチャ＋マッチング＋dy推定＋追跡）
#  - UIが重くならないように latest_seq を持ち、UI側は新規時のみ変換する
#  - stop要求が来たら早めに抜ける
# =========================
class Worker:
    def __init__(self, region: Dict[str, int], templates_match: List[Template], inv_scale: float):
        self.region = region
        self.templates_match = templates_match
        self.inv_scale = inv_scale

        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.tracker = SyncTracker()

        self.latest_bgr = np.zeros((region["height"], region["width"], 3), np.uint8)
        self.latest_tracked: List[TrackedDet] = []
        self.latest_counts: Dict[str, int] = {}
        self.latest_tracks: List[Track] = []
        self.latest_dy: float = float(DY_INIT_PX)
        self.latest_resp: float = 0.0
        self.latest_dy_meas: Optional[float] = None
        self.last_error: str = ""
        self.ready = threading.Event()

        self.latest_seq: int = 0

        self.thread = threading.Thread(target=self.run, daemon=True)

    def start(self):
        self.thread.start()

    def request_stop(self):
        self.stop.set()

    def join(self, timeout: float = 2.0):
        self.thread.join(timeout=timeout)

    def set_region(self, region: Dict[str, int]):
        with self.lock:
            self.region = region
            self.tracker = SyncTracker()
            self.latest_bgr = np.zeros((region["height"], region["width"], 3), np.uint8)
            self.latest_tracked = []
            self.latest_counts = {}
            self.latest_tracks = []
            self.latest_dy = float(DY_INIT_PX)
            self.latest_resp = 0.0
            self.latest_dy_meas = None
            self.last_error = ""
            self.ready.clear()
            self.latest_seq = 0

    def peek(self):
        with self.lock:
            return self.latest_seq, self.ready.is_set(), self.last_error

    def snapshot(self):
        with self.lock:
            return (
                self.latest_seq,
                self.latest_bgr.copy(),
                list(self.latest_tracked),
                dict(self.latest_counts),
                list(self.latest_tracks),
                float(self.latest_dy),
                float(self.latest_resp),
                self.latest_dy_meas,
                self.last_error,
            )

    def _choose_dy(self, dy_raw_full: float, dy_prev: float) -> float:
        a = float(np.clip(dy_raw_full, 0.0, DY_MAX_PX))
        b = float(np.clip(-dy_raw_full, 0.0, DY_MAX_PX))
        return a if abs(a - dy_prev) <= abs(b - dy_prev) else b

    def run(self):
        interval = 1.0 / max(1, CAPTURE_FPS)

        prev_edge = None
        hann = None

        with mss.mss() as sct:
            while not self.stop.is_set():
                t0 = time.time()
                try:
                    with self.lock:
                        region = dict(self.region)

                    grab = np.array(sct.grab(region))  # BGRA
                    frame_bgr = cv2.cvtColor(grab, cv2.COLOR_BGRA2BGR)

                    gray_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                    small = cv2.resize(gray_full, None, fx=SHIFT_DOWNSCALE, fy=SHIFT_DOWNSCALE, interpolation=cv2.INTER_AREA)
                    edge = cv2.Canny(small, SHIFT_CANNY1, SHIFT_CANNY2)
                    edge_f = np.float32(edge)

                    if hann is None or hann.shape != edge_f.shape:
                        hann = cv2.createHanningWindow((edge_f.shape[1], edge_f.shape[0]), cv2.CV_32F)

                    dy_meas = None
                    resp = 0.0
                    if prev_edge is not None and prev_edge.shape == edge_f.shape:
                        (dx, dy), resp = cv2.phaseCorrelate(prev_edge, edge_f, hann)
                        if resp >= SHIFT_MIN_RESPONSE:
                            dy_raw_full = float(dy) / SHIFT_DOWNSCALE
                            dy_prev = float(self.tracker.dy_est)
                            dy_meas = self._choose_dy(dy_raw_full, dy_prev)

                    prev_edge = edge_f

                    if self.stop.is_set():
                        break

                    # マッチング
                    if abs(MATCH_DOWNSCALE - 1.0) < 1e-9:
                        gray = gray_full
                        dets_raw: List[Det] = []
                        for tpl in self.templates_match:
                            if self.stop.is_set():
                                break
                            dets_raw.extend(match_topk(gray, tpl, MATCH_THRESHOLD, TOPK_PER_TEMPLATE))
                    else:
                        frame_small = cv2.resize(frame_bgr, None, fx=MATCH_DOWNSCALE, fy=MATCH_DOWNSCALE, interpolation=cv2.INTER_AREA)
                        gray = cv2.cvtColor(frame_small, cv2.COLOR_BGR2GRAY)
                        dets_raw = []
                        for tpl in self.templates_match:
                            if self.stop.is_set():
                                break
                            dets_raw.extend(match_topk(gray, tpl, MATCH_THRESHOLD, TOPK_PER_TEMPLATE))
                        if dets_raw:
                            inv = self.inv_scale
                            for d in dets_raw:
                                x1, y1, x2, y2 = d.bbox
                                d.bbox = (int(x1 * inv), int(y1 * inv), int(x2 * inv), int(y2 * inv))

                    dets_raw = nms_per_label(dets_raw, NMS_IOU_THRESH)

                    tracked, counts, tracks, dy_est = self.tracker.update(dets_raw, dy_meas)

                    with self.lock:
                        self.latest_bgr = frame_bgr
                        self.latest_tracked = tracked
                        self.latest_counts = counts
                        self.latest_tracks = tracks
                        self.latest_dy = dy_est
                        self.latest_resp = float(resp)
                        self.latest_dy_meas = dy_meas
                        self.last_error = ""
                        self.latest_seq += 1

                    self.ready.set()

                except Exception as e:
                    with self.lock:
                        self.last_error = f"{type(e).__name__}: {e}"

                dt = time.time() - t0
                sleep_t = interval - dt
                if sleep_t > 0:
                    time.sleep(sleep_t)


# =========================
# main
# =========================
def main():
    pygame.init()
    pygame.font.init()

    font_path = find_japanese_font_path()
    font = pygame.font.Font(font_path, FONT_SIZE) if font_path else pygame.font.SysFont(None, FONT_SIZE)
    font30 = pygame.font.Font(font_path, 30) if font_path else pygame.font.SysFont(None, 30)
    font40 = pygame.font.Font(font_path, 40) if font_path else pygame.font.SysFont(None, 40)
    clock = pygame.time.Clock()

    tpl_dir = Path("templates")
    templates = load_templates(tpl_dir)
    if not templates:
        print("[ERROR] templates/ に画像がありません")
        return

    templates_match = scale_templates(templates, MATCH_DOWNSCALE)
    if not templates_match:
        print("[ERROR] テンプレが小さすぎて無効になりました。MATCH_DOWNSCALE を上げてください。")
        return
    inv_scale = (1.0 / MATCH_DOWNSCALE) if abs(MATCH_DOWNSCALE - 1.0) > 1e-9 else 1.0

    with mss.mss() as sct:
        region = select_region_pygame(sct, monitor_index=1)
        if region is None:
            return

        cap_w, cap_h = region["width"], region["height"]
        screen = pygame.display.set_mode((cap_w + PANEL_WIDTH, cap_h))
        pygame.display.set_caption("鼓膜カウンター（テンプレートマッチングベース）")

        worker = Worker(region, templates_match, inv_scale)
        worker.start()

        last_seq = -1
        cached_surface = None
        cached_tracked: List[TrackedDet] = []
        cached_counts: Dict[str, int] = {}
        cached_tracks: List[Track] = []
        cached_dy = 0.0
        cached_resp = 0.0
        cached_dy_meas = None
        cached_error = ""

        running = True
        try:
            while running:
                # 1) イベント処理を最優先
                for ev in pygame.event.get():
                    if ev.type == pygame.QUIT:
                        running = False
                        worker.request_stop()
                        break
                    if ev.type == pygame.KEYDOWN:
                        if ev.key == pygame.K_ESCAPE:
                            running = False
                            worker.request_stop()
                            break
                        if ev.key == pygame.K_r:
                            reg2 = select_region_pygame(sct, monitor_index=1)
                            if reg2 is not None:
                                region = reg2
                                cap_w, cap_h = region["width"], region["height"]
                                screen = pygame.display.set_mode((cap_w + PANEL_WIDTH, cap_h))
                                worker.set_region(region)
                                last_seq = -1
                                cached_surface = None

                if not running:
                    break  # ESC押下後に重い処理へ行かない

                # 2) 新規フレームが来た時だけ画像変換
                seq, ready, err = worker.peek()
                if not ready:
                    screen.fill((0, 0, 0))
                    screen.blit(font.render("Capturing... (wait a moment)", True, (255, 255, 255)), (20, 20))
                    if err:
                        screen.blit(font.render(err[:60], True, (255, 120, 120)), (20, 50))
                    pygame.display.flip()
                    clock.tick(FPS_UI)
                    continue

                if seq != last_seq:
                    (seq2, frame_bgr, tracked, counts, tracks, dy, resp, dy_meas, last_error) = worker.snapshot()
                    last_seq = seq2
                    cached_surface = bgr_to_surface(frame_bgr)
                    cached_tracked = tracked
                    cached_counts = counts
                    cached_tracks = tracks
                    cached_dy = dy
                    cached_resp = resp
                    cached_dy_meas = dy_meas
                    cached_error = last_error

                # 3) 描画
                if cached_surface is not None:
                    screen.blit(cached_surface, (0, 0))

                for td in cached_tracked:
                    x1, y1, x2, y2 = td.bbox
                    pygame.draw.rect(screen, (0, 255, 0), pygame.Rect(x1, y1, x2 - x1, y2 - y1), BOX_THICKNESS)

                pygame.draw.rect(screen, (20, 20, 20), pygame.Rect(cap_w, 0, PANEL_WIDTH, cap_h))
                y = 10
                screen.blit(font.render("Counts (confirmed)", True, (240, 240, 240)), (cap_w + 10, y))
                y += FONT_SIZE + 8

                items = sorted(cached_counts.items(), key=lambda kv: (-kv[1], kv[0]))
                for label, cnt in items[:18]:
                    screen.blit(font.render(f"{label}: {cnt}", True, (220, 220, 220)), (cap_w + 10, y))
                    y += FONT_SIZE + 4

                y += 8
                screen.blit(font.render(f"dy_est={cached_dy:.2f}", True, (200, 200, 200)), (cap_w + 10, y))
                y += FONT_SIZE + 2
                screen.blit(font.render(f"dy_meas={(cached_dy_meas if cached_dy_meas is not None else 'None')}", True, (200, 200, 200)), (cap_w + 10, y))
                y += FONT_SIZE + 2
                screen.blit(font.render(f"phase_resp={cached_resp:.2f}", True, (200, 200, 200)), (cap_w + 10, y))
                y += FONT_SIZE + 6
                screen.blit(font.render("R: reselect ROI / ESC: quit", True, (200, 200, 200)), (cap_w + 10, y))

                # print(cached_error)
                if True: # cached_error:
                    # =========================
                    # 鼓膜総カウント数（テンプレ別合計）を右パネル最下部に表示
                    # =========================
                    total_count = sum(cached_counts.values())

                    title_surf = font30.render("鼓膜総カウント数", True, (240, 240, 240))
                    value_surf = font40.render(f"{total_count}個", True, (255, 255, 255))

                    # パネル下端に固定（少し余白）
                    pad_bottom = 12
                    gap = 6
                    y_total = cap_h - (title_surf.get_height() + gap + value_surf.get_height() + pad_bottom)

                    screen.blit(title_surf, (cap_w + 10, y_total))
                    screen.blit(value_surf, (cap_w + 10, y_total + title_surf.get_height() + gap))

                pygame.display.flip()
                clock.tick(FPS_UI)

        finally:
            worker.request_stop()
            worker.join(timeout=1.0)
            pygame.quit()


if __name__ == "__main__":
    main()

