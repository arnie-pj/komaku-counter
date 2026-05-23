import random
import pygame

# =========================
# パラメータ
# =========================
WIDTH, HEIGHT = 960, 540
FPS = 60

# チャット生成レート（msg/s）: 2秒ごとに [MIN..MAX] からランダムで変える
RATE_MIN = 1
RATE_MAX = 5
RATE_CHANGE_SEC = 2.0

# 押し上げアニメーション速度（px/s）
PUSH_ANIM_PX_PER_SEC = 900.0

# 見た目（チャット欄）
CHAT_RECT = pygame.Rect(560, 20, 380, 500)  # 右側にチャット欄
CHAT_BG = (255, 255, 255)
CHAT_BORDER = (210, 210, 210)

# ---- 左側パネル（画像貼り付け用）----
LEFT_BG = (0, 0, 0)
LEFT_IMAGE_PATH = "Picture1.png"
LEFT_IMAGE_PADDING = 24

# ---- フォントサイズ ----
FONT_USER_SIZE = 11
FONT_MSG_SIZE = 11
FONT_UI_SIZE = 13

# ---- レイアウト詰め ----
CHAT_INNER_PAD_X = 6
CHAT_INNER_PAD_Y = 6
ITEM_GAP = 2
ITEM_PAD_X = 4
ITEM_PAD_Y = 2
ICON_TEXT_GAP = 6
NAME_MSG_GAP = 6
NAME_MAX_RATIO = 0.45

AVATAR_RADIUS = 10

# ---- メンバー色・通常色・確率 ----
MEMBER_PROB = 0.5
COLOR_MEMBER_NAME = (40, 170, 80)
COLOR_VIEWER_NAME = (130, 130, 130)
COLOR_MESSAGE = (20, 20, 20)

# =========================
# チャット欄に流すデータ
# =========================
USERNAMES = [
    "アカウント", "akaunto", "account", "user", "ユーザー",
    "You! The! are", "かかか", "ききき"
]

MESSAGES = [
    "あにぱぱ最強！",
    "さすが！",
    "未来の国民栄誉賞！！",
    "かっこいい！",
    "キャー惚れちゃうー！！",
    "ファンになっちゃった！！",
    "もっとぐえー言ってー！",
    "水族館行きたーい！",
    "絶滅しないでー！！",
    "そんなことより仕事しろ"
]


MESSAGES = [
    "こんかぐゆ",
    "こまいぬ",
    "鼓膜はアマゾンで販売中",
    "こまく",
    "声が聞こえない",
    "そんな日もある",
    "こまこまこまく",
    "ほととぎす",
    "あいうえお",
    "かきくけこ"
]

# =========================
# フォント（日本語化け対策）
# =========================
def load_japanese_font(size: int, bold: bool = False) -> pygame.font.Font:
    candidates = [
        "Meiryo",
        "Noto Sans CJK JP", "Noto Sans JP", "Noto Sans",
        "IPAexGothic", "IPAGothic",
        "TakaoGothic",
        "Yu Gothic", "Meiryo", "MS Gothic",
        "Hiragino Sans", "Hiragino Kaku Gothic ProN",
    ]
    for name in candidates:
        path = pygame.font.match_font(name, bold=bold)
        if path:
            f = pygame.font.Font(path, size)
            f.set_bold(bold)
            return f
    f = pygame.font.Font(None, size)
    f.set_bold(bold)
    return f

# =========================
# ユーティリティ
# =========================
def fit_text(font: pygame.font.Font, text: str, max_width: int) -> str:
    if font.size(text)[0] <= max_width:
        return text
    ell = "…"
    lo, hi = 0, len(text)
    best = ell
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = text[:mid] + ell
        if font.size(cand)[0] <= max_width:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best

class ChatItem:
    def __init__(self, surf: pygame.Surface, y: float, target_y: float):
        self.surf = surf
        self.y = y
        self.target_y = target_y
        self.h = surf.get_height()

def make_chat_line(width: int, user_font, msg_font, username: str, message: str) -> pygame.Surface:
    text_h = max(user_font.get_height(), msg_font.get_height())
    line_h = max(AVATAR_RADIUS * 2, text_h) + ITEM_PAD_Y * 2
    surf = pygame.Surface((width, line_h), pygame.SRCALPHA)

    # アイコン（丸）
    cx = ITEM_PAD_X + AVATAR_RADIUS
    cy = line_h // 2
    color = (random.randint(60, 220), random.randint(60, 220), random.randint(60, 220))
    pygame.draw.circle(surf, color, (cx, cy), AVATAR_RADIUS)

    # テキスト領域
    text_x = ITEM_PAD_X + AVATAR_RADIUS * 2 + ICON_TEXT_GAP
    max_text_w = width - text_x - ITEM_PAD_X

    # @ + メンバー色（緑/灰）
    display_name = "@" + username
    is_member = (random.random() < MEMBER_PROB)
    name_color = COLOR_MEMBER_NAME if is_member else COLOR_VIEWER_NAME

    name_max_w = int(max_text_w * NAME_MAX_RATIO)
    uname = fit_text(user_font, display_name, max(10, name_max_w))
    uname_s = user_font.render(uname, True, name_color)

    remaining = max_text_w - uname_s.get_width() - NAME_MSG_GAP
    msg = fit_text(msg_font, message, max(10, remaining))
    msg_s = msg_font.render(msg, True, COLOR_MESSAGE)

    ty = (line_h - text_h) // 2
    surf.blit(uname_s, (text_x, ty))
    surf.blit(msg_s, (text_x + uname_s.get_width() + NAME_MSG_GAP, ty))
    return surf

def visible_width() -> int:
    return CHAT_RECT.width - CHAT_INNER_PAD_X * 2

def reflow_targets(chat_items: list[ChatItem]):
    y_cursor = CHAT_RECT.bottom - CHAT_INNER_PAD_Y
    for item in reversed(chat_items):
        y_cursor -= item.h
        item.target_y = y_cursor
        y_cursor -= ITEM_GAP

def cull_offscreen(chat_items: list[ChatItem]):
    top_limit = CHAT_RECT.top + CHAT_INNER_PAD_Y
    while chat_items and (chat_items[0].target_y + chat_items[0].h) < top_limit:
        chat_items.pop(0)

# ---- 追加: 左側画像の読み込み＆リサイズ ----
def load_and_scale_square_image(path: str, max_side: int) -> pygame.Surface | None:
    if max_side <= 0:
        return None
    try:
        img = pygame.image.load(path).convert_alpha()
    except Exception:
        return None

    # 正方形に「歪ませず」収めたい場合は、縦横比を維持して最大辺を合わせる
    w, h = img.get_width(), img.get_height()
    scale = max_side / max(w, h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    img = pygame.transform.smoothscale(img, (new_w, new_h))

    # 左側に「正方形枠」で見せたい場合：中央に配置するだけ（画像自体は比率維持）
    return img

# =========================
# メイン
# =========================
def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("YouTube画面シミュレータ（チャット欄テスト用）")

    user_font = load_japanese_font(FONT_USER_SIZE, bold=True)
    msg_font = load_japanese_font(FONT_MSG_SIZE, bold=False)
    ui_font = load_japanese_font(FONT_UI_SIZE, bold=False)

    jp_test = msg_font.render("日本語テスト", True, (0, 0, 0))
    font_ok = (jp_test.get_width() > 0)

    clock = pygame.time.Clock()
    chat_items: list[ChatItem] = []

    # 左側パネル定義
    LEFT_RECT = pygame.Rect(0, 0, CHAT_RECT.left, HEIGHT)

    # 左側画像ロード（1回だけ）
    max_side = min(LEFT_RECT.width, LEFT_RECT.height) - LEFT_IMAGE_PADDING * 2
    left_img = load_and_scale_square_image(LEFT_IMAGE_PATH, max_side)

    current_rate = random.randint(RATE_MIN, RATE_MAX)
    time_to_next = 1.0 / current_rate
    spawn_acc = 0.0
    rate_timer = 0.0

    running = True
    while running:
        dt = clock.tick(FPS) / 1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        # 2秒ごとにレート変更
        rate_timer += dt
        if rate_timer >= RATE_CHANGE_SEC:
            rate_timer -= RATE_CHANGE_SEC
            current_rate = random.randint(RATE_MIN, RATE_MAX)
            time_to_next = 1.0 / current_rate

        # メッセージ生成
        spawn_acc += dt
        spawned = 0
        while spawn_acc >= time_to_next:
            spawn_acc -= time_to_next
            spawned += 1

            username = random.choice(USERNAMES)
            message = random.choice(MESSAGES)
            line = make_chat_line(visible_width(), user_font, msg_font, username, message)

            start_y = CHAT_RECT.bottom + ITEM_GAP
            chat_items.append(ChatItem(line, start_y, start_y))

        # 押し上げ
        if spawned > 0:
            reflow_targets(chat_items)
            cull_offscreen(chat_items)
            reflow_targets(chat_items)

        # target_y へアニメーション移動
        max_step = PUSH_ANIM_PX_PER_SEC * dt
        for item in chat_items:
            dy = item.target_y - item.y
            if abs(dy) <= max_step:
                item.y = item.target_y
            else:
                item.y += max_step if dy > 0 else -max_step

        # =========================
        # 描画
        # =========================
        screen.fill((30, 30, 30))

        # 左側：黒背景
        pygame.draw.rect(screen, LEFT_BG, LEFT_RECT)

        # 左側：画像貼り付け（中央寄せ）
        if left_img is not None:
            img_x = LEFT_RECT.centerx - left_img.get_width() // 2
            img_y = LEFT_RECT.centery - left_img.get_height() // 2
            screen.blit(left_img, (img_x, img_y))
        else:
            # 画像が無いときの案内（必要なければ消してOK）
            msg = f"Place image: {LEFT_IMAGE_PATH}"
            screen.blit(ui_font.render(msg, True, (220, 220, 220)), (12, 12))

        # 右側：チャット欄
        pygame.draw.rect(screen, CHAT_BG, CHAT_RECT)
        pygame.draw.rect(screen, CHAT_BORDER, CHAT_RECT, width=2)

        old_clip = screen.get_clip()
        screen.set_clip(CHAT_RECT)

        x = CHAT_RECT.left + CHAT_INNER_PAD_X
        for item in chat_items:
            screen.blit(item.surf, (x, int(item.y)))

        screen.set_clip(old_clip)

        info = (
            f"rate:{current_rate} msg/s  font={FONT_USER_SIZE}/{FONT_MSG_SIZE}  "
            f"gap={ITEM_GAP} innerX={CHAT_INNER_PAD_X} img_pad={LEFT_IMAGE_PADDING}"
        )
        screen.blit(ui_font.render(info, True, (230, 230, 230)), (20, 20))

        if not font_ok:
            warn = "日本語が□になる場合: Ubuntuなら `sudo apt install fonts-noto-cjk` 等を入れて再実行"
            screen.blit(ui_font.render(warn, True, (255, 200, 80)), (20, 44))

        pygame.display.flip()

    pygame.quit()

if __name__ == "__main__":
    main()

