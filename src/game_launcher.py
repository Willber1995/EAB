"""从模拟器启动游戏、等待登录并进入主大厅，以及每日任务所需的界面导航。

弹窗扩展点：每日签到、限时活动等登录弹窗尚未内置处理逻辑。实现
``PopupHandler`` 后用 ``register_popup_handler()`` 注册即可，启动器和返回
主大厅的循环会在判定界面前先交给处理器；未注册时只记录警告，不盲目点击。
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Iterable, Optional, Protocol

import cv2
import numpy as np

logger = logging.getLogger(__name__)

LOGICAL_W, LOGICAL_H = 1280, 720
LOBBY_REVEAL_POINT = (640, 360)
TITLE_TAP_POINT = (640, 595)
BACK_BUTTON = (40, 30)
UNKNOWN_HINT_SECONDS = 15.0
UNKNOWN_BACK_MAX = 4
UNKNOWN_BACK_GRACE_SECONDS = 3.0

# 常见客户端包名；国服（zlongame）优先，找不到时再按包名中的 epicseven 兜底。
GAME_PACKAGES = (
    "com.zlongame.cn.epicseven",
    "com.smilegate.epicseven",
    "com.smilegate.epicseven.stove",
)

TASK_LABELS = {
    "wake": "唤醒并进入大厅",
    "shop": "秘密商店",
    "penguin": "企鹅购买",
    "chaos": "次元探索",
    "arena": "竞技场清票",
    "event": "阿蒂娜的铁匠之路",
}

# 1280x720 下的非消耗导航：只打开各活动起始画面，不点击购买/刷新/开始探索/挑战。
# 步骤类型：
#   ("tap", x, y, 点击后等待秒数)
#   ("repeat_until", x, y, 锚点模板名, 超时秒数, 重试间隔)  重复点击直至锚点出现
#   ("wait_anchor", 锚点模板名, 超时秒数)                  只等待，不再点击
# 多步路径用图标锚点等待过场动画结束，避免过渡期间点击丢失后一路点空。
NAV_STEPS = {
    "shop": (("tap", 60, 345, 2.5),),
    "penguin": (
        ("tap", 60, 185, 0.5),
        ("repeat_until", 1180, 175, "nav_forest_egg.png", 15.0, 1.0),
        ("tap", 1085, 650, 0.0),
        ("wait_anchor", "nav_growth_altar.png", 10.0),
    ),
    "chaos": (
        ("repeat_until", 1200, 320, "nav_battle_menu.png", 15.0, 2.0),
        ("repeat_until", 150, 350, "nav_chaos_entry.png", 15.0, 1.0),
        # 点“进入探查”后可能停在甲板（开始探查/继续），也可能直接回到局内地图；
        # 不再要求必须匹配甲板背景，只要离开“进入探查”子页就交给探索 bot。
        ("leave_anchor", 1080, 660, "nav_chaos_entry.png", 10.0, 1.0),
    ),
    "event": (("tap", 820, 650, 3.5),),
}
NAV_ANCHOR_THRESHOLD = 0.88


class PopupHandler(Protocol):
    """登录后或返回大厅途中出现的弹窗处理器。"""

    name: str

    def matches(self, screen: np.ndarray) -> bool:
        """画面是否属于本处理器负责的弹窗。"""

    def handle(self, adb, screen: np.ndarray) -> bool:
        """处理弹窗；返回 True 表示已处理并应重新截图。"""


# 每日签到/活动弹窗钩子。保持为空时启动器不会猜测点击。
POPUP_HANDLERS: list[PopupHandler] = []


def register_popup_handler(handler: PopupHandler, *, replace: bool = False) -> None:
    for index, existing in enumerate(POPUP_HANDLERS):
        if existing.name == handler.name:
            if replace:
                POPUP_HANDLERS[index] = handler
                return
            raise ValueError(f"弹窗处理器已存在: {handler.name}")
    POPUP_HANDLERS.append(handler)


def _read_template(path: Path) -> Optional[np.ndarray]:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        logger.warning("缺少界面模板: %s", path)
        return None
    template = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if template is None:
        logger.warning("无法读取界面模板: %s", path)
    return template


def _match(screen: np.ndarray, template: Optional[np.ndarray], threshold: float,
           roi: Optional[tuple[int, int, int, int]] = None):
    """返回 (分数, 模板中心点)；roi 使用逻辑 1280x720 坐标。"""
    if screen is None or template is None:
        return 0.0, None
    if screen.shape[1] != LOGICAL_W or screen.shape[0] != LOGICAL_H:
        screen = cv2.resize(screen, (LOGICAL_W, LOGICAL_H), interpolation=cv2.INTER_AREA)
    x1, y1, x2, y2 = roi or (0, 0, LOGICAL_W, LOGICAL_H)
    region = screen[y1:y2, x1:x2]
    th, tw = template.shape[:2]
    if region.shape[0] < th or region.shape[1] < tw:
        return 0.0, None
    scores = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
    scores = np.nan_to_num(scores, nan=-1.0, posinf=-1.0, neginf=-1.0)
    _, best, _, location = cv2.minMaxLoc(scores)
    center = (x1 + location[0] + tw // 2, y1 + location[1] + th // 2)
    return float(best), center if best >= threshold else None


class NoticePopup:
    """登录后的官方公告网页（右上角金色圆形 X）。"""

    name = "登录公告"
    ROI = (960, 0, 1280, 180)
    THRESHOLD = 0.82

    def __init__(self, resource_root: Path):
        self._template = _read_template(Path(resource_root) / "images" / "wake" / "notice_close.png")

    def matches(self, screen: np.ndarray) -> bool:
        return _match(screen, self._template, self.THRESHOLD, self.ROI)[1] is not None

    def handle(self, adb, screen: np.ndarray) -> bool:
        _, point = _match(screen, self._template, self.THRESHOLD, self.ROI)
        if point is None:
            return False
        logger.info("点击登录公告右上角关闭按钮 (%d, %d)", *point)
        return adb.tap(point[0], point[1], delay=0.8) is not False


class GameLauncher:
    """唤醒游戏、处理已知登录弹窗并确认进入主大厅；同时提供任务间导航。"""

    def __init__(self, adb, resource_root, package: str = "",
                 extra_popup_handlers: Optional[Iterable[PopupHandler]] = None,
                 timeout: float = 150.0, poll: float = 0.8, runtime_dir=None):
        self.adb = adb
        self.resource_root = Path(resource_root)
        self.package = (package or "").strip()
        self.timeout = float(timeout)
        self.poll = float(poll)
        self.runtime_dir = Path(runtime_dir) if runtime_dir else None
        self._action: Optional[str] = None
        self._unknown_back_grace = UNKNOWN_BACK_GRACE_SECONDS
        self._stats = {"status": "pending", "package": "", "elapsed_time": 0}
        self._started = 0.0

        assets = self.resource_root / "images" / "arena"
        self._ui_template = _read_template(assets / "home_lobby_ui.png")
        self._bg_templates = [
            (_read_template(assets / "home_lobby_bg.png"), 0.75),
            (_read_template(assets / "home_lobby_bg_alt.png"), 0.85),
        ]
        self._title_template = _read_template(self.resource_root / "images" / "wake" / "title_key.png")
        self._nav_dir = self.resource_root / "images" / "nav"
        self._nav_templates: dict[str, Optional[np.ndarray]] = {}

        handlers: list[PopupHandler] = [NoticePopup(self.resource_root)]
        names = {NoticePopup.name}
        for handler in list(extra_popup_handlers or []) + list(POPUP_HANDLERS):
            if handler.name not in names:
                handlers.append(handler)
                names.add(handler.name)
        self.popup_handlers = handlers

    # ------------------------------------------------------------ control flow
    def set_user_action(self, action: str) -> None:
        if action == "resume":
            self._action = None
        else:
            self._action = action

    @property
    def paused(self) -> bool:
        return self._action == "pause"

    def get_stats(self) -> dict:
        return dict(self._stats)

    @property
    def user_action(self) -> Optional[str]:
        return self._action

    def _wait_if_paused(self) -> bool:
        while self._action == "pause":
            time.sleep(0.1)
        return self._action != "stop"

    def _finish(self, status: str, reason: str = "") -> dict:
        self._stats.update(status=status, reason=reason,
                           elapsed_time=round(time.monotonic() - self._started, 1))
        return dict(self._stats)

    def _capture(self) -> Optional[np.ndarray]:
        try:
            frame = self.adb.capture_frame()
        except Exception as exc:
            logger.warning("抓屏失败: %s", exc)
            return None
        if frame is None or getattr(frame, "size", 0) == 0:
            return None
        if frame.shape[1] != LOGICAL_W or frame.shape[0] != LOGICAL_H:
            frame = cv2.resize(frame, (LOGICAL_W, LOGICAL_H), interpolation=cv2.INTER_AREA)
        return frame

    def _tap(self, point: tuple[int, int], label: str = "", delay: float = 0.0) -> bool:
        if label:
            logger.info("点击%s (%d, %d)", label, point[0], point[1])
        try:
            ok = self.adb.tap(point[0], point[1], delay=delay)
        except Exception as exc:
            logger.warning("点击失败 (%d, %d): %s", point[0], point[1], exc)
            return False
        return ok is not False

    # ------------------------------------------------------------- recognition
    def _is_home_ui(self, screen: np.ndarray) -> bool:
        return _match(screen, self._ui_template, 0.80)[1] is not None

    def _is_home_bg(self, screen: np.ndarray) -> bool:
        return any(_match(screen, template, threshold)[1] is not None
                   for template, threshold in self._bg_templates)

    def _is_title(self, screen: np.ndarray) -> bool:
        return _match(screen, self._title_template, 0.76, (1100, 600, 1280, 720))[1] is not None

    def is_game_foreground(self) -> bool:
        """Confirm the focused app is this Epic Seven client (not the emulator desktop)."""
        checker = getattr(self.adb, "foreground_package", None)
        if not callable(checker):
            return False
        try:
            package = checker()
        except Exception as exc:
            logger.debug("查询前台应用失败: %s", exc)
            return False
        if not package:
            return False
        expected = (self.package or "").strip()
        if expected:
            return package == expected
        return (package in GAME_PACKAGES or "epicseven" in package.lower()
                or "epic7" in package.lower())

    def _nav_template(self, name: str) -> Optional[np.ndarray]:
        if name not in self._nav_templates:
            self._nav_templates[name] = _read_template(self._nav_dir / name)
        return self._nav_templates[name]

    def _anchor_score(self, screen: np.ndarray, name: str) -> float:
        return _match(screen, self._nav_template(name), NAV_ANCHOR_THRESHOLD)[0]

    def _save_nav_timeout(self, task_id: str, screen: np.ndarray, anchor: str) -> None:
        if self.runtime_dir is None or screen is None:
            return
        try:
            self.runtime_dir.mkdir(parents=True, exist_ok=True)
            path = self.runtime_dir / f"nav_timeout_{task_id}.png"
            ok, buf = cv2.imencode(".png", screen)
            if ok:
                path.write_bytes(buf.tobytes())
                logger.info("导航超时画面已保存: %s", path)
        except Exception as exc:
            logger.debug("保存导航超时画面失败: %s", exc)

    def _handle_popup(self, screen: np.ndarray) -> bool:
        for handler in self.popup_handlers:
            try:
                if not handler.matches(screen):
                    continue
                logger.info("检测到弹窗: %s", handler.name)
                if handler.handle(self.adb, screen):
                    logger.info("已处理弹窗: %s", handler.name)
                    return True
            except Exception as exc:
                logger.warning("弹窗处理器 %s 执行失败: %s", getattr(handler, "name", handler), exc)
        return False

    def _save_unknown(self, screen: np.ndarray) -> None:
        if self.runtime_dir is None:
            return
        try:
            self.runtime_dir.mkdir(parents=True, exist_ok=True)
            path = self.runtime_dir / "wake_unknown.png"
            ok, buf = cv2.imencode(".png", screen)
            if ok:
                path.write_bytes(buf.tobytes())
                logger.info("未识别画面已保存: %s", path)
        except Exception as exc:
            logger.debug("保存未识别画面失败: %s", exc)

    # ---------------------------------------------------------------- launching
    def resolve_package(self) -> str:
        if self.package:
            return self.package
        installed = set(self.adb.list_packages() or [])
        for package in GAME_PACKAGES:
            if package in installed:
                return package
        candidates = sorted(name for name in installed
                            if "epicseven" in name.lower() or "epic7" in name.lower())
        if len(candidates) == 1:
            return candidates[0]
        if not candidates:
            raise ValueError("模拟器里没有找到第七史诗（可检查包名或安装状态）")
        raise ValueError("找到多个疑似游戏包，无法自动选择: " + ", ".join(candidates))

    def run(self) -> dict:
        self._started = time.monotonic()
        try:
            package = self.resolve_package()
        except Exception as exc:
            return self._finish("failed", str(exc))
        self._stats.update(status="running", package=package, reason="")
        logger.info("启动游戏: %s", package)
        if not self.adb.launch_app(package):
            return self._finish("failed", f"无法启动 {package}")
        screen, status = self.wait_for_lobby(self.timeout)
        if status == "completed":
            logger.info("已进入主大厅（游戏 %s）", package)
            return self._finish("completed")
        if status == "stopped":
            return self._finish("stopped", "用户停止")
        return self._finish("failed", "等待进入主大厅超时；如遇每日签到或活动弹窗，请注册弹窗处理器")

    def wait_for_lobby(self, timeout: float) -> tuple[Optional[np.ndarray], str]:
        deadline = time.monotonic() + float(timeout)
        unknown_since: Optional[float] = None
        warned = False
        unknown_backs = 0
        last_back_at = 0.0
        while time.monotonic() < deadline:
            if not self._wait_if_paused():
                return None, "stopped"
            screen = self._capture()
            if screen is None:
                time.sleep(self.poll)
                continue
            if self._handle_popup(screen):
                unknown_since, warned = None, False
                unknown_backs = 0
                time.sleep(0.3)
                continue
            if self._is_home_ui(screen):
                return screen, "completed"
            if self._is_home_bg(screen):
                unknown_since, unknown_backs = None, 0
                if not self._tap(LOBBY_REVEAL_POINT, "大厅空白处以显示菜单", delay=0.8):
                    return None, "stopped"
                continue
            if self._is_title(screen):
                unknown_since, unknown_backs = None, 0
                if not self._tap(TITLE_TAP_POINT, "标题画面", delay=1.5):
                    return None, "stopped"
                continue
            if unknown_since is None:
                unknown_since = time.monotonic()
            elapsed = time.monotonic() - unknown_since
            if (unknown_backs < UNKNOWN_BACK_MAX
                    and elapsed >= self._unknown_back_grace
                    and time.monotonic() - last_back_at >= self._unknown_back_grace
                    and self.is_game_foreground()):
                unknown_backs += 1
                last_back_at = time.monotonic()
                logger.info("未识别画面且确认处于第七史诗内，点击左上角返回尝试回到可识别画面 (%d/%d)",
                            unknown_backs, UNKNOWN_BACK_MAX)
                if not self._tap(BACK_BUTTON, "未识别画面左上角返回", delay=1.0):
                    return None, "stopped"
                continue
            if not warned and elapsed >= UNKNOWN_HINT_SECONDS:
                logger.warning(
                    "画面暂未识别，可能正在加载或出现每日签到/活动弹窗；"
                    "已保留弹窗处理器钩子（src/game_launcher.py）；已确认在游戏内时最多尝试返回 4 次。"
                )
                self._save_unknown(screen)
                warned = True
            time.sleep(self.poll)
        return None, "timeout"

    def go_home(self, timeout: float = 28.0) -> bool:
        """从任意子界面连续返回，直到主大厅菜单可见。"""
        deadline = time.monotonic() + float(timeout)
        back_presses = 0
        while time.monotonic() < deadline:
            if not self._wait_if_paused():
                return False
            screen = self._capture()
            if screen is None:
                time.sleep(self.poll)
                continue
            if self._handle_popup(screen):
                time.sleep(0.3)
                continue
            if self._is_home_ui(screen):
                return True
            if self._is_home_bg(screen):
                if not self._tap(LOBBY_REVEAL_POINT, "大厅空白处以显示菜单", delay=0.8):
                    return False
                continue
            back_presses += 1
            if back_presses > 8:
                break
            logger.info("返回主大厅（第 %d 次）", back_presses)
            if not self._tap(BACK_BUTTON, "左上角返回", delay=1.0):
                return False
        logger.warning("未能确认回到主大厅")
        return False

    def navigate(self, task_id: str) -> bool:
        """从主大厅打开指定活动的起始画面；不执行任何消费操作。"""
        if not self.go_home():
            raise RuntimeError("无法返回主大厅，已中止任务导航")
        steps = NAV_STEPS.get(task_id)
        if not steps:
            return True
        label = TASK_LABELS.get(task_id, task_id)
        for step in steps:
            kind = step[0]
            if not self._wait_if_paused():
                return False
            if kind == "tap":
                _, x, y, wait = step
                screen = self._capture()
                if screen is not None and self._handle_popup(screen):
                    time.sleep(0.4)
                if not self._tap((x, y), f"{label}入口 ({x}, {y})", delay=wait):
                    return False
            elif kind == "repeat_until":
                _, x, y, anchor, timeout, interval = step
                deadline = time.monotonic() + float(timeout)
                while True:
                    if not self._wait_if_paused():
                        return False
                    screen = self._capture()
                    if screen is None:
                        time.sleep(self.poll)
                        continue
                    if self._handle_popup(screen):
                        time.sleep(0.3)
                        continue
                    if self._anchor_score(screen, anchor) >= NAV_ANCHOR_THRESHOLD:
                        break
                    if time.monotonic() >= deadline:
                        logger.warning("%s 导航等待画面超时（%s）", label, anchor)
                        self._save_nav_timeout(task_id, screen, anchor)
                        return False
                    if (anchor == "nav_battle_menu.png"
                            and not self._is_home_ui(screen)
                            and not self._is_home_bg(screen)):
                        # 已在过场/下一画面，等加载完成；不要对着战斗页再点入口坐标。
                        time.sleep(float(interval))
                        continue
                    if not self._tap((x, y), f"{label}入口 ({x}, {y})", delay=0.0):
                        return False
                    time.sleep(float(interval))
            elif kind == "leave_anchor":
                _, x, y, anchor, timeout, interval = step
                deadline = time.monotonic() + float(timeout)
                while True:
                    if not self._wait_if_paused():
                        return False
                    screen = self._capture()
                    if screen is None:
                        time.sleep(self.poll)
                        continue
                    if self._handle_popup(screen):
                        time.sleep(0.3)
                        continue
                    if self._anchor_score(screen, anchor) < NAV_ANCHOR_THRESHOLD:
                        break
                    if time.monotonic() >= deadline:
                        logger.warning("%s 导航等待离开画面超时（%s）", label, anchor)
                        self._save_nav_timeout(task_id, screen, anchor)
                        return False
                    if not self._tap((x, y), f"{label}入口 ({x}, {y})", delay=0.0):
                        return False
                    time.sleep(float(interval))
            elif kind == "wait_anchor":
                _, anchor, timeout = step
                deadline = time.monotonic() + float(timeout)
                while True:
                    if not self._wait_if_paused():
                        return False
                    screen = self._capture()
                    if screen is None:
                        time.sleep(self.poll)
                        continue
                    if self._handle_popup(screen):
                        time.sleep(0.3)
                        continue
                    if self._anchor_score(screen, anchor) >= NAV_ANCHOR_THRESHOLD:
                        break
                    if time.monotonic() >= deadline:
                        logger.warning("%s 导航等待画面超时（%s）", label, anchor)
                        self._save_nav_timeout(task_id, screen, anchor)
                        return False
                    time.sleep(0.3)
            else:
                raise ValueError(f"未知导航步骤: {kind}")
        return True
