import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from src.daily_routine import TASK_ORDER, DailyRoutine, enabled_tasks, normalize_order
from src.game_launcher import GameLauncher
from src.web_service import EABService
from tests.test_web_service import _FakeADB

REPO = Path(__file__).resolve().parent.parent


class _FrameADB:
    def __init__(self, frames):
        self.frames = list(frames)
        self.index = 0
        self.taps = []
        self.launched = []

    def capture_frame(self):
        frame = self.frames[min(self.index, len(self.frames) - 1)]
        self.index += 1
        return frame

    def list_packages(self):
        return ["com.android.settings", "com.zlongame.cn.epicseven"]

    def launch_app(self, package):
        self.launched.append(package)
        return True

    def tap(self, x, y, delay=0.0):
        self.taps.append((x, y))
        return True


class _CurrentADB(_FrameADB):
    def __init__(self, frames, package="com.zlongame.cn.epicseven"):
        super().__init__(frames)
        self.package = package

    def foreground_package(self):
        return self.package


class _Popup:
    def __init__(self):
        self.handled = 0

    name = "测试活动弹窗"

    def matches(self, screen):
        return screen == "popup"

    def handle(self, adb, screen):
        self.handled += 1
        return True


class GameLauncherTest(unittest.TestCase):
    def _launcher(self, frames, popup=None, timeout=5.0):
        adb = _FrameADB(frames)
        launcher = GameLauncher(adb, REPO, timeout=timeout, poll=0.0)
        launcher.popup_handlers = [popup] if popup else []
        launcher._capture = adb.capture_frame
        launcher._is_home_ui = lambda screen: screen == "lobby"
        launcher._is_home_bg = lambda screen: screen == "lobby_bg"
        launcher._is_title = lambda screen: screen == "title"
        return launcher, adb

    def test_launch_handles_title_notice_activity_hook_and_hidden_lobby_ui(self):
        popup = _Popup()
        launcher, adb = self._launcher(
            ["loading", "popup", "title", "lobby_bg", "lobby"], popup)
        result = launcher.run()

        self.assertEqual(result["status"], "completed")
        self.assertEqual(adb.launched, ["com.zlongame.cn.epicseven"])
        self.assertEqual(popup.handled, 1)
        self.assertEqual(adb.taps, [(640, 595), (640, 360)])

    def test_unknown_screen_is_not_clicked_without_handler(self):
        launcher, adb = self._launcher(["unknown"], timeout=0.05)
        result = launcher.run()

        self.assertEqual(result["status"], "failed")
        self.assertIn("弹窗处理器", result["reason"])
        self.assertEqual(adb.taps, [])

    def test_unknown_screen_in_game_backs_out_until_lobby_is_recognized(self):
        adb = _CurrentADB(["unknown", "unknown", "lobby"])
        launcher = GameLauncher(adb, REPO, timeout=1.0, poll=0.0)
        launcher.popup_handlers = []
        launcher._capture = adb.capture_frame
        launcher._is_home_ui = lambda screen: screen == "lobby"
        launcher._is_home_bg = lambda screen: False
        launcher._is_title = lambda screen: False
        launcher._unknown_back_grace = 0.0
        screen, status = launcher.wait_for_lobby(1.0)
        self.assertEqual(status, "completed")
        self.assertEqual(adb.taps, [(40, 30), (40, 30)])

    def test_unknown_screen_in_game_backs_at_most_four_times(self):
        adb = _CurrentADB(["unknown"] * 30)
        launcher = GameLauncher(adb, REPO, timeout=0.1, poll=0.0)
        launcher.popup_handlers = []
        launcher._capture = adb.capture_frame
        launcher._is_home_ui = lambda screen: False
        launcher._is_home_bg = lambda screen: False
        launcher._is_title = lambda screen: False
        launcher._unknown_back_grace = 0.0
        screen, status = launcher.wait_for_lobby(0.1)
        self.assertEqual(status, "timeout")
        self.assertEqual(adb.taps, [(40, 30)] * 4)

    def test_unknown_screen_outside_game_never_clicks_back(self):
        adb = _CurrentADB(["unknown"] * 10, "com.uncube.launcher3")
        launcher = GameLauncher(adb, REPO, timeout=0.05, poll=0.0)
        launcher.popup_handlers = []
        launcher._capture = adb.capture_frame
        launcher._is_home_ui = lambda screen: False
        launcher._is_home_bg = lambda screen: False
        launcher._is_title = lambda screen: False
        launcher._unknown_back_grace = 0.0
        screen, status = launcher.wait_for_lobby(0.05)
        self.assertEqual(status, "timeout")
        self.assertEqual(adb.taps, [])

    def test_go_home_and_navigation_taps_only_non_spending_entries(self):
        launcher, adb = self._launcher(["shop", "lobby"])
        self.assertTrue(launcher.go_home())
        self.assertEqual(adb.taps, [(40, 30)])

        adb2 = _FrameADB(["lobby"] * 40)
        launcher2 = GameLauncher(adb2, REPO, timeout=5.0, poll=0.0)
        launcher2.popup_handlers = []
        launcher2._capture = adb2.capture_frame
        launcher2._is_home_ui = lambda screen: screen == "lobby"
        launcher2._is_home_bg = lambda screen: False
        def anchor(screen, name):
            if name == "nav_forest_egg.png":
                return 1.0 if (1180, 175) in adb2.taps else 0.0
            if name == "nav_growth_altar.png":
                return 1.0 if (1085, 650) in adb2.taps else 0.0
            if name == "nav_battle_menu.png":
                return 1.0 if (1200, 320) in adb2.taps else 0.0
            if name == "nav_chaos_entry.png":
                return 1.0 if ((150, 350) in adb2.taps
                               and (1080, 660) not in adb2.taps) else 0.0
            return 0.0

        launcher2._anchor_score = anchor
        for task in ("shop", "penguin", "chaos", "event"):
            self.assertTrue(launcher2.navigate(task))
        taps = [tap for tap in adb2.taps if tap != (40, 30)]
        self.assertEqual(taps, [
            (60, 345),                                  # 秘密商店
            (60, 185), (1180, 175), (1085, 650),        # 圣域 → 精灵之森 → 成长祭坛
            (1200, 320), (150, 350), (1080, 660),       # 战斗 → 次元探查 → 进入探查
            (820, 650),                                 # 阿蒂娜的铁匠之路
        ])
        # 预算/刷新/购买/挑战按钮均不在导航坐标中。
        for spending_point in ((210, 540), (1130, 495), (1030, 500), (850, 662), (640, 662)):
            self.assertNotIn(spending_point, taps)

    def test_chaos_navigation_retries_swallowed_battle_tap_and_accepts_any_transition(self):
        adb = _FrameADB(["screen"] * 40)
        launcher = GameLauncher(adb, REPO, timeout=5.0, poll=0.0)
        launcher._capture = adb.capture_frame
        launcher.go_home = lambda: True
        launcher._handle_popup = lambda screen: False
        launcher._is_home_ui = lambda screen: True
        launcher._is_home_bg = lambda screen: False

        def anchor(screen, name):
            if name == "nav_battle_menu.png":
                # 模拟第一次点「战斗」被过场吞掉，重试后才进入战斗页。
                return 1.0 if adb.taps.count((1200, 320)) >= 2 else 0.0
            if name == "nav_chaos_entry.png":
                return 1.0 if ((150, 350) in adb.taps
                               and (1080, 660) not in adb.taps) else 0.0
            return 0.0

        launcher._anchor_score = anchor
        with patch("src.game_launcher.time.sleep"):
            self.assertTrue(launcher.navigate("chaos"))
        self.assertEqual(adb.taps, [(1200, 320), (1200, 320), (150, 350), (1080, 660)])


class _FakeLauncher:
    def __init__(self, *args, **kwargs):
        self.events = []
        self.actions = []
        self._action = None
        self.run_status = "completed"
        self.home_ok = True
        type(self).instance = self

    def set_user_action(self, action):
        self.actions.append(action)
        self._action = None if action == "resume" else action

    def run(self):
        self.events.append("wake")
        return {"status": self.run_status, "package": "test"}

    def go_home(self):
        self.events.append("home")
        return self.home_ok

    def navigate(self, task_id):
        self.events.append("nav:" + task_id)
        return True


class _FakeTaskBot:
    def __init__(self, task_id, result, events, on_run=None):
        self.task_id = task_id
        self.result = result
        self.events = events
        self.on_run = on_run
        self.actions = []

    def set_user_action(self, action):
        self.actions.append(action)

    def run(self):
        self.events.append("run:" + self.task_id)
        if self.on_run:
            self.on_run()
        return dict(self.result)


class _CrashADB:
    package = "com.zlongame.cn.epicseven"

    def foreground_package(self):
        return self.package


class _RestartLauncher(_FakeLauncher):
    def __init__(self, adb, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.adb = adb
        self.package = adb.package
        self.crash_on_home_call = None
        self.home_calls = 0

    def run(self):
        self.adb.package = self.package
        self.events.append("wake")
        return {"status": "completed", "package": self.package}

    def go_home(self):
        self.home_calls += 1
        if self.home_calls == self.crash_on_home_call:
            self.adb.package = "com.uncube.launcher3/.HomeActivity"
            self.events.append("home-lost")
            return False
        self.events.append("home")
        return True


class _CrashOnceBot:
    def __init__(self, task_id, adb, events, crashes=0):
        self.task_id = task_id
        self.adb = adb
        self.events = events
        self.crashes = crashes
        self.attempts = 0
        self.stopped = threading.Event()

    def set_user_action(self, action):
        if action == "stop":
            self.stopped.set()

    def run(self):
        self.attempts += 1
        self.events.append("run:" + self.task_id)
        if self.attempts <= self.crashes:
            self.adb.package = "com.uncube.launcher3/.HomeActivity"
            self.stopped.wait(2.0)
            return {"status": "failed", "reason": "game gone"}
        return {"status": "completed"}


class DailyRoutineTest(unittest.TestCase):
    def _config(self, *tasks):
        return {
            "daily": {"tasks": {task: task in tasks for task in
                                TASK_ORDER}, "order": list(tasks)},
            "shop": {"natural_refresh": False},
        }

    def _routine(self, tasks, results=None, on_run=None):
        results = results or {}
        holder = {}

        def build_bot(task_id):
            bot = _FakeTaskBot(task_id, results.get(task_id, {"status": "completed"}),
                               holder["launcher"].events,
                               on_run=lambda tid=task_id: on_run(holder["routine"], tid) if on_run else None)
            holder["launcher"].events.append("build:" + task_id)
            return bot, bot.run

        routine = DailyRoutine(None, REPO, self._config(*tasks), build_bot, launcher=_FakeLauncher())
        holder["routine"] = routine
        holder["launcher"] = routine._launcher
        return routine

    def test_enabled_tasks_run_in_configured_order(self):
        routine = self._routine(("arena", "wake", "penguin", "shop", "chaos"))
        stats = routine.run()

        self.assertEqual(stats["status"], "completed")
        self.assertEqual([task["id"] for task in stats["tasks"]],
                         ["arena", "wake", "penguin", "shop", "chaos"])
        self.assertTrue(all(task["status"] == "done" for task in stats["tasks"]))
        events = routine._launcher.events
        self.assertEqual([event for event in events if event == "wake" or event.startswith("run:")],
                         ["run:arena", "wake", "run:penguin", "run:shop", "run:chaos"])
        self.assertEqual(enabled_tasks(self._config("event", "shop")), ["event", "shop"])

    def test_order_normalization_fills_missing_and_drops_invalid(self):
        self.assertEqual(normalize_order(None), list(TASK_ORDER))
        self.assertEqual(normalize_order(["arena", "bogus", "arena", "wake"]),
                         ["arena", "wake", "shop", "penguin", "chaos", "event"])

    def test_failure_stops_later_tasks(self):
        routine = self._routine(("shop", "penguin", "arena"),
                                results={"penguin": {"status": "failed", "reason": "买不起"}})
        stats = routine.run()

        self.assertEqual(stats["status"], "failed")
        self.assertEqual([task["status"] for task in stats["tasks"]], ["done", "failed", "skipped"])
        self.assertEqual(stats["tasks"][1]["detail"], "买不起")
        self.assertNotIn("build:arena", routine._launcher.events)

    def test_user_stop_marks_remaining_skipped(self):
        def stop(routine, task_id):
            if task_id == "shop":
                routine.set_user_action("stop")

        routine = self._routine(("shop", "arena"), on_run=stop)
        stats = routine.run()

        self.assertEqual(stats["status"], "stopped")
        self.assertEqual([task["status"] for task in stats["tasks"]], ["stopped", "skipped"])
        self.assertNotIn("build:arena", routine._launcher.events)

    def test_continuous_natural_refresh_keeps_following_tasks_unrun(self):
        routine = self._routine(("shop", "arena"))
        routine.config["shop"]["natural_refresh"] = True
        stats = routine.run()

        self.assertEqual(stats["status"], "completed")
        self.assertEqual([task["status"] for task in stats["tasks"]], ["done", "skipped"])
        self.assertEqual(stats["tasks"][1]["detail"], "前序为长驻任务")
        self.assertNotIn("build:arena", routine._launcher.events)

    def test_continuous_event_not_last_skips_remaining_tasks(self):
        routine = self._routine(("shop", "event", "arena"))
        stats = routine.run()

        self.assertEqual(stats["status"], "completed")
        self.assertEqual([task["status"] for task in stats["tasks"]], ["done", "done", "skipped"])
        self.assertNotIn("build:arena", routine._launcher.events)

    def test_game_crash_relaunches_and_retries_unfinished_tasks_until_queue_ends(self):
        adb = _CrashADB()
        launcher = _RestartLauncher(adb)
        bots = {}
        crashes_left = {"shop": 2}

        def build_bot(task_id):
            launcher.events.append("build:" + task_id)
            crashes = 1 if crashes_left.get(task_id, 0) > 0 else 0
            if crashes:
                crashes_left[task_id] -= 1
            bot = _CrashOnceBot(task_id, adb, launcher.events, crashes=crashes)
            bots[task_id] = bot
            return bot, bot.run

        routine = DailyRoutine(adb, REPO, self._config("wake", "shop", "arena"),
                               build_bot, launcher=launcher)
        routine._crash_poll = 0.01
        routine._crash_misses = 2
        routine._recovery_retry = 0.01
        stats = routine.run()

        self.assertEqual(stats["status"], "completed")
        self.assertEqual([task["status"] for task in stats["tasks"]], ["done", "done", "done"])
        self.assertEqual(stats["restarts"], 2)
        self.assertEqual(launcher.events, [
            "wake", "home",
            "nav:shop", "build:shop", "run:shop", "wake",
            "nav:shop", "build:shop", "run:shop", "wake",
            "nav:shop", "build:shop", "run:shop", "home",
            "nav:arena", "build:arena", "run:arena", "home",
        ])

    def test_crash_while_returning_home_does_not_repeat_completed_task(self):
        adb = _CrashADB()
        launcher = _RestartLauncher(adb)
        launcher.crash_on_home_call = 2

        def build_bot(task_id):
            launcher.events.append("build:" + task_id)
            bot = _CrashOnceBot(task_id, adb, launcher.events)
            return bot, bot.run

        routine = DailyRoutine(adb, REPO, self._config("wake", "shop", "arena"),
                               build_bot, launcher=launcher)
        routine._crash_poll = 0.01
        routine._crash_misses = 2
        routine._recovery_retry = 0.01
        stats = routine.run()

        self.assertEqual(stats["status"], "completed")
        self.assertEqual(stats["restarts"], 1)
        self.assertEqual(launcher.events, [
            "wake", "home",
            "nav:shop", "build:shop", "run:shop", "home-lost", "wake",
            "nav:arena", "build:arena", "run:arena", "home",
        ])

    def test_normal_failure_with_game_still_foreground_does_not_relaunch(self):
        adb = _CrashADB()
        launcher = _RestartLauncher(adb)

        def build_bot(task_id):
            bot = _CrashOnceBot(task_id, adb, launcher.events)
            if task_id == "shop":
                bot.run = lambda: {"status": "failed", "reason": "买不起"}
            else:
                bot.run = lambda: {"status": "completed"}
            return bot, bot.run

        routine = DailyRoutine(adb, REPO, self._config("wake", "shop", "arena"),
                               build_bot, launcher=launcher)
        routine._crash_poll = 0.01
        routine._crash_misses = 2
        routine._recovery_retry = 0.01
        stats = routine.run()

        self.assertEqual(stats["status"], "failed")
        self.assertEqual(stats["restarts"], 0)
        self.assertEqual(launcher.events, ["wake", "home", "nav:shop"])


class _CompletedBot:
    def __init__(self, *args, **kwargs):
        self.stats = {}

    def set_user_action(self, action):
        pass

    def get_stats(self):
        return dict(self.stats)

    def run(self):
        self.stats.update(status="completed", battles_won=1)
        return dict(self.stats)


class DailyWebServiceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.service = EABService(settings_path=root / "settings.json",
                                  preset_path=root / "presets.json",
                                  logs_dir=root / "logs", resource_root=REPO,
                                  setup_logging=False)
        _FakeLauncher.instance = None

    def _set_tasks(self, **flags):
        cfg = self.service.state("session_1")["config"]
        cfg["daily"]["tasks"] = {task: bool(flags.get(task)) for task in
                                 ("wake", "shop", "penguin", "chaos", "arena", "event")}
        self.service.update_config("session_1", cfg)

    def test_daily_start_runs_queue_and_exposes_routine_state(self):
        self._set_tasks(wake=True, arena=True)
        with patch("src.web_service.ADBController", _FakeADB), \
             patch("src.daily_routine.GameLauncher", _FakeLauncher), \
             patch("src.web_service.ArenaBot", _CompletedBot):
            self.service.engine("session_1").connect()
            snap = self.service.start("session_1", "daily")
            self.assertTrue(snap["running"])
            self.assertEqual(snap["mode"], "daily")
            for _ in range(100):
                if not self.service.engine("session_1").snapshot()["running"]:
                    break
                time.sleep(0.02)
            state = self.service.state("session_1")
            self.assertEqual(state["runtime"]["status"], "已完成")
            self.assertEqual([task["status"] for task in state["routine"]["tasks"]], ["done", "done"])
            self.assertEqual(state["routine"]["done"], 2)
            self.assertIn("wake", _FakeLauncher.instance.events)

        stored = self.service.state("session_1")["config"]["daily"]["tasks"]
        self.assertTrue(stored["arena"])
        self.assertFalse(stored["shop"])

    def test_daily_requires_at_least_one_task(self):
        self._set_tasks()
        with patch("src.web_service.ADBController", _FakeADB):
            self.service.engine("session_1").connect()
        with self.assertRaisesRegex(ValueError, "至少勾选"):
            self.service.start("session_1", "daily")

    def test_custom_order_persists_and_normalizes(self):
        cfg = self.service.state("session_1")["config"]
        cfg["daily"]["order"] = ["arena", "bogus", "wake", "arena"]
        saved = self.service.update_config("session_1", cfg)
        self.assertEqual(saved["daily"]["order"],
                         ["arena", "wake", "shop", "penguin", "chaos", "event"])
        stored = json.loads((Path(self.tmp.name) / "settings.json").read_text(encoding="utf-8"))
        self.assertEqual(stored["sessions"]["session_1"]["daily"]["order"],
                         ["arena", "wake", "shop", "penguin", "chaos", "event"])


if __name__ == "__main__":
    unittest.main()
