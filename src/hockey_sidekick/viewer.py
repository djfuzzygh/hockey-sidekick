"""Interactive pygame replay viewer with clean headless fallback."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import cv2

from hockey_sidekick.analytics import compute_ball_heatmap
from hockey_sidekick.event_logger import HOTKEY_EVENT_MAP, EventLogger
from hockey_sidekick.exporter import RenderOptions, render_frame_bgr
from hockey_sidekick.pitch import FIHPitch
from hockey_sidekick.schemas import MatchEvent, TrackingFrame


class ReplayViewer:
    """Interactive 2D tactical replay viewer with headless fallback."""

    SPEED_STEPS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)

    def __init__(
        self,
        frames: Sequence[TrackingFrame],
        events: Sequence[MatchEvent] = (),
        logger: EventLogger | None = None,
        window_size: tuple[int, int] = (1280, 720),
        headless: bool | None = None,
    ) -> None:
        self.frames = list(frames)
        self.events = list(events)
        self.logger = logger
        self.window_size = window_size
        if headless is None:
            headless = not bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        self.headless = headless

        self.pitch = FIHPitch()
        self.opts = RenderOptions(width=1920, height=1080)
        self.heatmap = compute_ball_heatmap(self.frames, pitch=self.pitch) if self.frames else None

        self.playing = False
        self.speed_idx = 2  # 1.0x
        self.frame_idx = 0

    @property
    def speed(self) -> float:
        return self.SPEED_STEPS[self.speed_idx]

    def step_frame(self, delta: int) -> int:
        if not self.frames:
            return 0
        self.frame_idx = max(0, min(len(self.frames) - 1, self.frame_idx + delta))
        return self.frame_idx

    def jump_to_next_event(self) -> int:
        if not self.frames or not self.events:
            return self.frame_idx
        cur_t = self.frames[self.frame_idx].timestamp_sec
        for ev in sorted(self.events, key=lambda e: e.timestamp_sec):
            if ev.timestamp_sec > cur_t + 0.1:
                for i, f in enumerate(self.frames):
                    if f.timestamp_sec >= ev.timestamp_sec:
                        self.frame_idx = i
                        return self.frame_idx
        return self.frame_idx

    def jump_to_prev_event(self) -> int:
        if not self.frames or not self.events:
            return self.frame_idx
        cur_t = self.frames[self.frame_idx].timestamp_sec
        for ev in sorted(self.events, key=lambda e: e.timestamp_sec, reverse=True):
            if ev.timestamp_sec < cur_t - 0.5:
                for i, f in enumerate(self.frames):
                    if f.timestamp_sec >= ev.timestamp_sec:
                        self.frame_idx = i
                        return self.frame_idx
        return self.frame_idx

    def toggle_layer(self, key: str) -> None:
        if key == "1":
            self.opts.show_trails = not self.opts.show_trails
        elif key == "2":
            self.opts.show_def_line = not self.opts.show_def_line
        elif key == "3":
            self.opts.show_hull = not self.opts.show_hull
        elif key == "4":
            self.opts.show_space_control = not self.opts.show_space_control
        elif key == "5":
            self.opts.show_heatmap = not self.opts.show_heatmap

    def run(self, max_ticks: int | None = None) -> int:
        """Run the pygame viewer loop (safe in headless environments when max_ticks is set)."""
        if self.headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

        import pygame

        pygame.init()
        try:
            screen = pygame.display.set_mode(self.window_size)
            pygame.display.set_caption("Hockey Sidekick — Tactical Replay")
            clock = pygame.time.Clock()
            ticks = 0
            running = True

            while running:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                    elif event.type == pygame.KEYDOWN:
                        if event.key in (pygame.K_ESCAPE, pygame.K_q):
                            running = False
                        elif event.key == pygame.K_SPACE:
                            self.playing = not self.playing
                        elif event.key == pygame.K_RIGHT:
                            self.step_frame(1)
                        elif event.key == pygame.K_LEFT:
                            self.step_frame(-1)
                        elif event.key == pygame.K_n:
                            self.jump_to_next_event()
                        elif event.key == pygame.K_b:
                            self.jump_to_prev_event()
                        elif event.key in (pygame.K_RIGHTBRACKET, pygame.K_EQUALS):
                            self.speed_idx = min(len(self.SPEED_STEPS) - 1, self.speed_idx + 1)
                        elif event.key in (pygame.K_LEFTBRACKET, pygame.K_MINUS):
                            self.speed_idx = max(0, self.speed_idx - 1)
                        elif event.unicode in ("1", "2", "3", "4", "5"):
                            self.toggle_layer(event.unicode)
                        elif event.unicode and event.unicode.upper() in HOTKEY_EVENT_MAP and self.logger and self.frames:
                            cur = self.frames[self.frame_idx]
                            new_ev = self.logger.log_hotkey(
                                event.unicode.upper(),
                                x_m=cur.ball.x_m,
                                y_m=cur.ball.y_m,
                            )
                            self.events.append(new_ev)

                if self.frames:
                    cur_frame = self.frames[self.frame_idx]
                    hist_start = max(0, self.frame_idx - self.opts.trail_length)
                    bgr = render_frame_bgr(
                        frame=cur_frame,
                        history=self.frames[hist_start:self.frame_idx],
                        events=self.events,
                        pitch=self.pitch,
                        opts=self.opts,
                        precomputed_heatmap=self.heatmap,
                    )
                    resized = cv2.resize(bgr, self.window_size, interpolation=cv2.INTER_AREA)
                    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                    surf = pygame.surfarray.make_surface(rgb.swapaxes(0, 1))
                    screen.blit(surf, (0, 0))
                    pygame.display.flip()

                    if self.playing:
                        self.step_frame(1)
                        if self.frame_idx >= len(self.frames) - 1:
                            self.playing = False

                clock.tick(max(5, int(10 * self.speed)))
                ticks += 1
                if max_ticks is not None and ticks >= max_ticks:
                    running = False
            return ticks
        finally:
            pygame.quit()
